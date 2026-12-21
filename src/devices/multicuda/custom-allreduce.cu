#include "core/runtime.h"
#include "core/environment.h"
#include <numeric>
// Graph-safe small-tensor all-reduce for single-process MultiCUDA.
//
// The kernel/barrier design is adapted from vLLM's Apache-2.0 licensed
// csrc/custom_all_reduce.cuh. Decode-sized messages use its one-stage direct
// peer-read shape; larger TP>=4 messages use reduce-scatter/all-gather. Fixed
// graph workspaces let us register every pointer during warmup.

#include "devices/cuda/cuda-pdl.cuh"
#include "devices/cuda/cuda-norm.cuh"
#include "devices/cuda/mxfp8-activation.cuh"
#include "cuda_common.cuh"
#include "cuda-launch.cuh"
#include "multicuda.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <climits>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include "custom-allreduce-tagged.cuh"


namespace {

constexpr int kCustomArMaxRanks = 8;
constexpr int kCustomArMaxBlocks = 144;
constexpr int kCustomArThreads = 512;
constexpr int kCustomArPushMaxBlocks = 256;
constexpr size_t kCustomArPushMaxBytes = 1ULL * 1024ULL * 1024ULL;
constexpr size_t kCustomArAutoSmallBytes = 16ULL * 1024ULL;
constexpr size_t kCustomArAutoLargeBytes = 1ULL * 1024ULL * 1024ULL;
constexpr size_t kCustomArAutoTp2LargeBoundary = 256ULL * 1024ULL;
constexpr float kCustomArAutoRequiredRatio = 0.97f;
constexpr uint32_t kCustomArFp16SmallPath = 1U << 0;
constexpr uint32_t kCustomArFp16LargePath = 1U << 1;
constexpr uint32_t kCustomArBf16SmallPath = 1U << 2;
constexpr uint32_t kCustomArBf16LargePath = 1U << 3;
constexpr uint32_t kCustomArFloatSmallPath = 1U << 4;
constexpr uint32_t kCustomArFloatLargePath = 1U << 5;
constexpr uint32_t kCustomArAllPaths = kCustomArFp16SmallPath |
    kCustomArFp16LargePath | kCustomArBf16SmallPath |
    kCustomArBf16LargePath | kCustomArFloatSmallPath |
    kCustomArFloatLargePath;
using CustomArFlag = uint32_t;

enum class CustomArEnableMode {
    Disabled,
    Preferred,
    Auto,
    Forced,
};

CustomArEnableMode CustomArModeFromEnv() {
    static const CustomArEnableMode mode = []() {
        const char *env = ::q4core::Environment("FASTQ4_CUDA_CUSTOM_ALLREDUCE");
        if (env == nullptr || env[0] == '\0') {
            return CustomArEnableMode::Preferred;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        if (value == "1" || value == "true" || value == "on" ||
            value == "yes") {
            return CustomArEnableMode::Forced;
        }
        if (value == "auto") {
            return CustomArEnableMode::Auto;
        }
        if (value == "prefer") {
            return CustomArEnableMode::Preferred;
        }
        return CustomArEnableMode::Disabled;
    }();
    return mode;
}

bool CustomArPushEnabledFromEnv() {
    static const bool enabled = []() {
        const char *env = ::q4core::Environment("FASTQ4_CUDA_CUSTOM_ALLREDUCE_PUSH");
        if (env == nullptr || env[0] == '\0') {
            return false;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return value != "0" && value != "false" && value != "off" &&
               value != "no";
    }();
    return enabled;
}

bool CustomArPushPdlEnabledFromEnv() {
    const char *env = ::q4core::Environment(
        "FASTQ4_CUDA_CUSTOM_ALLREDUCE_PUSH_PDL");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return value != "0" && value != "false" && value != "off" &&
           value != "no";
}

int CustomArPushBlocksFromEnv(int availableBlocks) {
    const char *env = ::q4core::Environment(
        "FASTQ4_CUDA_CUSTOM_ALLREDUCE_PUSH_BLOCKS");
    if (env == nullptr || env[0] == '\0') {
        return availableBlocks;
    }
    char *end = nullptr;
    long requested = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || requested <= 0) {
        return availableBlocks;
    }
    return std::min(availableBlocks, (int)std::min(
        (long)kCustomArPushMaxBlocks, requested));
}

bool CustomArFusedCopyBackEnabledByEnv() {
    static const bool enabled = []() {
        const char *env = ::q4core::Environment(
            "FASTQ4_CUDA_CUSTOM_ALLREDUCE_FUSED_COPYBACK");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return value != "0" && value != "false" && value != "off" &&
               value != "no";
    }();
    return enabled;
}

void LogCustomArDisabledOnce() {
    static std::once_flag once;
    std::call_once(once, []() {
        std::fprintf(stderr,
                     "[fastq4] graph-safe custom all-reduce is disabled; "
                     "unset FASTQ4_CUDA_CUSTOM_ALLREDUCE or set it to prefer "
                     "to use validated custom paths, set it to auto to "
                     "benchmark against NCCL, or to 1 to force-enable.\n");
        std::fflush(stderr);
    });
}

struct CustomArSignal {
    alignas(128) CustomArFlag start[kCustomArMaxBlocks][kCustomArMaxRanks];
    alignas(128) CustomArFlag end[kCustomArMaxBlocks][kCustomArMaxRanks];
    alignas(128) CustomArFlag flag[kCustomArMaxBlocks];
    alignas(128) CustomArFlag pushCounter[kCustomArPushMaxBlocks];
};

struct __align__(16) CustomArRankData {
    const void *ptrs[kCustomArMaxRanks];
};

// A captured fixed workspace keeps its registered device table. Transient
// operands travel with the kernel launch, including its graph node if captured.
struct CustomArPointers {
    const CustomArRankData *registered;
    CustomArRankData inputs;
    __device__ __forceinline__ CustomArRankData Load() const {
        return registered ? *registered : inputs;
    }
};

thread_local bool customArTransientInputs = false;

struct __align__(16) CustomArRankSignals {
    CustomArSignal *signals[kCustomArMaxRanks];
};

struct __align__(16) CustomArRankScratch {
    void *scratch[kCustomArMaxRanks];
};

struct __align__(16) CustomArPushWorkspaces {
    void *workspaces[kCustomArMaxRanks];
};

template <typename T, int N>
struct __align__(sizeof(T) * N) CustomArArray {
    T data[N];
    using Type = T;
};

template <typename T>
struct CustomArPacked {
    static constexpr int size = 16 / sizeof(T);
    using P = CustomArArray<T, 16 / sizeof(T)>;
    using A = CustomArArray<float, 16 / sizeof(T)>;
};

__device__ __forceinline__ float CustomArUpcast(float v) { return v; }
__device__ __forceinline__ float CustomArUpcast(half v) { return __half2float(v); }
__device__ __forceinline__ float CustomArUpcast(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T CustomArDowncast(float v);

template <>
__device__ __forceinline__ float CustomArDowncast<float>(float v) { return v; }

template <>
__device__ __forceinline__ half CustomArDowncast<half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 CustomArDowncast<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ void CustomArStoreRelease(CustomArFlag *ptr,
                                                      CustomArFlag value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%1], %0;" :: "r"(value), "l"(ptr));
#else
    asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::
                 "r"(value), "l"(ptr));
#endif
}

__device__ __forceinline__ CustomArFlag CustomArLoadAcquire(CustomArFlag *ptr) {
    CustomArFlag value;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
#else
    asm volatile("ld.volatile.global.u32 %0, [%1]; membar.sys;" :
                 "=r"(value) : "l"(ptr));
#endif
    return value;
}

template <int Ranks>
__device__ __forceinline__ void CustomArBarrierStart(
        const CustomArRankSignals &allSignals, CustomArSignal *self,
        int rank) {
    CustomArFlag next = self->flag[blockIdx.x] + 1;
    if (threadIdx.x < Ranks) {
        // Publishing the start flag also publishes every rank-local input
        // write queued before this collective.  Plain volatile accesses only
        // constrain the issuing GPU and are not a cross-device memory-order
        // primitive, which allowed a skewed CUDA Graph replay to observe the
        // flag before the peer input was globally visible.
        CustomArStoreRelease(
            &allSignals.signals[threadIdx.x]->start[blockIdx.x][rank], next);
        while (CustomArLoadAcquire(
                   &self->start[blockIdx.x][threadIdx.x]) != next) {
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        self->flag[blockIdx.x] = next;
    }
}

// The final barrier prevents in-place overwrite or allocator reuse while a
// peer is still reading.  It therefore needs the same system-scope ordering as
// the publish barrier: a peer's completion flag must become visible only after
// all of its reads have completed, and observing that flag must precede the
// local overwrite.
template <int Ranks>
__device__ __forceinline__ void CustomArBarrierFinal(
        const CustomArRankSignals &allSignals, CustomArSignal *self,
        int rank) {
    __syncthreads();
    CustomArFlag next = self->flag[blockIdx.x] + 1;
    if (threadIdx.x < Ranks) {
        CustomArStoreRelease(
            &allSignals.signals[threadIdx.x]->end[blockIdx.x][rank], next);
        while (CustomArLoadAcquire(
                   &self->end[blockIdx.x][threadIdx.x]) != next) {
        }
    }
    if (threadIdx.x == 0) {
        self->flag[blockIdx.x] = next;
    }
}

// A publish barrier orders scratch writes before peer GPUs consume them in the
// all-gather stage, so it requires system-scope release/acquire operations and
// a trailing block barrier.
template <int Ranks>
__device__ __forceinline__ void CustomArBarrierPublish(
        const CustomArRankSignals &allSignals, CustomArSignal *self,
        int rank) {
    __syncthreads();
    CustomArFlag next = self->flag[blockIdx.x] + 1;
    if (threadIdx.x < Ranks) {
        CustomArStoreRelease(
            &allSignals.signals[threadIdx.x]->end[blockIdx.x][rank], next);
        while (CustomArLoadAcquire(
                   &self->end[blockIdx.x][threadIdx.x]) != next) {
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        self->flag[blockIdx.x] = next;
    }
}

// Owned slices are never overwritten, so peers can copy them directly without
// a staging buffer or arithmetic. Matching start/final barriers publish prior
// writes and prevent the next operator from reusing a source before all reads.
template <int Ranks, bool Flatten, bool Push = false>
__global__ __launch_bounds__(kCustomArThreads, 1)
void Q4CustomAllGatherInplaceKernel(CustomArPointers rankData,
        CustomArRankSignals allSignals, CustomArSignal *selfSignal,
        uint4 *output, int rank, int part) {
    CustomArRankData pointers = rankData.Load();
    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    const int stride = gridDim.x * blockDim.x;
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Push) {
        // The owned slice is ready on this stream. Send it to each peer's
        // disjoint receive slot, rotating destinations to spread PCIe writes.
        for (int offset = thread; offset < part; offset += stride) {
            const int index = rank * part + offset;
            const uint4 value = output[index];
            #pragma unroll
            for (int i = 1; i < Ranks; ++i) {
                const int dest = (rank + i) % Ranks;
                static_cast<uint4 *>(const_cast<void *>(pointers.ptrs[dest]))[index] = value;
            }
        }
    } else if constexpr (Flatten) {
        // Small messages have fewer than one CTA of payload per peer.
        // Flattening (source, offset) pairs keeps every participating thread
        // on one remote copy instead of serializing all peers through the few
        // payload threads.
        const int copies = part * (Ranks - 1);
        for (int index = thread; index < copies; index += stride) {
            int source = index / part;
            const int offset = index - source * part;
            if (source >= rank) ++source;
            output[source * part + offset] =
                reinterpret_cast<const uint4 *>(pointers.ptrs[source])[source * part + offset];
        }
    } else {
        for (int offset = thread; offset < part; offset += stride) {
#pragma unroll
            for (int source = 0; source < Ranks; ++source)
                if (source != rank)
                    output[source * part + offset] =
                        reinterpret_cast<const uint4 *>(pointers.ptrs[source])[source * part + offset];
        }
    }
    CustomArBarrierFinal<Ranks>(allSignals, selfSignal, rank);
}

// Scalar uint64 maximum: exact integer ordering, including encoded argmax keys.
template <int Ranks>
__global__ void Q4CustomScalarMaxUint64Kernel(CustomArPointers data,
        CustomArRankSignals signals, CustomArSignal *self, unsigned long long *output, int rank) {
    const CustomArRankData pointers = data.Load();
    CustomArBarrierStart<Ranks>(signals, self, rank);
    const int lane = threadIdx.x;
    unsigned long long value = lane < Ranks ?
        static_cast<const unsigned long long *>(pointers.ptrs[lane])[0] : 0;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const unsigned long long other = __shfl_down_sync(0xffffffffu, value, offset);
        value = value > other ? value : other;
    }
    CustomArBarrierFinal<Ranks>(signals, self, rank);
    __syncthreads();
    if (lane == 0) output[0] = value;
}

template <typename T, int Ranks, bool OwnerOnly = false>
__global__ __launch_bounds__(kCustomArThreads, 1)
void Q4CustomAllReduceKernel(CustomArPointers rankData,
                                  CustomArRankSignals allSignals,
                                  CustomArSignal *selfSignal,
                                  T *__restrict__ output,
                                  int rank, int packedCount,
                                  bool writeAfterBarrier) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData pointers = rankData.Load();
    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    P deferredResult;
    int deferredIndex = -1;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         (!OwnerOnly || rank == 0) && index < packedCount; index += gridDim.x * blockDim.x) {
        const P *first = reinterpret_cast<const P *>(pointers.ptrs[0]);
        P firstValue = first[index];
        A sum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            sum.data[item] = CustomArUpcast(firstValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            P value = reinterpret_cast<const P *>(pointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                sum.data[item] += CustomArUpcast(value.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            result.data[item] = CustomArDowncast<T>(sum.data[item]);
        }
        if (writeAfterBarrier) {
            // The launch side enables this only when each thread owns at most
            // one packed vector, so the exact result can stay in registers.
            deferredResult = result;
            deferredIndex = index;
        } else {
            reinterpret_cast<P *>(output)[index] = result;
        }
    }
    CustomArBarrierFinal<Ranks>(allSignals, selfSignal, rank);
    if (writeAfterBarrier) {
        // All signal lanes must finish the cross-GPU final barrier before any
        // rank overwrites its input.  This replaces the old scratch write plus
        // 8 KiB graph memcpy node with one local store, while preserving the
        // rank-ordered FP32 accumulation byte for byte.
        __syncthreads();
        if (deferredIndex >= 0) {
            reinterpret_cast<P *>(output)[deferredIndex] = deferredResult;
        }
    }
}

// The one-stage kernel makes every rank read the complete tensor from every
// peer. That is ideal for decode-sized messages, but it is not the algorithm
// vLLM uses for larger TP>=4 messages. Reduce-scatter into per-rank scratch,
// publish it with a system-scope barrier, then all-gather into the destination.
// The publish barrier also makes in-place output safe: all peer reads from the
// original inputs have completed before any rank starts overwriting them.
template <typename T, int Ranks>
__global__ __launch_bounds__(kCustomArThreads, 1)
void Q4CustomAllReduceTwoStageKernel(
        CustomArPointers rankData,
        CustomArRankSignals allSignals,
        CustomArSignal *selfSignal,
        CustomArRankScratch allScratch,
        T *__restrict__ output,
        int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData pointers = rankData.Load();
    P *localScratch = reinterpret_cast<P *>(allScratch.scratch[rank]);
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int part = packedCount / Ranks;
    const int localStart = rank * part;
    const int localEnd = rank == Ranks - 1 ? packedCount : localStart + part;
    const int largestPart = part + packedCount % Ranks;

    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    for (int index = localStart + thread; index < localEnd; index += stride) {
        P firstValue = reinterpret_cast<const P *>(pointers.ptrs[0])[index];
        A sum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            sum.data[item] = CustomArUpcast(firstValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            P value = reinterpret_cast<const P *>(pointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                sum.data[item] += CustomArUpcast(value.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            result.data[item] = CustomArDowncast<T>(sum.data[item]);
        }
        localScratch[index - localStart] = result;
    }

    CustomArBarrierPublish<Ranks>(allSignals, selfSignal, rank);
    P *packedOutput = reinterpret_cast<P *>(output);
    // Keep the same global thread mapping as reduce-scatter: the system-scope
    // publish barrier guarantees peer visibility for matching producer and
    // consumer threads.  The start barrier of the next collective also keeps
    // this shared scratch from being reused before every rank finishes gather.
    for (int offset = thread; offset < largestPart; offset += stride) {
        P values[Ranks];
#pragma unroll
        for (int source = 0; source < Ranks; ++source) {
            const int sourceCount = source == Ranks - 1
                ? packedCount - source * part : part;
            if (offset < sourceCount) {
                const P *sourceScratch =
                    reinterpret_cast<const P *>(allScratch.scratch[source]);
                values[source] = sourceScratch[offset];
            }
        }
        // Issue peer reads before their dependent output stores, allowing
        // remote memory latency to overlap across ranks. This compiler fence
        // does not replace the system-scope publication barrier above.
        asm volatile("" ::: "memory");
#pragma unroll
        for (int source = 0; source < Ranks; ++source) {
            const int sourceCount = source == Ranks - 1
                ? packedCount - source * part : part;
            if (offset < sourceCount) {
                packedOutput[source * part + offset] = values[source];
            }
        }
    }
}

template <typename T>
struct CustomArPairType {
    using Type = T;
};

template <>
struct CustomArPairType<half> {
    using Type = half2;
};

template <>
struct CustomArPairType<__nv_bfloat16> {
    using Type = __nv_bfloat162;
};

template <typename T>
__device__ __forceinline__ T CustomArPairAdd(T a, T b) {
    return a + b;
}

template <>
__device__ __forceinline__ half CustomArPairAdd(half a, half b) {
    return __hadd(a, b);
}

template <>
__device__ __forceinline__ __nv_bfloat16 CustomArPairAdd(
        __nv_bfloat16 a, __nv_bfloat16 b) {
    return __hadd(a, b);
}

template <>
__device__ __forceinline__ half2 CustomArPairAdd(half2 a, half2 b) {
    return __hadd2(a, b);
}

template <>
__device__ __forceinline__ __nv_bfloat162 CustomArPairAdd(
        __nv_bfloat162 a, __nv_bfloat162 b) {
    return __hadd2(a, b);
}

template <typename T>
__device__ __forceinline__ void CustomArAddPacket(
        typename CustomArPacked<T>::P &first,
        const typename CustomArPacked<T>::P &second) {
    using Pair = typename CustomArPairType<T>::Type;
    Pair *firstPairs = reinterpret_cast<Pair *>(&first);
    const Pair *secondPairs = reinterpret_cast<const Pair *>(&second);
#pragma unroll
    for (int item = 0; item < 16 / (int)sizeof(Pair); ++item) {
        firstPairs[item] = CustomArPairAdd(firstPairs[item],
                                           secondPairs[item]);
    }
}

// Reduce the routed and shared-expert partials independently, including the
// destination-type rounding boundary of each collective, and only then add
// them.  A rank-local pre-add would instead round before the cross-rank sum and
// changes DeepSeek-V4 target logits.
template <typename T, int Ranks>
__global__ __launch_bounds__(kCustomArThreads, 1)
void Q4CustomAllReducePairAddKernel(
        CustomArPointers firstRankData,
        CustomArPointers secondRankData,
        CustomArRankSignals allSignals,
        CustomArSignal *selfSignal,
        CustomArRankScratch allScratch,
        T *__restrict__ output,
        int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData firstPointers = firstRankData.Load();
    CustomArRankData secondPointers = secondRankData.Load();
    P *localScratch = reinterpret_cast<P *>(allScratch.scratch[rank]);
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    for (int index = thread; index < packedCount; index += stride) {
        P firstValue =
            reinterpret_cast<const P *>(firstPointers.ptrs[0])[index];
        P secondValue =
            reinterpret_cast<const P *>(secondPointers.ptrs[0])[index];
        A firstSum;
        A secondSum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            firstSum.data[item] = CustomArUpcast(firstValue.data[item]);
            secondSum.data[item] = CustomArUpcast(secondValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            firstValue =
                reinterpret_cast<const P *>(firstPointers.ptrs[peer])[index];
            secondValue =
                reinterpret_cast<const P *>(secondPointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                firstSum.data[item] += CustomArUpcast(firstValue.data[item]);
                secondSum.data[item] += CustomArUpcast(secondValue.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            const T firstRounded =
                CustomArDowncast<T>(firstSum.data[item]);
            const T secondRounded =
                CustomArDowncast<T>(secondSum.data[item]);
            result.data[item] = CustomArPairAdd(firstRounded, secondRounded);
        }
        localScratch[index] = result;
    }

    // All peers must finish reading both source tensors before an in-place
    // destination may overwrite the first source.
    CustomArBarrierFinal<Ranks>(allSignals, selfSignal, rank);
    __syncthreads();
    P *packedOutput = reinterpret_cast<P *>(output);
    for (int index = thread; index < packedCount; index += stride) {
        packedOutput[index] = localScratch[index];
    }
}

template <typename T, int Ranks>
__global__ __launch_bounds__(kCustomArThreads, 1)
void Q4CustomAllReducePairAddTwoStageKernel(
        CustomArPointers firstRankData,
        CustomArPointers secondRankData,
        CustomArRankSignals allSignals,
        CustomArSignal *selfSignal,
        CustomArRankScratch allScratch,
        T *__restrict__ output,
        int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    using A = typename CustomArPacked<T>::A;
    CustomArRankData firstPointers = firstRankData.Load();
    CustomArRankData secondPointers = secondRankData.Load();
    P *localScratch = reinterpret_cast<P *>(allScratch.scratch[rank]);
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int part = packedCount / Ranks;
    const int localStart = rank * part;
    const int localEnd = rank == Ranks - 1 ? packedCount : localStart + part;
    const int largestPart = part + packedCount % Ranks;

    CustomArBarrierStart<Ranks>(allSignals, selfSignal, rank);
    for (int index = localStart + thread; index < localEnd; index += stride) {
        P firstValue =
            reinterpret_cast<const P *>(firstPointers.ptrs[0])[index];
        P secondValue =
            reinterpret_cast<const P *>(secondPointers.ptrs[0])[index];
        A firstSum;
        A secondSum;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            firstSum.data[item] = CustomArUpcast(firstValue.data[item]);
            secondSum.data[item] = CustomArUpcast(secondValue.data[item]);
        }
#pragma unroll
        for (int peer = 1; peer < Ranks; ++peer) {
            firstValue =
                reinterpret_cast<const P *>(firstPointers.ptrs[peer])[index];
            secondValue =
                reinterpret_cast<const P *>(secondPointers.ptrs[peer])[index];
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                firstSum.data[item] += CustomArUpcast(firstValue.data[item]);
                secondSum.data[item] += CustomArUpcast(secondValue.data[item]);
            }
        }
        P result;
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            const T firstRounded =
                CustomArDowncast<T>(firstSum.data[item]);
            const T secondRounded =
                CustomArDowncast<T>(secondSum.data[item]);
            result.data[item] = CustomArPairAdd(firstRounded, secondRounded);
        }
        localScratch[index - localStart] = result;
    }

    CustomArBarrierPublish<Ranks>(allSignals, selfSignal, rank);
    P *packedOutput = reinterpret_cast<P *>(output);
    for (int offset = thread; offset < largestPart; offset += stride) {
#pragma unroll
        for (int source = 0; source < Ranks; ++source) {
            const int sourceCount = source == Ranks - 1
                ? packedCount - source * part : part;
            if (offset < sourceCount) {
                const P *sourceScratch =
                    reinterpret_cast<const P *>(allScratch.scratch[source]);
                packedOutput[source * part + offset] = sourceScratch[offset];
            }
        }
    }
}

// Qwen's tensor-parallel row projections reduce a rank-local partial and then
// add a replicated residual. Folding both operations into the direct-read
// kernel removes the rank-0 add/rank-1 copy, in-place scratch output and
// scratch copy-back that the generic graph path otherwise needs. The two
// half-precision additions intentionally preserve the eager TP=2 order:
// (rank0 + rank1) + residual.
template <typename T>
__global__ __launch_bounds__(kCustomArThreads, 1)
void Q4CustomAllReduceAddKernel(CustomArPointers rankData,
                                     CustomArRankSignals allSignals,
                                     CustomArSignal *selfSignal,
                                     const T *__restrict__ residual,
                                     T *__restrict__ output,
                                     int rank, int packedCount) {
    using P = typename CustomArPacked<T>::P;
    CustomArRankData pointers = rankData.Load();
    CustomArBarrierStart<2>(allSignals, selfSignal, rank);
    const P *rank0 = reinterpret_cast<const P *>(pointers.ptrs[0]);
    const P *rank1 = reinterpret_cast<const P *>(pointers.ptrs[1]);
    const P *packedResidual = reinterpret_cast<const P *>(residual);
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < packedCount; index += gridDim.x * blockDim.x) {
        P first = rank0[index];
        P second = rank1[index];
        P residualValue = packedResidual[index];
        CustomArAddPacket<T>(first, second);
        CustomArAddPacket<T>(first, residualValue);
        reinterpret_cast<P *>(output)[index] = first;
    }
    CustomArBarrierFinal<2>(allSignals, selfSignal, rank);
}

template <typename T>
struct CustomArZeroBits;

template <>
struct CustomArZeroBits<half> {
    using Type = uint16_t;
    static constexpr Type positive = 0x0000U;
    static constexpr Type negative = 0x8000U;
};

template <>
struct CustomArZeroBits<__nv_bfloat16> {
    using Type = uint16_t;
    static constexpr Type positive = 0x0000U;
    static constexpr Type negative = 0x8000U;
};

template <>
struct CustomArZeroBits<float> {
    using Type = uint32_t;
    static constexpr Type positive = 0x00000000U;
    static constexpr Type negative = 0x80000000U;
};

template <typename T>
__device__ __forceinline__ void CustomArClearPositiveZero(T &value) {
    using Bits = typename CustomArZeroBits<T>::Type;
    Bits *bits = reinterpret_cast<Bits *>(&value);
    if (*bits == CustomArZeroBits<T>::positive) {
        *bits = CustomArZeroBits<T>::negative;
    }
}

template <typename T>
__device__ __forceinline__ bool CustomArIsPositiveZero(const T &value) {
    using Bits = typename CustomArZeroBits<T>::Type;
    return *reinterpret_cast<const Bits *>(&value) ==
           CustomArZeroBits<T>::positive;
}

template <typename P>
__device__ __forceinline__ void CustomArLoadGlobal16(
        P &value, const void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const char *address = reinterpret_cast<const char *>(base) +
                          (size_t)index * sizeof(P);
    uint4 raw;
    asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(address));
    value = *reinterpret_cast<const P *>(&raw);
}

template <typename P>
__device__ __forceinline__ void CustomArLoadRelaxedSystem16(
        P &value, const void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const char *address = reinterpret_cast<const char *>(base) +
                          (size_t)index * sizeof(P);
    uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(address));
#else
    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(address));
#endif
    value = *reinterpret_cast<const P *>(&raw);
}

template <typename P>
__device__ __forceinline__ void CustomArStoreGlobal16(
        const P &value, void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const uint4 raw = *reinterpret_cast<const uint4 *>(&value);
    char *address = reinterpret_cast<char *>(base) +
                    (size_t)index * sizeof(P);
    asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};" ::
                 "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w),
                 "l"(address));
}

template <typename P>
__device__ __forceinline__ void CustomArStoreRelaxedSystem16(
        const P &value, void *base, int index) {
    static_assert(sizeof(P) == 16 && alignof(P) == 16,
                  "custom all-reduce packets must be 16-byte aligned");
    const uint4 raw = *reinterpret_cast<const uint4 *>(&value);
    char *address = reinterpret_cast<char *>(base) +
                    (size_t)index * sizeof(P);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};" ::
                 "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w),
                 "l"(address));
#else
    asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};" ::
                 "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w),
                 "l"(address));
#endif
}

template <bool UsePdl>
__device__ __forceinline__ void CustomArPdlWait() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000 && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
}

template <bool UsePdl>
__device__ __forceinline__ void CustomArPdlTrigger() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000 && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
#endif
}

// TP=2 Lamport-style push reduction. Each source writes a 16-byte packet only
// to its peer's workspace; each target combines its direct local input with
// the peer packet polled from local memory. Positive zero is the empty-slot
// marker, so transmitted source +0 values are changed to -0.
// Double buffering and a per-block phase counter avoid a whole-grid peer
// barrier while keeping consecutive CUDA Graph replays independent.
template <typename T, bool UsePdl, int Rank>
__global__ __launch_bounds__(1024, 1)
void Q4CustomAllReducePushAddKernel(
        const T *__restrict__ input,
        void *localWorkspace,
        void *peerWorkspace,
        CustomArSignal *selfSignal,
        const T *__restrict__ residual,
        T *__restrict__ output,
        int packedCount, size_t workspaceStride) {
    using P = typename CustomArPacked<T>::P;
    static_assert(Rank == 0 || Rank == 1, "TP=2 rank must be 0 or 1");
    CustomArPdlWait<UsePdl>();

    const int phase = selfSignal->pushCounter[blockIdx.x] & 1U;
    const size_t phaseOffset =
        (size_t)phase * 2ULL * workspaceStride;
    constexpr int peer = Rank ^ 1;
    void *pushPeer =
        reinterpret_cast<char *>(peerWorkspace) +
        phaseOffset + (size_t)Rank * workspaceStride;
    const int globalThread = blockIdx.x * blockDim.x + threadIdx.x;
    const int globalStride = gridDim.x * blockDim.x;

    for (int index = globalThread; index < packedCount;
         index += globalStride) {
        P value;
        CustomArLoadGlobal16(value, input, index);
#pragma unroll
        for (int item = 0; item < CustomArPacked<T>::size; ++item) {
            CustomArClearPositiveZero(value.data[item]);
        }
        CustomArStoreRelaxedSystem16(value, pushPeer, index);
    }

    void *pollPeer =
        reinterpret_cast<char *>(localWorkspace) +
        phaseOffset + (size_t)peer * workspaceStride;
    const P *packedResidual = reinterpret_cast<const P *>(residual);
    P empty{};
    for (int index = globalThread; index < packedCount;
         index += globalStride) {
        P local;
        P remote;
        bool ready;
        CustomArLoadGlobal16(local, input, index);
        do {
            CustomArLoadRelaxedSystem16(remote, pollPeer, index);
            ready = true;
#pragma unroll
            for (int item = 0; item < CustomArPacked<T>::size; ++item) {
                ready = ready &&
                        !CustomArIsPositiveZero(remote.data[item]);
            }
        } while (!ready);

        P residualValue = packedResidual[index];
        if constexpr (Rank == 0) {
            CustomArAddPacket<T>(local, remote);
            CustomArAddPacket<T>(local, residualValue);
            CustomArStoreGlobal16(local, output, index);
        } else {
            CustomArAddPacket<T>(remote, local);
            CustomArAddPacket<T>(remote, residualValue);
            CustomArStoreGlobal16(remote, output, index);
        }
        CustomArStoreGlobal16(empty, pollPeer, index);
    }

    CustomArPdlTrigger<UsePdl>();
    __syncthreads();
    if (threadIdx.x == 0) {
        selfSignal->pushCounter[blockIdx.x]++;
    }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
// BF16 collective/residual rounding stays unchanged. Packed small-row RMSNorm
// uses a 512-thread FP32 square-sum tree; the larger path keeps the established
// 256-thread tree and overlaps affine loads with communication through PDL.
using CustomArNormBF16 = __nv_bfloat16;
__device__ __forceinline__ float CustomArNormRound(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float CustomArNormWarpSum(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}
using CustomArNormPacketType = CustomArPacked<CustomArNormBF16>::P;
__device__ __forceinline__ void CustomArNormPacket(CustomArNormPacketType reduced, CustomArNormBF16 *hidden,
                                                 const float *weight, CustomArNormBF16 *output, float eps,
                                                 float *sums, int t) {
    CustomArNormPacketType residual = ((CustomArNormPacketType *)hidden)[t];
    float4 wa = ((const float4 *)weight)[t * 2], wb = ((const float4 *)weight)[t * 2 + 1];
    float cached[8], affine[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w}, sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        cached[i] = CustomArNormRound((float)residual.data[i] + (float)reduced.data[i]);
        sum += cached[i] * cached[i];
    }
    sum = CustomArNormWarpSum(sum);
    if (t % 32 == 0)
        sums[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        float total = CustomArNormWarpSum(t < 16 ? sums[t] : 0);
        if (t == 0)
            sums[0] = total;
    }
    __syncthreads();
    float scale = rsqrtf(sums[0] / 4096 + eps);
    CustomArNormPacketType norm;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        residual.data[i] = __float2bfloat16_rn(cached[i]);
        norm.data[i] = __float2bfloat16_rn(CustomArNormRound(cached[i] * scale) * affine[i]);
    }
    ((CustomArNormPacketType *)hidden)[t] = residual;
    ((CustomArNormPacketType *)output)[t] = norm;
}
template <int Ranks>
__device__ __forceinline__ CustomArNormPacketType CustomArReducePacket(CustomArRankData p, int offset) {
    CustomArNormPacketType first = ((const CustomArNormPacketType *)p.ptrs[0])[offset];
    float sum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        sum[i] = (float)first.data[i];
#pragma unroll
    for (int peer = 1; peer < Ranks; ++peer) {
        CustomArNormPacketType v = ((const CustomArNormPacketType *)p.ptrs[peer])[offset];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sum[i] += (float)v.data[i];
    }
    CustomArNormPacketType result;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        result.data[i] = __float2bfloat16_rn(sum[i]);
    return result;
}

// Slot zero is no longer needed once this rank has summed the expert rows.
// Each CTA publishes and consumes exactly its own packet range on every rank.
struct ExpertNormPack {
    Q4Mxfp8Activation target;
    const CustomArNormBF16 *residual;
    CustomArNormBF16 *feature;
    int stride;
    __device__ void operator()(int row, int col, CustomArNormBF16 x) const {
        if (feature) feature[size_t(row) * stride + col] = residual[row * 4096 + col];
        if (target.values) {
            const CustomArNormBF16 one[] = {x};
            q4_mxfp8::StoreGroup(target, row, col, one);
        }
    }
};
// Each row is split into eight contiguous 1 KiB slices. Write each slice to
// its reduction owner, so all eight operands of the TP sum are local reads.
template <bool Early>
__global__ void CustomArExpertRowsPeerPush(CustomArRankScratch boxes, CustomArRankSignals signals,
        CustomArNormPacketType *partials, const int32_t *ids, CustomArNormBF16 *out,
        int rank, CustomArNormBF16 *residual, const float *weight, CustomArNormBF16 *normed,
        float eps, Q4Mxfp8Activation next, CustomArNormBF16 *feature, int featureStride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    const int row = blockIdx.x, t = threadIdx.x;
    if (!residual || next.values) cudaTriggerProgrammaticLaunchCompletion();
    unsigned mask = 0;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        int id;
        asm volatile("ld.global.s32 %0, [%1];" : "=r"(id) : "l"(ids + row * 8 + slot) : "memory");
        mask |= unsigned(id >= 0) << slot;
    }
    if constexpr (Early) {
        if (residual) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(weight + t * 8) : "memory");
            asm volatile("prefetch.global.L2 [%0];" :: "l"(residual + row * 4096 + t * 8) : "memory");
        }
        q4core::cuda_pdl::Wait();
    }
    auto box = [&](int peer) { return static_cast<CustomArNormPacketType *>(boxes.scratch[peer]); };
    {
        const int col = t;
        auto reduce = [&](auto all) {
            float2 sums[4]{};
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                if (!all && !(mask & (1u << slot))) continue;
                const auto value = partials[(row * 8 + slot) * 512 + col];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&value)[i]);
                    sums[i].x += f.x;
                    sums[i].y += f.y;
                }
            }
            CustomArNormPacketType result;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                reinterpret_cast<__nv_bfloat162 *>(&result)[i] = __floats2bfloat162_rn(sums[i].x, sums[i].y);
            return result;
        };
        const auto result = mask == 255 ? reduce(std::true_type{}) : reduce(std::false_type{});
        CustomArStoreGlobal16(result, box(col / 64), (row * 8 + rank) * 64 + col % 64);
    }
    // The second rendezvous of the previous invocation protects the incoming
    // slices. This first rendezvous also retires reads of its returned row.
    __syncthreads();
    CustomArBarrierStart<8>(signals, signals.signals[rank], rank);
    __shared__ CustomArNormPacketType slice[64];
    if (t < 64) {
        float sum[8]{};
#pragma unroll
        for (int peer = 0; peer < 8; ++peer) {
            const auto x = box(rank)[(row * 8 + peer) * 64 + t];
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += float(x.data[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) slice[t].data[i] = __float2bfloat16_rn(sum[i]);
    }
    __syncthreads();
    const auto reduced = slice[t % 64];
    CustomArStoreGlobal16(reduced, box(t / 64), 4096 + row * 512 + rank * 64 + t % 64);
    CustomArBarrierPublish<8>(signals, signals.signals[rank], rank);
    const int offset = row * 512 + t;
    const auto result = box(rank)[4096 + offset];
    reinterpret_cast<CustomArNormPacketType *>(out)[offset] = result;
    if (!residual) return;
    auto h = reinterpret_cast<const CustomArNormPacketType *>(residual)[offset];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        reinterpret_cast<__nv_bfloat162 *>(&h)[i] = __hadd2(
            reinterpret_cast<const __nv_bfloat162 *>(&h)[i],
            reinterpret_cast<const __nv_bfloat162 *>(&result)[i]);
    reinterpret_cast<CustomArNormPacketType *>(residual)[offset] = h;
    if (feature) {
        auto *dst = feature + size_t(row) * featureStride + t * 8;
        if (!(reinterpret_cast<uintptr_t>(dst) & 15))
            *reinterpret_cast<CustomArNormPacketType *>(dst) = h;
        else
            for (int i = 0; i < 8; ++i) dst[i] = h.data[i];
    }
    __shared__ CustomArNormPacketType rowHidden[512];
    __shared__ float partial[8];
    rowHidden[t] = h;
    __syncthreads();
    // Preserve the 256-lane reference sum tree before packing eight BF16s per lane.
    if (t < 256) {
        const auto *values = reinterpret_cast<const CustomArNormBF16 *>(rowHidden);
        float sum = 0.f;
#pragma unroll
        for (int i = t; i < 4096; i += 256) {
            const float x = float(values[i]);
            sum += x * x;
        }
        sum = q4core::cuda::WarpSum(sum);
        if (t % 32 == 0) partial[t / 32] = sum;
    }
    __syncthreads();
    const int lane = t % 32;
    const float inv = rsqrtf(q4core::cuda::WarpSum(lane < 8 ? partial[lane] : 0.f) / 4096.f + eps);
    CustomArNormPacketType normalized;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        normalized.data[i] = __float2bfloat16_rn(float(__float2bfloat16_rn(float(h.data[i]) * inv)) * weight[t * 8 + i]);
    reinterpret_cast<CustomArNormPacketType *>(normed)[offset] = normalized;
    if (next.values) q4_mxfp8::Store8(next, row, t * 8, *reinterpret_cast<const uint4 *>(&normalized));
#endif
}

template <int Ranks, bool Norm = false>
__global__ void CustomArExpertRowsKernel(CustomArPointers registered, CustomArRankSignals signals,
        CustomArSignal *self, CustomArNormPacketType *local, const int32_t *ids, CustomArNormBF16 *out,
        int rank, int packets, int rowPackets, int topk, CustomArNormBF16 *residual = nullptr,
        const float *weight = nullptr, CustomArNormBF16 *normed = nullptr, float eps = 0, Q4Mxfp8Activation next = {},
        CustomArNormBF16 *feature = nullptr, int featureStride = 0) {
    const CustomArRankData peers = registered.Load();
    const int base = blockIdx.x * (Norm ? 512 : blockDim.x) + threadIdx.x;
    constexpr int parts = Norm ? 2 : 1;
    int offsets[parts];
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int packet = base + part * blockDim.x;
        if (packet >= packets) continue;
        const int row = packet / rowPackets;
        const int first = row * topk * rowPackets + packet % rowPackets;
        offsets[part] = first;
        float sum[8] = {};
        for (int slot = 0; slot < (Norm ? 8 : topk); ++slot) {
            if (ids[row * topk + slot] < 0) continue;
            const auto value = local[first + slot * rowPackets];
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += float(value.data[i]);
        }
        CustomArNormPacketType result;
#pragma unroll
        for (int i = 0; i < 8; ++i) result.data[i] = __float2bfloat16_rn(sum[i]);
        local[first] = result;
    }
    __syncthreads();
    CustomArBarrierStart<Ranks>(signals, self, rank);
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int packet = base + part * blockDim.x;
        if (packet < packets)
            reinterpret_cast<CustomArNormPacketType *>(out)[packet] = CustomArReducePacket<Ranks>(peers, offsets[part]);
    }
    CustomArBarrierFinal<Ranks>(signals, self, rank);
    if constexpr (Norm) {
        __syncthreads();
        q4core::cuda_norm::AddRMSNormBody<CustomArNormBF16, 4096, true, false>(
            residual, out, weight, normed, 4096, eps, false, ExpertNormPack{next, residual, feature, featureStride});
    }
}

#endif

struct CustomArState {
    std::mutex mutex;
    std::condition_variable condition;
    std::atomic<bool> runtimeEnabled{false};
    std::atomic<uint32_t> enabledPaths{0};
    bool resetting = false;
    bool initializing = false;
    int activeCalls = 0;
    bool initAttempted = false;
    bool initialized = false;
    bool logged = false;
    uint64_t ncclGeneration = 0;
    std::vector<int> devices;
    std::map<int, int> rankByDevice;
    CustomArRankSignals allSignals{};
    CustomArRankScratch allScratch{};
    CustomArRankScratch expertBoxes{};
    CustomArPushWorkspaces allPushWorkspaces{};
    std::unique_ptr<CustomArTaggedPeer> taggedPeer;
    int hopperSignalSlots = 0;
    void *inplaceScratch[kCustomArMaxRanks]{};
    int pushBlocks = 0;
    bool sm120EightRanks = false, expertRowsPush = false;
    bool pushAvailable = false;
    bool pushUsePdl = false;
    bool captureFallbackLogged = false;
    std::map<std::vector<uintptr_t>, std::vector<CustomArRankData *> > registrations;

    std::atomic<uint64_t> generation{0};
    int arrived = 0;
    int pendingCount = 0;
    int pendingType = -1;
    bool pendingMismatch = false;
    bool pendingTransientInputs = false;
    // Per-rank call ordinals identify *which* tensor a peer is on.  The
    // pointer tuple alone pairs ranks by arrival order, so any asymmetry in
    // the ranks' collective call streams shifts every later round (silent
    // wrong results, or an out-of-range read of a freed peer buffer).
    uint64_t rankCallSequence[kCustomArMaxRanks]{};
    uint64_t pendingSequences[kCustomArMaxRanks]{};
    bool sequenceDesyncLogged = false;
    bool lastRegistrationOk = false;
    bool lastRegistrationMissDuringCapture = false;
    std::vector<void *> pendingInputs;
    std::vector<char> pendingCapturing;
    // Pointer-local guard results (non-null and 16-byte aligned).  Unlike the
    // byte size and dtype, a pointer's alignment can differ from rank to rank,
    // so this must not be decided locally: every rank folds its own flag in
    // here and the rendezvous makes the launch-or-fall-back decision
    // collective.
    std::vector<char> pendingAligned;
    // Every rank consumes the published round before the next round can finish.
    // A successful round uses either a stable map entry or the inline peer tuple.
    const std::vector<CustomArRankData *> *lastRegistration = nullptr;
    CustomArRankData lastInputs{};
};

CustomArState &GetCustomArState() {
    static CustomArState *state = new CustomArState();
    return *state;
}

struct CustomArAllocation {
    int device = -1;
    void *pointer = nullptr;
    std::unique_ptr<CustomArTaggedPeer> taggedPeer;
};

std::vector<CustomArAllocation> DetachCustomArAllocationsLocked(
        CustomArState &state) {
    std::vector<CustomArAllocation> allocations;
    if (state.taggedPeer) {
        allocations.push_back({-1, nullptr, std::move(state.taggedPeer)});
    }
    auto collect = [&](int rank, void *pointer) {
        if (pointer != nullptr && rank >= 0 &&
            rank < (int)state.devices.size()) {
            allocations.push_back({state.devices[rank], pointer});
        }
    };
    for (int rank = 0; rank < (int)state.devices.size() &&
                         rank < kCustomArMaxRanks; ++rank) {
        collect(rank, state.allSignals.signals[rank]);
        collect(rank, state.inplaceScratch[rank]);
        collect(rank, state.allPushWorkspaces.workspaces[rank]);
    }
    for (const auto &registration : state.registrations) {
        for (int rank = 0; rank < (int)registration.second.size(); ++rank) {
            collect(rank, registration.second[rank]);
        }
    }
    state.allSignals = CustomArRankSignals{};
    state.allScratch = CustomArRankScratch{};
    state.expertBoxes = CustomArRankScratch{};
    state.allPushWorkspaces = CustomArPushWorkspaces{};
    for (void *&scratch : state.inplaceScratch) {
        scratch = nullptr;
    }
    state.pushBlocks = 0;
    state.pushAvailable = false;
    state.pushUsePdl = false;
    state.lastRegistration = nullptr;
    state.registrations.clear();
    return allocations;
}

void DrainAndReleaseCustomArAllocations(
        const std::vector<int> &devices,
        const std::vector<CustomArAllocation> &allocations) {
    int originalDevice = Q4CudaGetDevice();
    for (int device : devices) {
        Q4CudaSetDevice(device);
        Q4CudaSyncDevice(device);
    }
    for (const CustomArAllocation &allocation : allocations) {
        if (allocation.taggedPeer) {
            allocation.taggedPeer->ReleaseAfterDrain();
            continue;
        }
        if (allocation.device < 0 || allocation.pointer == nullptr) {
            continue;
        }
        Q4CudaSetDevice(allocation.device);
        Q4CudaFree(allocation.pointer);
    }
    if (originalDevice >= 0) {
        Q4CudaSetDevice(originalDevice);
    }
}

constexpr size_t CustomArMaxBytes() {
    // Allow large Layer-0 dense MLP reductions (up to B=512 DP8 -> 32 MiB) in one shot.
    return 32ULL * 1024ULL * 1024ULL;
}

bool CustomArUseTwoStage(size_t ranks, size_t bytes) {
    const size_t threshold = ranks <= 4 ? 512ULL * 1024ULL :
        (ranks >= 8 ? 48ULL * 1024ULL : 256ULL * 1024ULL);
    return ranks > 2 && bytes >= threshold;
}

bool CustomArUsePushAdd(const CustomArState &state, size_t bytes) {
    return state.devices.size() == 2 && state.pushAvailable &&
           bytes <= kCustomArPushMaxBytes;
}

uint32_t CustomArPathFor(size_t ranks, size_t bytes, int dataType) {
    // TP>=4 changes algorithm at this boundary. TP=2 remains one-stage, but
    // separating its bandwidth-oriented messages prevents a decode win from
    // automatically opting large prefill tensors into the same policy.
    bool large = ranks == 2
        ? bytes >= kCustomArAutoTp2LargeBoundary
        : CustomArUseTwoStage(ranks, bytes);
    uint32_t fp16Path = large
        ? kCustomArFp16LargePath : kCustomArFp16SmallPath;
    if (dataType == q4core::DataType::BFLOAT16) {
        return fp16Path << 2;
    }
    if (dataType == q4core::DataType::FLOAT32) {
        return fp16Path << 4;
    }
    return fp16Path;
}

bool CustomArPathEnabled(const CustomArState &state, size_t bytes,
                         int dataType) {
    if (!state.runtimeEnabled.load(std::memory_order_acquire)) {
        return false;
    }
    uint32_t enabled = state.enabledPaths.load(std::memory_order_acquire);
    return (enabled & CustomArPathFor(
        state.devices.size(), bytes, dataType)) != 0;
}

class CustomArCallLease {
public:
    CustomArCallLease() = default;
    CustomArCallLease(const CustomArCallLease &) = delete;
    CustomArCallLease &operator=(const CustomArCallLease &) = delete;

    ~CustomArCallLease() {
        Release();
    }

    bool Acquire(CustomArState &target, size_t bytes, int dataType,
                 int deviceId, bool requireEnabledPath, int &rank) {
        std::lock_guard<std::mutex> lock(target.mutex);
        if (target.resetting || !target.initialized ||
            target.ncclGeneration != Q4GetNcclGeneration() ||
            (requireEnabledPath &&
             !CustomArPathEnabled(target, bytes, dataType))) {
            return false;
        }
        auto rankIt = target.rankByDevice.find(deviceId);
        if (rankIt == target.rankByDevice.end()) {
            return false;
        }
        target.activeCalls++;
        state = &target;
        rank = rankIt->second;
        Q4CudaGraphRecordCollective();
        return true;
    }

private:
    void Release() {
        if (state == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(state->mutex);
        state->activeCalls--;
        state->condition.notify_all();
        state = nullptr;
    }

    CustomArState *state = nullptr;
};

bool CustomArBuffersDisjoint(const void *a, size_t bytesA, const void *b, size_t bytesB) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x >= bytesA : x - y >= bytesB;
}

size_t CustomArTypeBytes(int dataType) {
    if (dataType == q4core::DataType::FLOAT16 ||
        dataType == q4core::DataType::BFLOAT16) {
        return 2;
    }
    if (dataType == q4core::DataType::FLOAT32) {
        return 4;
    }
    return 0;
}

bool BuildCustomArRegistration(CustomArState &state,
                               const std::vector<void *> &inputs,
                               std::vector<CustomArRankData *> &rankData) {
    CustomArRankData hostData{};
    for (int rank = 0; rank < (int)inputs.size(); ++rank) {
        hostData.ptrs[rank] = inputs[rank];
    }
    int originalDevice = Q4CudaGetDevice();
    rankData.assign(inputs.size(), nullptr);
    bool ok = true;
    for (int rank = 0; rank < (int)inputs.size(); ++rank) {
        Q4CudaSetDevice(state.devices[rank]);
        // Registration runs on the last arriving worker, including for its
        // peers' devices. Their pools may contain temporaries returned while
        // writes are still queued on another per-thread stream. Drain those
        // writers before reusing storage for this persistent pointer table.
        // This is only the cold registration path; cached tuples and graph
        // replay do not synchronize here.
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        rankData[rank] = reinterpret_cast<CustomArRankData *>(
            Q4CudaMalloc(sizeof(CustomArRankData)));
        if (rankData[rank] == nullptr) {
            ok = false;
            break;
        }
        cudaError_t copyState = cudaMemcpy(rankData[rank], &hostData,
                                           sizeof(hostData),
                                           cudaMemcpyHostToDevice);
        // The last arriving worker publishes metadata for every GPU on its
        // own per-thread streams. A pageable H2D cudaMemcpy may return before
        // the device copy completes; the other workers consume these tables
        // on different streams as soon as the host rendezvous is released.
        // Finish each cold registration before publishing the pointer tuple.
        if (copyState == cudaSuccess) {
            copyState = cudaStreamSynchronize(cudaStreamPerThread);
        }
        if (copyState != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
    }
    Q4CudaSetDevice(originalDevice);
    if (!ok) {
        std::vector<CustomArAllocation> allocations;
        for (int rank = 0; rank < (int)rankData.size(); ++rank) {
            if (rankData[rank] != nullptr) {
                allocations.push_back({state.devices[rank], rankData[rank]});
            }
        }
        DrainAndReleaseCustomArAllocations(state.devices, allocations);
        rankData.assign(inputs.size(), nullptr);
    }
    return ok;
}

bool FindOrRegisterCustomArPointers(CustomArState &state, int rank,
                                    void *input, int count, int dataType,
                                    bool localEligible,
                                    CustomArPointers &rankData,
                                    int hostSpinMicroseconds = 0) {
    // Registration is itself collective.  A local-pointer-only lookup is
    // unsafe because allocators can reuse an address on some ranks but not on
    // others; hit ranks would launch while miss ranks wait for registration.
    // Rendezvous on the full pointer tuple every time.  CUDA Graph replay does
    // not execute this host path, so steady-state decode pays no host barrier.
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t captureState = cudaStreamIsCapturing(cudaStreamPerThread,
                                                     &captureStatus);
    bool captureQueryOk = captureState == cudaSuccess;
    bool capturing = captureQueryOk &&
                     captureStatus != cudaStreamCaptureStatusNone;
    if (!captureQueryOk) {
        cudaGetLastError();
    }

    std::unique_lock<std::mutex> lock(state.mutex);
    uint64_t waitGeneration = state.generation;
    if (state.arrived == 0) {
        state.pendingTransientInputs = false;
        state.pendingCount = count;
        state.pendingType = dataType;
        state.pendingMismatch = false;
        state.pendingInputs.assign(state.devices.size(), nullptr);
        state.pendingCapturing.assign(state.devices.size(), 0);
        state.pendingAligned.assign(state.devices.size(), 0);
    } else if (state.pendingCount != count || state.pendingType != dataType) {
        state.pendingMismatch = true;
    }
    if (rank < 0 || rank >= (int)state.pendingInputs.size() ||
        state.pendingInputs[rank] != nullptr) {
        state.pendingMismatch = true;
    } else {
        state.pendingInputs[rank] = input;
        state.pendingCapturing[rank] = capturing ? 1 : 0;
        state.pendingAligned[rank] = localEligible ? 1 : 0;
        state.pendingSequences[rank] = state.rankCallSequence[rank]++;
    }
    state.pendingMismatch = state.pendingMismatch || !captureQueryOk;
    state.pendingTransientInputs |= customArTransientInputs;
    state.arrived++;

    if (state.arrived == (int)state.devices.size()) {
        const auto &inputs = state.pendingInputs;
        bool inputsValid = !state.pendingMismatch;
        for (void *ptr : inputs) {
            inputsValid = inputsValid && ptr != nullptr;
        }
        // Fold in every rank's local pointer-eligibility (non-null and 16-byte
        // aligned).  A rank with an unusable local view must not have bailed
        // out before arriving here: had it done so its peers would spin in this
        // rendezvous, or in the device barrier, forever.  One bad rank now
        // drops all ranks to NCCL together.
        for (char eligible : state.pendingAligned) {
            inputsValid = inputsValid && eligible != 0;
        }
        // A desynchronised call stream shifts the arrival-order pairing by
        // one; refuse the round so it falls back to NCCL instead of
        // reducing the wrong peer tensor (or reading a freed buffer).
        for (int other = 1; other < (int)state.devices.size() && inputsValid;
             ++other) {
            if (state.pendingSequences[other] != state.pendingSequences[0]) {
                inputsValid = false;
                state.pendingMismatch = true;
                if (rank == 0 && !state.sequenceDesyncLogged) {
                    state.sequenceDesyncLogged = true;
                    std::fprintf(stderr,
                                 "[fastq4] custom all-reduce call "
                                 "sequences desynchronized across ranks; "
                                 "falling back to NCCL.\n");
                    std::fflush(stderr);
                }
            }
        }
        state.lastRegistration = nullptr;
        state.lastRegistrationMissDuringCapture = false;
        state.lastRegistrationOk = inputsValid;
        if (state.pendingTransientInputs) {
            std::copy(inputs.begin(), inputs.end(), state.lastInputs.ptrs);
        } else if (inputsValid) {
            std::vector<uintptr_t> key;
            key.reserve(inputs.size());
            for (void *ptr : inputs) {
                key.push_back(reinterpret_cast<uintptr_t>(ptr));
            }
            auto existing = state.registrations.find(key);
            if (existing != state.registrations.end()) {
                state.lastRegistration = &existing->second;
            } else if (std::any_of(state.pendingCapturing.begin(), state.pendingCapturing.end(),
                                   [](char value) { return value != 0; })) {
                state.lastRegistrationMissDuringCapture = true;
            } else {
                const auto registrationInputs = inputs;
                std::vector<CustomArRankData *> tables;
                lock.unlock();
                const bool ok = BuildCustomArRegistration(state, registrationInputs, tables);
                lock.lock();
                if (ok) {
                    auto entry = state.registrations.emplace(std::move(key), std::move(tables));
                    state.lastRegistration = &entry.first->second;
                }
            }
            state.lastRegistrationOk = state.lastRegistration != nullptr;
        }
        state.arrived = 0;
        state.generation++;
        state.condition.notify_all();
    } else {
        // Dedicated decode submitters can meet without a scheduler wake-up.
        // Keep the full tuple/eligibility rendezvous and its sleeping fallback;
        // only the generation is read without holding the registration mutex.
        if (hostSpinMicroseconds > 0 && !capturing) {
            const auto deadline = std::chrono::steady_clock::now() +
                std::chrono::microseconds(hostSpinMicroseconds);
            lock.unlock();
            unsigned spins = 0;
            while (state.generation.load(std::memory_order_acquire) == waitGeneration) {
                if ((++spins & 63U) == 0) {
                    if (std::chrono::steady_clock::now() >= deadline) break;
                    std::this_thread::yield();
                }
            }
            lock.lock();
        }
        state.condition.wait(lock, [&state, waitGeneration]() {
            return state.generation != waitGeneration;
        });
    }

    if (!state.lastRegistrationOk) {
        if (state.lastRegistrationMissDuringCapture) {
            // Registration allocates device metadata and copies the peer
            // pointer tuple, so it cannot be built while a stream is being
            // captured.  No custom kernel has launched yet, and the
            // rendezvous above makes this miss collective across all ranks.
            // Let the caller capture its NCCL/non-fused fallback instead of
            // poisoning an otherwise valid graph.
            if (rank == 0 && !state.captureFallbackLogged) {
                state.captureFallbackLogged = true;
                std::fprintf(stderr,
                             "[fastq4] custom all-reduce is falling back "
                             "inside CUDA Graph for pointer tuples first "
                             "seen during capture.\n");
                std::fflush(stderr);
            }
        }
        return false;
    }
    if (!state.lastRegistration) {
        rankData.registered = nullptr;
        rankData.inputs = state.lastInputs;
        return true;
    }
    const auto &tables = *state.lastRegistration;
    if (rank < 0 || rank >= (int)tables.size() || tables[rank] == nullptr) {
        return false;
    }
    rankData.registered = tables[rank];
    return true;
}

template <typename T>
bool LaunchCustomAr(CustomArState &state, CustomArPointers rankData,
                    T *output, int rank, int count, bool writeAfterBarrier, int threads) {
    constexpr int packedWidth = CustomArPacked<T>::size;
    int packedCount = count / packedWidth;
    const size_t bytes = (size_t)count * sizeof(T);
    const bool useTwoStage = CustomArUseTwoStage(state.devices.size(), bytes);
    // In the two-stage algorithm every rank reduces only its 1/RANKS shard
    // and then gathers equally sized peer shards.  Size the grid for that
    // largest shard; using the full tensor count creates RANKS-1 idle blocks
    // for DSpark's 7/8-row hidden states and multiplies barrier traffic.
    const int ranks = (int)state.devices.size();
    int workPackedCount = useTwoStage
        ? packedCount / ranks + packedCount % ranks
        : packedCount;
    int blocks = std::max(1, std::min(kCustomArMaxBlocks,
                          (workPackedCount + threads - 1) /
                              threads));
#define CUSTOM_AR_RANK_CASE(RANKS)                                           \
    case RANKS:                                                              \
        if (useTwoStage) {                                                   \
            Q4CustomAllReduceTwoStageKernel<T, RANKS>                   \
                <<<blocks, threads, 0, cudaStreamPerThread>>>(               \
                    rankData, state.allSignals,                              \
                    state.allSignals.signals[rank], state.allScratch,        \
                    output, rank, packedCount);                              \
        } else {                                                             \
            Q4CustomAllReduceKernel<T, RANKS>                           \
                <<<blocks, threads, 0, cudaStreamPerThread>>>(               \
                    rankData, state.allSignals,                              \
                    state.allSignals.signals[rank], output, rank,            \
                    packedCount, writeAfterBarrier);                         \
        }                                                                    \
        break
    switch (state.devices.size()) {
        CUSTOM_AR_RANK_CASE(2);
        CUSTOM_AR_RANK_CASE(4);
        CUSTOM_AR_RANK_CASE(6);
        CUSTOM_AR_RANK_CASE(8);
        default:
            return false;
    }
#undef CUSTOM_AR_RANK_CASE
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        Q4CudaSetThreadError();
        std::fprintf(stderr,
                     "[fastq4] custom all-reduce launch failed on GPU %d: %s.\n",
                     state.devices[rank], cudaGetErrorString(launchState));
        std::fflush(stderr);
        return false;
    }
    return true;
}

template <typename T>
bool LaunchCustomArAdd(CustomArState &state, CustomArPointers rankData,
                       const T *input, const T *residual, T *output,
                       int rank, int count) {
    if (state.devices.size() != 2) {
        return false;
    }
    constexpr int packedWidth = CustomArPacked<T>::size;
    int packedCount = count / packedWidth;
    const size_t bytes = (size_t)count * sizeof(T);
    if (CustomArUsePushAdd(state, bytes)) {
        // Match the compact pull kernel's occupancy for decode-sized
        // messages. Launching one CTA per SM left most CTAs empty at B8 and
        // displaced adjacent CUDA Graph work without improving PCIe traffic.
        int threads = kCustomArThreads;
        while (threads < 1024 &&
               (packedCount + threads - 1) / threads > state.pushBlocks) {
            threads *= 2;
        }
        const int blocks = std::max(
            1, std::min(state.pushBlocks,
                        (packedCount + threads - 1) / threads));
        cudaError_t launchState = cudaSuccess;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
        if (state.pushUsePdl) {
            cudaLaunchConfig_t config{};
            config.gridDim = dim3(blocks);
            config.blockDim = dim3(threads);
            config.dynamicSmemBytes = 0;
            config.stream = cudaStreamPerThread;
            cudaLaunchAttribute attribute{};
            attribute.id =
                cudaLaunchAttributeProgrammaticStreamSerialization;
            attribute.val.programmaticStreamSerializationAllowed = 1;
            config.attrs = &attribute;
            config.numAttrs = 1;
            if (rank == 0) {
                launchState = cudaLaunchKernelEx(
                    &config,
                    Q4CustomAllReducePushAddKernel<T, true, 0>,
                    input, state.allPushWorkspaces.workspaces[0],
                    state.allPushWorkspaces.workspaces[1],
                    state.allSignals.signals[0], residual, output,
                    packedCount, kCustomArPushMaxBytes);
            } else {
                launchState = cudaLaunchKernelEx(
                    &config,
                    Q4CustomAllReducePushAddKernel<T, true, 1>,
                    input, state.allPushWorkspaces.workspaces[1],
                    state.allPushWorkspaces.workspaces[0],
                    state.allSignals.signals[1], residual, output,
                    packedCount, kCustomArPushMaxBytes);
            }
        } else
#endif
        {
            if (rank == 0) {
                Q4CustomAllReducePushAddKernel<T, false, 0>
                    <<<blocks, threads, 0, cudaStreamPerThread>>>(
                        input, state.allPushWorkspaces.workspaces[0],
                        state.allPushWorkspaces.workspaces[1],
                        state.allSignals.signals[0], residual, output,
                        packedCount, kCustomArPushMaxBytes);
            } else {
                Q4CustomAllReducePushAddKernel<T, false, 1>
                    <<<blocks, threads, 0, cudaStreamPerThread>>>(
                        input, state.allPushWorkspaces.workspaces[1],
                        state.allPushWorkspaces.workspaces[0],
                        state.allSignals.signals[1], residual, output,
                        packedCount, kCustomArPushMaxBytes);
            }
            launchState = cudaGetLastError();
        }
        if (launchState != cudaSuccess) {
            Q4CudaSetThreadError();
            std::fprintf(stderr,
                         "[fastq4] fused push all-reduce-add launch failed "
                         "on GPU %d: %s.\n",
                         state.devices[rank],
                         cudaGetErrorString(launchState));
            std::fflush(stderr);
            return false;
        }
        return true;
    }

    int blocks = std::max(1, std::min(kCustomArMaxBlocks,
                          (packedCount + kCustomArThreads - 1) /
                              kCustomArThreads));
    Q4CustomAllReduceAddKernel<T>
        <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(
            rankData, state.allSignals, state.allSignals.signals[rank],
            residual, output, rank, packedCount);
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        Q4CudaSetThreadError();
        std::fprintf(stderr,
                     "[fastq4] fused custom all-reduce-add launch failed "
                     "on GPU %d: %s.\n",
                     state.devices[rank], cudaGetErrorString(launchState));
        std::fflush(stderr);
        return false;
    }
    return true;
}

template <typename T>
bool LaunchCustomArPairAdd(CustomArState &state,
                           CustomArPointers firstRankData,
                           CustomArPointers secondRankData,
                           T *output, int rank, int count) {
    constexpr int packedWidth = CustomArPacked<T>::size;
    const int packedCount = count / packedWidth;
    const size_t bytes = (size_t)count * sizeof(T);
    const bool useTwoStage = CustomArUseTwoStage(state.devices.size(), bytes);
    const int ranks = (int)state.devices.size();
    const int workPackedCount = useTwoStage
        ? packedCount / ranks + packedCount % ranks
        : packedCount;
    const int blocks = std::max(
        1, std::min(kCustomArMaxBlocks,
                    (workPackedCount + kCustomArThreads - 1) /
                        kCustomArThreads));
#define CUSTOM_AR_PAIR_RANK_CASE(RANKS)                              \
    case RANKS:                                                      \
        if (useTwoStage) {                                           \
            Q4CustomAllReducePairAddTwoStageKernel<T, RANKS>    \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(\
                    firstRankData, secondRankData, state.allSignals, \
                    state.allSignals.signals[rank], state.allScratch,\
                    output, rank, packedCount);                      \
        } else {                                                     \
            Q4CustomAllReducePairAddKernel<T, RANKS>            \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(\
                    firstRankData, secondRankData, state.allSignals, \
                    state.allSignals.signals[rank], state.allScratch,\
                    output, rank, packedCount);                      \
        }                                                            \
        break
    switch (state.devices.size()) {
        CUSTOM_AR_PAIR_RANK_CASE(2);
        CUSTOM_AR_PAIR_RANK_CASE(4);
        CUSTOM_AR_PAIR_RANK_CASE(6);
        CUSTOM_AR_PAIR_RANK_CASE(8);
        default:
            return false;
    }
#undef CUSTOM_AR_PAIR_RANK_CASE
    cudaError_t launchState = cudaGetLastError();
    if (launchState != cudaSuccess) {
        Q4CudaSetThreadError();
        std::fprintf(stderr,
                     "[fastq4] paired custom all-reduce-add launch failed "
                     "on GPU %d: %s.\n",
                     state.devices[rank], cudaGetErrorString(launchState));
        std::fflush(stderr);
        return false;
    }
    return true;
}

// Registration/eligibility is complete before this function enqueues work.
// Keep one-row and batched reductions on the same rank-ordered arithmetic.
bool LaunchRegisteredCustomAr(CustomArState &state, CustomArPointers rankData,
                              void *data, void *dest, int count, int dataType,
                              int deviceId, int rank, int rowElements) {
    const size_t bytes = (size_t)count * CustomArTypeBytes(dataType);
    const size_t policyBytes = rowElements
        ? (size_t)rowElements * CustomArTypeBytes(dataType) : bytes;
    if (dataType == q4core::DataType::FLOAT16 && state.taggedPeer &&
        state.taggedPeer->TryLaunchVoltaHalf(data, dest, count, rank)) {
        if (cudaGetLastError() == cudaSuccess) return true;
        Q4CudaSetThreadError();
        return false;
    }
    if ((dataType == q4core::DataType::BFLOAT16 || dataType == q4core::DataType::FLOAT32) &&
        state.taggedPeer && state.taggedPeer->CanUse(count, dataType == q4core::DataType::FLOAT32)) {
        const bool launched = state.taggedPeer->Launch(
            data, dest, count, rank, dataType == q4core::DataType::FLOAT32);
        if (cudaGetLastError() != cudaSuccess) {
            Q4CudaSetThreadError();
            return false;
        }
        return launched;
    }
    const bool useTwoStage = CustomArUseTwoStage(state.devices.size(), bytes);
    // A small block of decode rows gives each rank only a few KiB of the
    // reduce-scatter shard. More, smaller CTAs overlap peer-read latency while
    // retaining every start/publish barrier and the rank-ordered FP32 sum.
    // Row-wise collectives keep their existing compact geometry.
    const bool compactRows = rowElements > 0 && count > rowElements &&
        count / rowElements <= 8 && policyBytes <= kCustomArAutoSmallBytes;
    // A two-stage shard of at most 32 KiB otherwise occupies only one or
    // two 512-thread CTAs. Smaller CTAs overlap peer traffic on more SMs.
    const bool smallShard = state.devices.size() == 8 && bytes <= 256 * 1024;
    const int threads = !useTwoStage ? kCustomArThreads : compactRows ? 64 :
        smallShard ? 128 : kCustomArThreads;
    const bool fusedCopyBack =
        data == dest && !useTwoStage &&
        bytes <= (size_t)kCustomArMaxBlocks * kCustomArThreads * 16 &&
        CustomArFusedCopyBackEnabledByEnv();
    // Two-stage reduction is already safe in-place.  Decode-sized one-stage
    // reductions keep their result in registers until every peer has consumed
    // the inputs; larger messages retain the established scratch copy-back.
    void *kernelDest = data == dest && !useTwoStage && !fusedCopyBack
        ? state.inplaceScratch[rank] : dest;
    bool launched = false;
    if (dataType == q4core::DataType::FLOAT16) {
        launched = LaunchCustomAr(state, rankData,
                                  reinterpret_cast<half *>(kernelDest),
                                  rank, count, fusedCopyBack, threads);
    } else if (dataType == q4core::DataType::BFLOAT16) {
        launched = LaunchCustomAr(
            state, rankData, reinterpret_cast<__nv_bfloat16 *>(kernelDest),
            rank, count, fusedCopyBack, threads);
    } else if (dataType == q4core::DataType::FLOAT32) {
        launched = LaunchCustomAr(state, rankData,
                                  reinterpret_cast<float *>(kernelDest),
                                  rank, count, fusedCopyBack, threads);
    }
    if (!launched) {
        return false;
    }
    if (kernelDest != dest) {
        cudaError_t copyState = cudaMemcpyAsync(
            dest, kernelDest, bytes, cudaMemcpyDeviceToDevice,
            cudaStreamPerThread);
        if (copyState != cudaSuccess) {
            Q4CudaSetThreadError();
            std::fprintf(stderr,
                         "[fastq4] custom all-reduce copy-back failed on "
                         "GPU %d: %s.\n",
                         deviceId, cudaGetErrorString(copyState));
            std::fflush(stderr);
            return false;
        }
    }
    return true;
}

bool RunCustomArCandidate(void *data, void *dest, int count,
                          int dataType, int deviceId,
                          bool requireEnabledPath = false, int rowElements = 0,
                          int hostSpinMicroseconds = 0) {
    if (count <= 0 || rowElements < 0 || (rowElements && count % rowElements)) {
        return false;
    }
    // The kernels access data/dest as 16-byte aligned packets; a misaligned or
    // null view would fault on the device (cudaErrorMisalignedAddress, Xid
    // 13).  Whether *this* rank's pointers are usable is local information and
    // must not be decided here: a rank that returned early would leave its
    // peers waiting in the rendezvous (or in the device barrier) forever.
    // Record the flag and let the collective rendezvous below drop every rank
    // to NCCL together.
    const bool localEligible = data != nullptr && dest != nullptr &&
        (((uintptr_t)data | (uintptr_t)dest) & 15u) == 0;
    size_t typeBytes = CustomArTypeBytes(dataType);
    size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    int rank = -1;
    CustomArCallLease lease;
    // Both custom kernels sum ranks 0..N-1 in FP32 and round once.
    // Keep that arithmetic when a verification block crosses the automatic
    // message-size threshold; otherwise switching to NCCL changes logits.
    const size_t policyBytes = rowElements ? (size_t)rowElements * typeBytes : bytes;
    if (policyBytes % 16 != 0) return false;
    if (!lease.Acquire(state, policyBytes, dataType, deviceId,
                       requireEnabledPath, rank)) {
        return false;
    }

    CustomArPointers rankData{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count,
                                        dataType, localEligible, rankData, hostSpinMicroseconds)) {
        return false;
    }
    return LaunchRegisteredCustomAr(state, rankData, data, dest, count,
                                    dataType, deviceId, rank, rowElements);
}

bool RunCustomArPairAddCandidate(void *first, void *second, void *dest,
                                 int count, int dataType, int deviceId,
                                 bool requireEnabledPath = false) {
    if (count <= 0) {
        return false;
    }
    // The kernel reads first/second and writes dest as 16-byte aligned
    // packets; a misaligned or null view would fault on the device
    // (cudaErrorMisalignedAddress, Xid 13).  This is local information, so it
    // goes into the collective rendezvous rather than an early return (see
    // RunCustomArCandidate).
    const bool localEligible = first != nullptr && second != nullptr &&
        dest != nullptr &&
        (((uintptr_t)first | (uintptr_t)second | (uintptr_t)dest) & 15u) == 0;
    const size_t typeBytes = CustomArTypeBytes(dataType);
    const size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    int rank = -1;
    CustomArCallLease lease;
    if (!lease.Acquire(state, bytes, dataType, deviceId,
                       requireEnabledPath, rank)) {
        return false;
    }

    CustomArPointers firstRankData{};
    CustomArPointers secondRankData{};
    if (!FindOrRegisterCustomArPointers(
            state, rank, first, count, dataType, localEligible,
            firstRankData) ||
        !FindOrRegisterCustomArPointers(
            state, rank, second, count, dataType, localEligible,
            secondRankData)) {
        return false;
    }
    if (dataType == q4core::DataType::FLOAT16) {
        return LaunchCustomArPairAdd(
            state, firstRankData, secondRankData,
            reinterpret_cast<half *>(dest), rank, count);
    }
    if (dataType == q4core::DataType::BFLOAT16) {
        return LaunchCustomArPairAdd(
            state, firstRankData, secondRankData,
            reinterpret_cast<__nv_bfloat16 *>(dest), rank, count);
    }
    if (dataType == q4core::DataType::FLOAT32) {
        return LaunchCustomArPairAdd(
            state, firstRankData, secondRankData,
            reinterpret_cast<float *>(dest), rank, count);
    }
    return false;
}

bool RunCustomArAddCandidate(void *data, void *dest, int count,
                             int dataType, int deviceId,
                             bool requireEnabledPath = false) {
    if (count <= 0) {
        return false;
    }
    // The kernel reads data/dest as 16-byte aligned packets; a misaligned or
    // null view would fault on the device (cudaErrorMisalignedAddress, Xid
    // 13).  This is local information, so it goes into the collective
    // rendezvous rather than an early return (see RunCustomArCandidate).
    const bool localEligible = data != nullptr && dest != nullptr &&
        (((uintptr_t)data | (uintptr_t)dest) & 15u) == 0;
    size_t typeBytes = CustomArTypeBytes(dataType);
    size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    int rank = -1;
    CustomArCallLease lease;
    if (!lease.Acquire(state, bytes, dataType, deviceId,
                       requireEnabledPath, rank) ||
        state.devices.size() != 2) {
        return false;
    }

    CustomArPointers rankData{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count,
                                        dataType, localEligible, rankData)) {
        return false;
    }
    if (dataType == q4core::DataType::FLOAT16) {
        return LaunchCustomArAdd(
            state, rankData, reinterpret_cast<const half *>(data),
            reinterpret_cast<const half *>(dest),
            reinterpret_cast<half *>(dest), rank, count);
    }
    if (dataType == q4core::DataType::BFLOAT16) {
        return LaunchCustomArAdd(
            state, rankData, reinterpret_cast<const __nv_bfloat16 *>(data),
            reinterpret_cast<const __nv_bfloat16 *>(dest),
            reinterpret_cast<__nv_bfloat16 *>(dest), rank, count);
    }
    if (dataType == q4core::DataType::FLOAT32) {
        return LaunchCustomArAdd(
            state, rankData, reinterpret_cast<const float *>(data),
            reinterpret_cast<const float *>(dest),
            reinterpret_cast<float *>(dest), rank, count);
    }
    return false;
}

class CustomArThreadBarrier {
public:
    explicit CustomArThreadBarrier(int participants)
        : participants(participants) {
    }

    bool Wait(bool localOk = true) {
        std::unique_lock<std::mutex> lock(mutex);
        int waitGeneration = generation;
        roundOk = roundOk && localOk;
        arrived++;
        if (arrived == participants) {
            lastResult = roundOk;
            roundOk = true;
            arrived = 0;
            generation++;
            condition.notify_all();
            return lastResult;
        }
        condition.wait(lock, [&]() { return generation != waitGeneration; });
        return lastResult;
    }

private:
    int participants;
    int arrived = 0;
    int generation = 0;
    bool roundOk = true;
    bool lastResult = true;
    std::mutex mutex;
    std::condition_variable condition;
};

using CustomArRankOperation = std::function<bool(int)>;

bool RunCustomArRankOperation(const std::vector<int> &devices,
                              int iterations,
                              const CustomArRankOperation &operation,
                              float &averageUs) {
    if (devices.empty() || iterations <= 0) {
        return false;
    }
    CustomArThreadBarrier barrier((int)devices.size());
    std::vector<char> rankOk(devices.size(), 0);
    std::vector<float> rankMilliseconds(devices.size(), 0.0f);
    std::vector<std::thread> workers;
    workers.reserve(devices.size());
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        workers.emplace_back([&, rank]() {
            cudaEvent_t begin = nullptr;
            cudaEvent_t end = nullptr;
            bool setupOk = cudaSetDevice(devices[rank]) == cudaSuccess;
            setupOk = setupOk &&
                cudaEventCreateWithFlags(&begin, cudaEventDefault) == cudaSuccess;
            setupOk = setupOk &&
                cudaEventCreateWithFlags(&end, cudaEventDefault) == cudaSuccess;
            bool run = barrier.Wait(setupOk);
            bool localOk = setupOk && run;
            if (run) {
                Q4CudaClearThreadError();
                if (cudaEventRecord(begin, cudaStreamPerThread) != cudaSuccess) {
                    localOk = false;
                }
                for (int iteration = 0; iteration < iterations; ++iteration) {
                    bool iterationOk = operation(rank);
                    localOk = localOk && iterationOk;
                }
                if (cudaEventRecord(end, cudaStreamPerThread) != cudaSuccess ||
                    cudaEventSynchronize(end) != cudaSuccess) {
                    localOk = false;
                }
                if (localOk &&
                    cudaEventElapsedTime(&rankMilliseconds[rank], begin, end) !=
                        cudaSuccess) {
                    localOk = false;
                }
                localOk = localOk && !Q4CudaGetThreadError();
            }
            if (begin != nullptr) {
                cudaEventDestroy(begin);
            }
            if (end != nullptr) {
                cudaEventDestroy(end);
            }
            if (!localOk) {
                cudaGetLastError();
            }
            rankOk[rank] = localOk ? 1 : 0;
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
    bool ok = std::all_of(rankOk.begin(), rankOk.end(),
                          [](char value) { return value != 0; });
    if (!ok) {
        return false;
    }
    float slowestMilliseconds = *std::max_element(
        rankMilliseconds.begin(), rankMilliseconds.end());
    averageUs = slowestMilliseconds * 1000.0f / (float)iterations;
    return std::isfinite(averageUs) && averageUs > 0.0f;
}

bool CaptureCustomArRankGraphs(const std::vector<int> &devices,
                               const CustomArRankOperation &operation,
                               std::vector<cudaGraphExec_t> &execs) {
    execs.assign(devices.size(), nullptr);
    CustomArThreadBarrier barrier((int)devices.size());
    std::vector<char> rankOk(devices.size(), 0);
    std::vector<std::thread> workers;
    workers.reserve(devices.size());
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        workers.emplace_back([&, rank]() {
            bool setupOk = cudaSetDevice(devices[rank]) == cudaSuccess &&
                cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
            if (!barrier.Wait(setupOk)) {
                rankOk[rank] = 0;
                return;
            }

            Q4CudaClearThreadError();
            cudaGraph_t graph = nullptr;
            bool began = cudaStreamBeginCapture(
                cudaStreamPerThread, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            bool allBegan = barrier.Wait(began);
            if (!allBegan) {
                if (began) {
                    cudaStreamEndCapture(cudaStreamPerThread, &graph);
                    if (graph != nullptr) {
                        cudaGraphDestroy(graph);
                    }
                }
                cudaGetLastError();
                rankOk[rank] = 0;
                return;
            }

            bool operationOk = operation(rank) &&
                !Q4CudaGetThreadError();
            bool allOperationsOk = barrier.Wait(operationOk);
            cudaError_t endState = cudaStreamEndCapture(
                cudaStreamPerThread, &graph);
            bool localOk = allOperationsOk && endState == cudaSuccess &&
                graph != nullptr;
            if (localOk) {
                localOk = cudaGraphInstantiate(
                    &execs[rank], graph, nullptr, nullptr, 0) == cudaSuccess;
            }
            if (graph != nullptr) {
                cudaGraphDestroy(graph);
            }
            if (!localOk) {
                cudaGetLastError();
            }
            rankOk[rank] = localOk ? 1 : 0;
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
    return std::all_of(rankOk.begin(), rankOk.end(),
                       [](char value) { return value != 0; });
}

void DestroyCustomArRankGraphs(const std::vector<int> &devices,
                               std::vector<cudaGraphExec_t> &execs) {
    for (int rank = 0; rank < (int)execs.size(); ++rank) {
        if (execs[rank] == nullptr) {
            continue;
        }
        cudaSetDevice(devices[rank]);
        cudaGraphExecDestroy(execs[rank]);
        execs[rank] = nullptr;
    }
}

struct CustomArBenchBuffers {
    std::vector<void *> inputs;
    std::vector<void *> outputs;
};

void FreeCustomArBenchBuffers(const std::vector<int> &devices,
                              CustomArBenchBuffers &buffers) {
    int originalDevice = Q4CudaGetDevice();
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        Q4CudaSetDevice(devices[rank]);
        if (rank < (int)buffers.inputs.size() &&
            buffers.inputs[rank] != nullptr) {
            cudaFree(buffers.inputs[rank]);
        }
        if (rank < (int)buffers.outputs.size() &&
            buffers.outputs[rank] != nullptr) {
            cudaFree(buffers.outputs[rank]);
        }
    }
    Q4CudaSetDevice(originalDevice);
    buffers.inputs.clear();
    buffers.outputs.clear();
}

bool AllocateCustomArBenchBuffers(const std::vector<int> &devices,
                                  size_t bytes,
                                  CustomArBenchBuffers &buffers) {
    buffers.inputs.assign(devices.size(), nullptr);
    buffers.outputs.assign(devices.size(), nullptr);
    int originalDevice = Q4CudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)devices.size(); ++rank) {
        Q4CudaSetDevice(devices[rank]);
        if (cudaMalloc(&buffers.inputs[rank], bytes) != cudaSuccess ||
            cudaMalloc(&buffers.outputs[rank], bytes) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
    }
    Q4CudaSetDevice(originalDevice);
    if (!ok) {
        FreeCustomArBenchBuffers(devices, buffers);
    }
    return ok;
}

template <typename T>
T CustomArHostFromFloat(float value);

template <>
half CustomArHostFromFloat<half>(float value) {
    return __float2half(value);
}

template <>
__nv_bfloat16 CustomArHostFromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <>
float CustomArHostFromFloat<float>(float value) {
    return value;
}

template <typename T>
float CustomArHostToFloat(T value);

template <>
float CustomArHostToFloat<half>(half value) {
    return __half2float(value);
}

template <>
float CustomArHostToFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <>
float CustomArHostToFloat<float>(float value) {
    return value;
}

template <typename T>
bool CheckCustomArCorrectnessTyped(const CustomArState &state,
                                   CustomArBenchBuffers &buffers,
                                   size_t bytes, int dataType) {
    const int count = (int)(bytes / sizeof(T));
    std::vector<float> expected(count, 0.0f);
    std::vector<T> host(count);
    int originalDevice = Q4CudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)state.devices.size() && ok; ++rank) {
        for (int index = 0; index < count; ++index) {
            float value = (float)(rank + 1) +
                (float)(index % 17) * 0.03125f;
            host[index] = CustomArHostFromFloat<T>(value);
            expected[index] += CustomArHostToFloat<T>(host[index]);
        }
        Q4CudaSetDevice(state.devices[rank]);
        // The rank workers consume these buffers on other per-thread streams.
        // Pageable H2D copies and memset may still be running when they return.
        ok = cudaMemcpy(buffers.inputs[rank], host.data(), bytes,
                        cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemset(buffers.outputs[rank], 0, bytes) == cudaSuccess &&
             cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
        }
    }
    Q4CudaSetDevice(originalDevice);
    if (!ok) {
        return false;
    }

    float ignoredUs = 0.0f;
    ok = RunCustomArRankOperation(
        state.devices, 1,
        [&](int rank) {
            return RunCustomArCandidate(
                buffers.inputs[rank], buffers.outputs[rank], count,
                dataType, state.devices[rank]);
        },
        ignoredUs);
    if (!ok) {
        return false;
    }

    for (int rank = 0; rank < (int)state.devices.size() && ok; ++rank) {
        Q4CudaSetDevice(state.devices[rank]);
        if (cudaMemcpy(host.data(), buffers.outputs[rank], bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        for (int index = 0; index < count; ++index) {
            float expectedRounded = CustomArHostToFloat<T>(
                CustomArHostFromFloat<T>(expected[index]));
            float actual = CustomArHostToFloat<T>(host[index]);
            if (!std::isfinite(actual) || std::fabs(actual - expectedRounded) > 0.001f) {
                std::fprintf(stderr,
                             "[fastq4] custom all-reduce self-test "
                             "mismatch on GPU %d at element %d: expected "
                             "%.6f, got %.6f.\n",
                             state.devices[rank], index,
                             expectedRounded, actual);
                ok = false;
                break;
            }
        }
    }
    Q4CudaSetDevice(originalDevice);
    return ok;
}

bool CheckCustomArCorrectness(const CustomArState &state,
                              CustomArBenchBuffers &buffers,
                              size_t bytes, int dataType) {
    if (dataType == q4core::DataType::FLOAT16) {
        return CheckCustomArCorrectnessTyped<half>(
            state, buffers, bytes, dataType);
    }
    if (dataType == q4core::DataType::BFLOAT16) {
        return CheckCustomArCorrectnessTyped<__nv_bfloat16>(
            state, buffers, bytes, dataType);
    }
    if (dataType == q4core::DataType::FLOAT32) {
        return CheckCustomArCorrectnessTyped<float>(
            state, buffers, bytes, dataType);
    }
    return false;
}

bool ZeroCustomArBenchInputs(const std::vector<int> &devices,
                             CustomArBenchBuffers &buffers,
                             size_t bytes) {
    int originalDevice = Q4CudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)devices.size() && ok; ++rank) {
        Q4CudaSetDevice(devices[rank]);
        ok = cudaMemset(buffers.inputs[rank], 0, bytes) == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
        }
    }
    Q4CudaSetDevice(originalDevice);
    return ok;
}

float CustomArMedian(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

bool BenchmarkCustomArPath(const CustomArState &state,
                           CustomArBenchBuffers &buffers,
                           size_t bytes, int dataType, bool useCudaGraph,
                           float &customUs, float &ncclUs) {
    size_t typeBytes = CustomArTypeBytes(dataType);
    if (typeBytes == 0 || bytes % typeBytes != 0) {
        return false;
    }
    const int count = (int)(bytes / typeBytes);
    CustomArRankOperation eagerCustom = [&](int rank) {
        return RunCustomArCandidate(
            buffers.inputs[rank], buffers.inputs[rank], count,
            dataType, state.devices[rank]);
    };
    CustomArRankOperation eagerNccl = [&](int rank) {
        Q4NcclAllReduceNoCustom(
            buffers.inputs[rank], buffers.inputs[rank], count,
            dataType, state.devices[rank]);
        return !Q4CudaGetThreadError();
    };

    std::vector<cudaGraphExec_t> customGraphs;
    std::vector<cudaGraphExec_t> ncclGraphs;
    CustomArRankOperation measuredCustom = eagerCustom;
    CustomArRankOperation measuredNccl = eagerNccl;
    float ignoredUs = 0.0f;

    // Register the benchmark pointer tuple outside capture so this benchmark
    // measures the custom path instead of the graph-safe NCCL fallback.
    if (!ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
        !RunCustomArRankOperation(state.devices, 1, eagerCustom, ignoredUs)) {
        return false;
    }

    if (useCudaGraph) {
        if (!CaptureCustomArRankGraphs(
                state.devices, eagerCustom, customGraphs) ||
            !CaptureCustomArRankGraphs(
                state.devices, eagerNccl, ncclGraphs)) {
            DestroyCustomArRankGraphs(state.devices, customGraphs);
            DestroyCustomArRankGraphs(state.devices, ncclGraphs);
            return false;
        }
        measuredCustom = [&](int rank) {
            return cudaGraphLaunch(customGraphs[rank], cudaStreamPerThread) ==
                cudaSuccess;
        };
        measuredNccl = [&](int rank) {
            return cudaGraphLaunch(ncclGraphs[rank], cudaStreamPerThread) ==
                cudaSuccess;
        };
    }

    auto cleanupGraphs = [&]() {
        DestroyCustomArRankGraphs(state.devices, customGraphs);
        DestroyCustomArRankGraphs(state.devices, ncclGraphs);
    };
    constexpr int warmupIterations = 8;
    int iterations = bytes <= kCustomArAutoSmallBytes ? 100 : 20;
    if (!ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
        !RunCustomArRankOperation(
            state.devices, warmupIterations, measuredCustom, ignoredUs) ||
        !ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
        !RunCustomArRankOperation(
            state.devices, warmupIterations, measuredNccl, ignoredUs)) {
        cleanupGraphs();
        return false;
    }

    std::vector<float> customSamples;
    std::vector<float> ncclSamples;
    // Alternate order and take five samples so clock ramp and a single busy
    // sample cannot flip the startup policy near the selection margin.
    for (int round = 0; round < 5; ++round) {
        float firstUs = 0.0f;
        float secondUs = 0.0f;
        CustomArRankOperation &first =
            (round & 1) == 0 ? measuredCustom : measuredNccl;
        CustomArRankOperation &second =
            (round & 1) == 0 ? measuredNccl : measuredCustom;
        if (!ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
            !RunCustomArRankOperation(
                state.devices, iterations, first, firstUs) ||
            !ZeroCustomArBenchInputs(state.devices, buffers, bytes) ||
            !RunCustomArRankOperation(
                state.devices, iterations, second, secondUs)) {
            cleanupGraphs();
            return false;
        }
        if ((round & 1) == 0) {
            customSamples.push_back(firstUs);
            ncclSamples.push_back(secondUs);
        } else {
            ncclSamples.push_back(firstUs);
            customSamples.push_back(secondUs);
        }
    }
    cleanupGraphs();
    customUs = CustomArMedian(customSamples);
    ncclUs = CustomArMedian(ncclSamples);
    return std::isfinite(customUs) && std::isfinite(ncclUs) &&
        customUs > 0.0f && ncclUs > 0.0f;
}

uint32_t SelectCustomArPaths(CustomArState &state, bool benchmarkPerformance) {
    struct ScopedNcclForceSync {
        bool previous = Q4CudaGetNcclForceSync();
        ScopedNcclForceSync() {
            Q4CudaSetNcclForceSync(false);
        }
        ~ScopedNcclForceSync() {
            Q4CudaSetNcclForceSync(previous);
        }
    } scopedNcclForceSync;

    const bool useCudaGraph = q4core::GetBackendOptions().cudaGraph;
    struct PathCase {
        uint32_t bit;
        size_t bytes;
        int dataType;
        const char *typeName;
        const char *sizeName;
    };
    const PathCase paths[] = {
        {kCustomArFp16SmallPath, kCustomArAutoSmallBytes,
         (int)q4core::DataType::FLOAT16, "FP16", "small"},
        {kCustomArFp16LargePath, kCustomArAutoLargeBytes,
         (int)q4core::DataType::FLOAT16, "FP16", "large"},
        {kCustomArBf16SmallPath, kCustomArAutoSmallBytes,
         (int)q4core::DataType::BFLOAT16, "BF16", "small"},
        {kCustomArBf16LargePath, kCustomArAutoLargeBytes,
         (int)q4core::DataType::BFLOAT16, "BF16", "large"},
        {kCustomArFloatSmallPath, kCustomArAutoSmallBytes,
         (int)q4core::DataType::FLOAT32, "FP32", "small"},
        {kCustomArFloatLargePath, kCustomArAutoLargeBytes,
         (int)q4core::DataType::FLOAT32, "FP32", "large"},
    };

    uint32_t enabledPaths = 0;
    for (const PathCase &path : paths) {
        CustomArBenchBuffers buffers;
        if (!AllocateCustomArBenchBuffers(state.devices, path.bytes, buffers)) {
            std::fprintf(stderr,
                         "[fastq4] custom all-reduce self-test could not "
                         "allocate the %s %s-message buffers; keeping NCCL "
                         "for that path.\n",
                         path.typeName, path.sizeName);
            continue;
        }
        bool correctnessOk = CheckCustomArCorrectness(
            state, buffers, path.bytes, path.dataType);
        float customUs = 0.0f;
        float ncclUs = 0.0f;
        bool benchmarkOk = correctnessOk && (!benchmarkPerformance ||
            BenchmarkCustomArPath(state, buffers, path.bytes, path.dataType,
                                  useCudaGraph, customUs, ncclUs));
        FreeCustomArBenchBuffers(state.devices, buffers);

        if (!correctnessOk) {
            std::fprintf(stderr,
                         "[fastq4] custom all-reduce self-test failed "
                         "correctness for the %s %s-message path; using "
                         "NCCL.\n",
                         path.typeName, path.sizeName);
            continue;
        }
        if (!benchmarkPerformance) {
            enabledPaths |= path.bit;
            std::fprintf(stderr,
                         "[fastq4] custom all-reduce self-test: %zu GPUs, "
                         "%s %s %zu KiB: correctness passed -> custom preferred.\n",
                         state.devices.size(), path.typeName, path.sizeName,
                         (size_t)(path.bytes / 1024ULL));
            continue;
        }
        if (!benchmarkOk) {
            std::fprintf(stderr,
                         "[fastq4] custom all-reduce auto-test could not "
                         "benchmark the %s %s-message %s path; using NCCL.\n",
                         path.typeName, path.sizeName,
                         useCudaGraph ? "CUDA Graph" : "eager");
            continue;
        }

        bool faster = customUs <= ncclUs * kCustomArAutoRequiredRatio;
        if (faster) {
            enabledPaths |= path.bit;
        }
        std::fprintf(stderr,
                     "[fastq4] custom all-reduce auto-test: %zu GPUs, %s, "
                     "%s %s %zu KiB: custom %.3f us, NCCL %.3f us -> %s "
                     "(requires >= %.0f%% speedup).\n",
                     state.devices.size(),
                     useCudaGraph ? "CUDA Graph replay" : "eager",
                     path.typeName, path.sizeName,
                     (size_t)(path.bytes / 1024ULL),
                     customUs, ncclUs,
                     faster ? "custom enabled" : "NCCL retained",
                     (1.0f - kCustomArAutoRequiredRatio) * 100.0f);
    }
    std::fflush(stderr);
    return enabledPaths;
}

}  // namespace


q4core::TransientAllReduceInputs::TransientAllReduceInputs(bool enabled)
    : previous(customArTransientInputs) {
    customArTransientInputs |= enabled;
}

q4core::TransientAllReduceInputs::~TransientAllReduceInputs() {
    customArTransientInputs = previous;
}


bool Q4CudaCustomAllReduceEnabled() {
    CustomArState &state = GetCustomArState();
    if (!state.runtimeEnabled.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    return !state.resetting && state.initialized &&
        state.ncclGeneration == Q4GetNcclGeneration();
}

bool Q4CudaCustomAllReduceMatches(const std::vector<int>& devices) {
    CustomArState &state = GetCustomArState();
    if (!state.runtimeEnabled.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    return !state.resetting && state.initialized &&
        state.ncclGeneration == Q4GetNcclGeneration() &&
        state.devices == devices;
}

bool Q4CudaCustomAllReduceCanRun(int count, int dataType,
                                      int deviceId) {
    if (count <= 0) {
        return false;
    }
    size_t typeBytes = CustomArTypeBytes(dataType);
    size_t bytes = (size_t)count * typeBytes;
    if (typeBytes == 0 || bytes == 0 || bytes > CustomArMaxBytes() ||
        bytes % 16 != 0) {
        return false;
    }
    CustomArState &state = GetCustomArState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return !state.resetting && state.initialized &&
        state.ncclGeneration == Q4GetNcclGeneration() &&
        CustomArPathEnabled(state, bytes, dataType) &&
        state.rankByDevice.find(deviceId) != state.rankByDevice.end();
}

void Q4CudaCustomAllReduceReset() {
    CustomArState &state = GetCustomArState();
    std::vector<int> oldDevices;
    std::vector<CustomArAllocation> allocations;
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        // Stop publishing the old policy before waiting. Calls which already
        // acquired a lease are allowed to enqueue their final kernels; the
        // device drain below keeps their GPU-side state alive until completion.
        state.enabledPaths.store(0, std::memory_order_release);
        state.runtimeEnabled.store(false, std::memory_order_release);
        state.resetting = true;
        state.condition.wait(lock, [&state]() {
            return !state.initializing && state.activeCalls == 0;
        });

        oldDevices = state.devices;
        allocations = DetachCustomArAllocationsLocked(state);
        state.rankByDevice.clear();
        state.initialized = false;
        state.initAttempted = false;
        state.logged = false;
        state.ncclGeneration = 0;
        state.devices.clear();
        state.arrived = 0;
        state.pendingCount = 0;
        state.pendingType = -1;
        state.pendingMismatch = false;
        for (uint64_t &sequence : state.rankCallSequence) {
            sequence = 0;
        }
        for (uint64_t &sequence : state.pendingSequences) {
            sequence = 0;
        }
        state.sequenceDesyncLogged = false;
        state.lastRegistrationOk = false;
        state.lastRegistrationMissDuringCapture = false;
        state.captureFallbackLogged = false;
        state.pendingInputs.clear();
        state.pendingCapturing.clear();
        state.pendingAligned.clear();
        state.generation++;
    }

    DrainAndReleaseCustomArAllocations(oldDevices, allocations);

    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.resetting = false;
        state.condition.notify_all();
    }
}

bool Q4CudaCustomAllReduceInit(const std::vector<int> &devices) {
    CustomArEnableMode mode = CustomArModeFromEnv();
    if (mode == CustomArEnableMode::Disabled) {
        LogCustomArDisabledOnce();
        return false;
    }
    const bool autoMode = mode == CustomArEnableMode::Auto;
    if (devices.size() != 2 && devices.size() != 4 &&
        devices.size() != 6 && devices.size() != 8) {
        return false;
    }
    const uint64_t ncclGeneration = Q4GetNcclGeneration();
    if (ncclGeneration == 0) {
        return false;
    }

    CustomArState &state = GetCustomArState();
    std::unique_lock<std::mutex> lock(state.mutex);
    state.condition.wait(lock, [&state]() {
        return !state.resetting && !state.initializing;
    });
    if (state.initialized) {
        return state.runtimeEnabled.load(std::memory_order_relaxed) &&
               state.devices == devices &&
               state.ncclGeneration == ncclGeneration;
    }
    if (state.initAttempted) {
        return false;
    }
    state.initAttempted = true;
    state.initializing = true;
    state.devices = devices;
    state.sm120EightRanks = devices.size() == 8;
    state.expertRowsPush = state.sm120EightRanks;
    state.ncclGeneration = ncclGeneration;
    state.rankByDevice.clear();
    state.pushBlocks = 0;
    state.pushAvailable = false;
    state.pushUsePdl = false;

    int originalDevice = Q4CudaGetDevice();
    bool ok = true;
    for (int rank = 0; rank < (int)devices.size() && ok; ++rank) {
        int device = devices[rank];
        state.rankByDevice[device] = rank;
        Q4CudaSetDevice(device);
        state.sm120EightRanks = state.sm120EightRanks && Q4CudaRuntimeArch() == 120;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
        if (state.expertRowsPush) {
            cudaFuncAttributes image{};
            state.expertRowsPush = state.sm120EightRanks &&
                cudaFuncGetAttributes(&image, CustomArExpertRowsPeerPush<true>) == cudaSuccess &&
                image.ptxVersion >= 120 && image.maxThreadsPerBlock >= 512;
            if (!state.expertRowsPush) cudaGetLastError();
        }
#else
        state.expertRowsPush = false;
#endif
        for (int peer : devices) {
            if (peer == device) {
                continue;
            }
            int canAccess = 0;
            cudaError_t peerState = cudaDeviceCanAccessPeer(&canAccess,
                                                             device, peer);
            if (peerState != cudaSuccess || !canAccess) {
                if (peerState != cudaSuccess) {
                    cudaGetLastError();
                }
                ok = false;
                break;
            }
            peerState = cudaDeviceEnablePeerAccess(peer, 0);
            if (peerState == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            } else if (peerState != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }
        CustomArSignal *signal = reinterpret_cast<CustomArSignal *>(
            Q4CudaMalloc(sizeof(CustomArSignal)));
        if (signal == nullptr) {
            ok = false;
            break;
        }
        state.allSignals.signals[rank] = signal;
        if (cudaMemset(signal, 0, sizeof(CustomArSignal)) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        // The one-stage direct-read algorithm cannot overwrite an input before
        // every peer has consumed it. fastq4's TP reductions are normally
        // in-place, so reduce into a fixed per-rank scratch buffer and enqueue
        // the copy-back after the kernel's final cross-GPU barrier.
        size_t scratchBytes = CustomArMaxBytes();
        const size_t expertOffset = scratchBytes;
        if (state.expertRowsPush) scratchBytes += 2 * 8 * 4096 * sizeof(uint16_t);
        state.inplaceScratch[rank] = Q4CudaMalloc(scratchBytes);
        if (state.inplaceScratch[rank] == nullptr) {
            ok = false;
            break;
        }
        state.allScratch.scratch[rank] = state.inplaceScratch[rank];
        if (state.expertRowsPush)
            state.expertBoxes.scratch[rank] = static_cast<char *>(state.inplaceScratch[rank]) + expertOffset;
    }
    const bool wantPush = ok && devices.size() == 2 &&
                          CustomArPushEnabledFromEnv();
    if (wantPush) {
        bool pushOk = true;
        int minSmCount = kCustomArPushMaxBlocks;
        int minComputeMajor = 100;
        for (int device : devices) {
            Q4CudaSetDevice(device);
            int smCount = 0;
            int computeMajor = 0;
            if (cudaDeviceGetAttribute(&smCount,
                                       cudaDevAttrMultiProcessorCount,
                                       device) != cudaSuccess ||
                cudaDeviceGetAttribute(&computeMajor,
                                       cudaDevAttrComputeCapabilityMajor,
                                       device) != cudaSuccess ||
                smCount <= 0) {
                cudaGetLastError();
                pushOk = false;
                break;
            }
            minSmCount = std::min(minSmCount, smCount);
            minComputeMajor = std::min(minComputeMajor, computeMajor);
        }
        const size_t workspaceBytes =
            2ULL * devices.size() * kCustomArPushMaxBytes;
        for (int rank = 0; rank < (int)devices.size() && pushOk; ++rank) {
            Q4CudaSetDevice(devices[rank]);
            void *workspace = Q4CudaMalloc(workspaceBytes);
            state.allPushWorkspaces.workspaces[rank] = workspace;
            if (workspace == nullptr ||
                cudaMemset(workspace, 0, workspaceBytes) != cudaSuccess) {
                cudaGetLastError();
                pushOk = false;
                break;
            }
        }
        if (pushOk) {
            state.pushBlocks = CustomArPushBlocksFromEnv(minSmCount);
            state.pushAvailable = state.pushBlocks > 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
            state.pushUsePdl = minComputeMajor >= 9 &&
                               CustomArPushPdlEnabledFromEnv();
#endif
        } else {
            for (int rank = 0; rank < (int)devices.size(); ++rank) {
                void *workspace = state.allPushWorkspaces.workspaces[rank];
                if (workspace == nullptr) {
                    continue;
                }
                Q4CudaSetDevice(devices[rank]);
                Q4CudaFree(workspace);
                state.allPushWorkspaces.workspaces[rank] = nullptr;
            }
        }
    }
    if (ok) {
        for (int device : devices) {
            Q4CudaSetDevice(device);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
        }
    }
    if (ok) {
        state.taggedPeer = CustomArTaggedPeer::Create(devices);
    }
    Q4CudaSetDevice(originalDevice);
    if (!ok) {
        state.enabledPaths.store(0, std::memory_order_release);
        state.runtimeEnabled.store(false, std::memory_order_release);
        std::vector<int> failedDevices = state.devices;
        std::vector<CustomArAllocation> failedAllocations =
            DetachCustomArAllocationsLocked(state);
        state.rankByDevice.clear();
        state.devices.clear();
        state.ncclGeneration = 0;
        lock.unlock();
        DrainAndReleaseCustomArAllocations(failedDevices,
                                           failedAllocations);
        lock.lock();
        state.initializing = false;
        state.condition.notify_all();
        lock.unlock();
        std::fprintf(stderr,
                     "[fastq4] graph-safe custom all-reduce is unavailable; "
                     "falling back to NCCL.\n");
        std::fflush(stderr);
        return false;
    }
    state.initialized = true;
    state.enabledPaths.store(kCustomArAllPaths, std::memory_order_release);
    // Keep the public path disabled while selection exercises the private
    // candidate. Concurrent callers safely retain NCCL until selection ends.
    state.runtimeEnabled.store(false, std::memory_order_release);
    const bool pushAvailable = state.pushAvailable;
    lock.unlock();

    bool policyPublished = false;
    auto publishPolicy = [&](uint32_t enabledPaths) {
        std::lock_guard<std::mutex> publishLock(state.mutex);
        bool valid = !state.resetting && state.initialized &&
            state.devices == devices &&
            state.ncclGeneration == ncclGeneration &&
            ncclGeneration == Q4GetNcclGeneration();
        if (valid) {
            state.enabledPaths.store(enabledPaths, std::memory_order_release);
            state.runtimeEnabled.store(enabledPaths != 0,
                                       std::memory_order_release);
        } else {
            state.enabledPaths.store(0, std::memory_order_release);
            state.runtimeEnabled.store(false, std::memory_order_release);
        }
        policyPublished = valid;
        state.initializing = false;
        state.condition.notify_all();
        return valid && enabledPaths != 0;
    };

    if (mode == CustomArEnableMode::Forced) {
        bool enabled = publishPolicy(kCustomArAllPaths);
        if (!enabled) {
            return false;
        }
        std::fprintf(stderr,
                     "[fastq4] graph-safe custom all-reduce force-enabled "
                     "for %zu GPUs%s.\n",
                     devices.size(),
                     pushAvailable
                         ? "; TP=2 fused push path enabled" : "");
        std::fflush(stderr);
        return true;
    }

    uint32_t enabledPaths = SelectCustomArPaths(state, autoMode);
    bool enabled = publishPolicy(enabledPaths);
    if (!policyPublished) {
        return false;
    }
    if (enabledPaths == 0) {
        std::fprintf(stderr,
                     "[fastq4] custom all-reduce %s mode retained NCCL "
                     "for every tested path.\n", autoMode ? "auto" : "prefer");
    } else {
        int selectedPathCount = 0;
        for (uint32_t bit = 1; bit <= kCustomArFloatLargePath; bit <<= 1) {
            selectedPathCount += (enabledPaths & bit) != 0 ? 1 : 0;
        }
        std::fprintf(stderr,
                     "[fastq4] custom all-reduce %s for %zu GPUs "
                     "(%d of 6 dtype/message paths).\n",
                     autoMode ? "auto-selected" : "preferred",
                     devices.size(), selectedPathCount);
    }
    std::fflush(stderr);
    return enabled;
}

bool Q4CudaCustomAllReduce(void *data, void *dest, int count,
                                int dataType, int deviceId) {
    return RunCustomArCandidate(data, dest, count, dataType, deviceId, true);
}

bool Q4CudaCustomBroadcastFp32(const void *send, void *recv, int count, int device) {
    if (Q4CudaRuntimeArch() != 75) return false;
    auto &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, size_t(count) * sizeof(float), q4core::FLOAT32, device, true, rank) ||
        !state.taggedPeer || !state.taggedPeer->TryBroadcastFp32(send, recv, count, rank)) return false;
    // Never retry with NCCL once either rank has submitted a tagged collective.
    if (cudaPeekAtLastError() != cudaSuccess) Q4CudaSetThreadError();
    return true;
}

// The consumer lives on the first device. Peers publish their BF16 inputs
// and keep them alive through the final barrier without reading other shards.
bool Q4CudaCustomReduceOwnerBF16(void *data, int count, int owner, int device) {
    if (count <= 0 || count % 8 || size_t(count) * 2 > CustomArMaxBytes()) return false;
    auto &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    const int type = q4core::DataType::BFLOAT16;
    if (!lease.Acquire(state, size_t(count) * 2, type, device, true, rank) ||
        state.devices.size() != 8 || state.devices.front() != owner) return false;
    CustomArPointers pointers{};
    const bool eligible = data && (reinterpret_cast<uintptr_t>(data) % 16 == 0);
    if (!FindOrRegisterCustomArPointers(state, rank, data, count, type, eligible, pointers)) return false;
    const int packed = count / 8;
    const int threads = 128;
    const int blocks = std::min(kCustomArMaxBlocks, (packed + threads - 1) / threads);
    Q4CustomAllReduceKernel<__nv_bfloat16, 8, true><<<blocks, threads, 0, cudaStreamPerThread>>>(
        pointers, state.allSignals, state.allSignals.signals[rank], static_cast<__nv_bfloat16 *>(data),
        rank, packed, false);
    if (cudaGetLastError() != cudaSuccess) {
        Q4CudaSetThreadError();
        return false;
    }
    return true;
}

bool Q4CudaCustomAllReduceWithSpin(void *data, void *dest, int count,
                                      int dataType, int deviceId, int hostSpinMicroseconds) {
    return RunCustomArCandidate(data, dest, count, dataType, deviceId, true, 0,
                                hostSpinMicroseconds);
}

bool Q4CudaCustomAllReduceRows(void *data, void *dest, int count,
                                    int rowElements, int dataType, int deviceId) {
    if (count <= 0 || rowElements <= 0 || count % rowElements) return false;
    const size_t typeBytes = CustomArTypeBytes(dataType);
    const size_t bytes = (size_t)count * typeBytes;
    if (bytes <= CustomArMaxBytes())
        return RunCustomArCandidate(data, dest, count, dataType, deviceId, true, rowElements);
    const size_t rowBytes = (size_t)rowElements * typeBytes;
    if (!typeBytes || rowBytes > CustomArMaxBytes() || rowBytes % 16) return false;
    const int chunkElements = (CustomArMaxBytes() / rowBytes) * rowElements;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, rowBytes, dataType, deviceId, true, rank)) return false;
    const bool eligible = data && dest &&
        (((uintptr_t)data | (uintptr_t)dest) & 15u) == 0;
    auto at = [typeBytes](void *pointer, int offset) -> void * {
        return pointer ? (uint8_t *)pointer + (size_t)offset * typeBytes : nullptr;
    };
    // Register every chunk before launching any of them. A cold Graph tuple or
    // one misaligned rank must reject the whole operation without modifying an
    // in-place input that the caller may subsequently reduce through fallback.
    std::vector<CustomArPointers> pointers;
    for (int offset = 0; offset < count;) {
        const int size = std::min(chunkElements, count - offset);
        CustomArPointers registered{};
        if (!FindOrRegisterCustomArPointers(state, rank, at(data, offset), size,
                                            dataType, eligible, registered)) return false;
        pointers.push_back(registered);
        offset += size;
    }
    size_t chunk = 0;
    for (int offset = 0; offset < count;) {
        const int size = std::min(chunkElements, count - offset);
        if (!LaunchRegisteredCustomAr(state, pointers[chunk++], at(data, offset),
                at(dest, offset), size, dataType, deviceId, rank, rowElements)) {
            // A CUDA launch error is not a recoverable eligibility miss: earlier
            // chunks may already have written their reductions back in place.
            throw std::runtime_error("chunked custom all-reduce launch failed");
        }
        offset += size;
    }
    return true;
}

static bool ReduceExpertRows(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId, bool norm, void *residual, const float *weight, void *normed, float eps,
        const Q4Mxfp8Activation &next, void *feature, int featureStride) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr int threads = 256;
    if (rows <= 0 || hidden <= 0 || hidden % 8 || topk <= 0 || topk > 16 ||
        (int64_t)rows * hidden > 8 * threads * kCustomArMaxBlocks) return false;
    const int packets = rows * hidden / 8, blocks = norm ? rows : (packets + threads - 1) / threads;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, size_t(hidden) * 2, q4core::BFLOAT16, deviceId, true, rank)) return false;
    CustomArPointers peers{};
    const size_t outputBytes = size_t(packets) * sizeof(CustomArNormPacketType);
    const size_t partialBytes = outputBytes * topk, idBytes = size_t(rows) * topk * sizeof(*ids);
    const bool normEligible = !norm || (hidden == 4096 && topk == 8 && state.devices.size() == 8 &&
        residual && weight && normed && std::isfinite(eps) && eps > 0 &&
        ((uintptr_t(residual) | uintptr_t(normed)) & 15) == 0 &&
        CustomArBuffersDisjoint(output, outputBytes, residual, outputBytes) &&
        CustomArBuffersDisjoint(output, outputBytes, normed, outputBytes) &&
        CustomArBuffersDisjoint(residual, outputBytes, normed, outputBytes) &&
        CustomArBuffersDisjoint(partials, partialBytes, residual, outputBytes) &&
        CustomArBuffersDisjoint(partials, partialBytes, normed, outputBytes));
    const bool eligible = normEligible && partials && ids && output &&
        ((uintptr_t(partials) | uintptr_t(output)) & 15) == 0 && uintptr_t(ids) % alignof(int32_t) == 0 &&
        CustomArBuffersDisjoint(partials, partialBytes, output, outputBytes) &&
        CustomArBuffersDisjoint(partials, partialBytes, ids, idBytes) &&
        CustomArBuffersDisjoint(output, outputBytes, ids, idBytes);
    if (!FindOrRegisterCustomArPointers(state, rank, partials, rows * hidden, q4core::BFLOAT16,
                                        eligible, peers)) return false;
    auto launch = [&](auto ranks) {
        CustomArExpertRowsKernel<decltype(ranks)::value><<<blocks, threads, 0, cudaStreamPerThread>>>(
            peers, state.allSignals, state.allSignals.signals[rank],
            static_cast<CustomArNormPacketType *>(partials), ids,
            static_cast<CustomArNormBF16 *>(output), rank, packets, hidden / 8, topk);
    };
    if (state.expertRowsPush && hidden == 4096 && rows <= 8 && topk == 8) {
        const bool early = q4core::cuda_pdl::Prepare(q4core::cuda_pdl::Producer::VerifyExperts);
        auto kernel = early ? CustomArExpertRowsPeerPush<true> : CustomArExpertRowsPeerPush<false>;
        kernel<<<rows, 512, 0, cudaStreamPerThread>>>(state.expertBoxes, state.allSignals,
            static_cast<CustomArNormPacketType *>(partials), ids, static_cast<CustomArNormBF16 *>(output),
            rank, static_cast<CustomArNormBF16 *>(residual), weight, static_cast<CustomArNormBF16 *>(normed),
            eps, next, static_cast<CustomArNormBF16 *>(feature), featureStride);
        if (!norm || next.values) q4core::cuda_pdl::Mark(q4core::cuda_pdl::Producer::VerifyExpertReduce);
    } else if (norm) {
        CustomArExpertRowsKernel<8, true><<<blocks, threads, 0, cudaStreamPerThread>>>(
            peers, state.allSignals, state.allSignals.signals[rank], static_cast<CustomArNormPacketType *>(partials),
            ids, static_cast<CustomArNormBF16 *>(output), rank, packets, hidden / 8, topk,
            static_cast<CustomArNormBF16 *>(residual), weight, static_cast<CustomArNormBF16 *>(normed), eps, next,
            static_cast<CustomArNormBF16 *>(feature), featureStride);
    } else switch (state.devices.size()) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    // The caller checks the launch error before consuming output. A single rank cannot retry a collective.
    if (cudaPeekAtLastError() != cudaSuccess) Q4CudaSetThreadError();
    return true;
#else
    return false;
#endif
}

bool Q4CudaCustomAllReduceExpertRows(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId) {
    return ReduceExpertRows(partials, ids, output, rows, hidden, topk, deviceId, false, nullptr, nullptr, nullptr, 0, {}, nullptr, 0);
}
bool Q4CudaCustomAllReduceExpertRowsNorm(void *partials, const int32_t *ids, void *output,
        int rows, int hidden, int topk, int deviceId, void *residual, const float *weight, void *normed, float eps,
        const Q4Mxfp8Activation &next, void *feature, int featureStride) {
    return ReduceExpertRows(partials, ids, output, rows, hidden, topk, deviceId, true, residual, weight, normed, eps, next, feature, featureStride);
}

bool Q4CudaCustomAllGatherRows(void *data, int count, int rowElements,
                                   int dataType, int deviceId) {
    if (count <= 0 || rowElements <= 0 || count % rowElements) return false;
    const size_t typeBytes = CustomArTypeBytes(dataType);
    const size_t bytes = (size_t)count * typeBytes;
    const size_t policyBytes = (size_t)rowElements * typeBytes;
    if (!typeBytes || bytes > CustomArMaxBytes() || policyBytes % 16) return false;
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    if (!lease.Acquire(state, policyBytes, dataType, deviceId, true, rank)) return false;
    const int ranks = (int)state.devices.size();
    if (bytes % (ranks * 16)) return false;
    CustomArPointers rankData{};
    if (!FindOrRegisterCustomArPointers(state, rank, data, count, dataType,
            data && ((uintptr_t)data & 15u) == 0, rankData)) return false;
    const int part = bytes / (ranks * 16);
    const int blocks = std::max(1, std::min(kCustomArMaxBlocks,
        (part + kCustomArThreads - 1) / kCustomArThreads));
    if (state.sm120EightRanks && count / rowElements == 64 && dataType == q4core::FLOAT32 &&
        part >= kCustomArThreads) {
        Q4CustomAllGatherInplaceKernel<8, false, true><<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(
            rankData, state.allSignals, state.allSignals.signals[rank], static_cast<uint4 *>(data), rank, part);
        return cudaGetLastError() == cudaSuccess;
    }
#define CUSTOM_AG_RANK_CASE(RANKS)                                           \
    case RANKS:                                                             \
        if (RANKS > 2 && part <= kCustomArThreads / 2)                       \
            Q4CustomAllGatherInplaceKernel<RANKS, true>                  \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(       \
                    rankData, state.allSignals, state.allSignals.signals[rank], \
                    reinterpret_cast<uint4 *>(data), rank, part);            \
        else                                                                 \
            Q4CustomAllGatherInplaceKernel<RANKS, false>                 \
                <<<blocks, kCustomArThreads, 0, cudaStreamPerThread>>>(       \
                    rankData, state.allSignals, state.allSignals.signals[rank], \
                    reinterpret_cast<uint4 *>(data), rank, part);            \
        break
    switch (ranks) {
        CUSTOM_AG_RANK_CASE(2);
        CUSTOM_AG_RANK_CASE(4);
        CUSTOM_AG_RANK_CASE(6);
        CUSTOM_AG_RANK_CASE(8);
        default: return false;
    }
#undef CUSTOM_AG_RANK_CASE
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        Q4CudaSetThreadError();
        std::fprintf(stderr, "[fastq4] custom all-gather launch failed on GPU %d: %s.\n",
                     deviceId, cudaGetErrorString(status));
        return false;
    }
    return true;
}

bool Q4CudaCustomAllReducePairAdd(void *first, void *second, void *dest,
                                      int count, int dataType, int deviceId) {
    return RunCustomArPairAddCandidate(first, second, dest, count, dataType,
                                       deviceId, true);
}

bool Q4CudaCustomAllReduceAdd(void *data, void *dest, int count,
                                   int dataType, int deviceId) {
    return RunCustomArAddCandidate(data, dest, count, dataType, deviceId,
                                   true);
}

bool Q4CudaCustomScalarMaxUint64(void *value, int deviceId) {
    CustomArState &state = GetCustomArState();
    CustomArCallLease lease;
    int rank = -1;
    // Reuse the small-message P2P eligibility; the integer kernel uses exactly
    // the same system-scope barriers as the calibrated float path.
    if (!lease.Acquire(state, sizeof(unsigned long long), q4core::FLOAT32,
                       deviceId, true, rank)) return false;
    CustomArPointers pointers{};
    // A distinct rendezvous tag prevents pairing a mismatched SUM/MAX round.
    constexpr int scalarMaxRegistration = -2;
    const bool eligible = value && (((uintptr_t)value & 7u) == 0);
    if (!FindOrRegisterCustomArPointers(state, rank, value, 1,
            scalarMaxRegistration, eligible, pointers)) return false;
#define CUSTOM_MAX_CASE(N) case N: Q4CustomScalarMaxUint64Kernel<N> \
        <<<1, 32, 0, cudaStreamPerThread>>>(pointers, state.allSignals, \
            state.allSignals.signals[rank], (unsigned long long*)value, rank); break
    switch (state.devices.size()) {
        CUSTOM_MAX_CASE(2);
        CUSTOM_MAX_CASE(4);
        CUSTOM_MAX_CASE(6);
        CUSTOM_MAX_CASE(8);
        default: return false;
    }
#undef CUSTOM_MAX_CASE
    if (cudaGetLastError() != cudaSuccess) { Q4CudaSetThreadError(); return false; }
    return true;
}

bool Q4GetVoltaTaggedPeerTransport(int deviceId, Q4VoltaTaggedPeerTransport &out) {
    CustomArState &state = GetCustomArState();
    std::lock_guard<std::mutex> lock(state.mutex);
    const int world = static_cast<int>(state.devices.size());
    if (!state.initialized || !state.taggedPeer || !state.taggedPeer->IsVoltaReady() ||
        (world != 2 && world != 4)) {
        return false;
    }
    auto it = state.rankByDevice.find(deviceId);
    if (it == state.rankByDevice.end() || it->second < 0 || it->second >= world) {
        return false;
    }
    const int rank = it->second;
    const TaggedPeerView view = state.taggedPeer->View(rank);
    for (int p = 0; p < 4; ++p) {
        out.peerData[p] = (p < world) ? view.peers.data[p] : nullptr;
        out.devices[p] = (p < world) ? state.devices[p] : -1;
    }
    out.epochs = view.epochs;
    out.slotBytes = view.slotBytes;
    out.frameBytes = view.frameBytes;
    out.rank = rank;
    out.worldSize = world;
    return true;
}
