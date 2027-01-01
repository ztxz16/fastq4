#include <fastllm_runtime/paths.h>
// Ordinary GGUF expert records: decode in registers, keeping cache entries packed.
#include "devices/cuda/linear_policy.cuh"
#include "json11.hpp"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "gguf.h"
#include "../gguf-gemv.cuh"
#include "../gguf-k-r4.cuh"
#include "cuda_common.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/prefill-workspace.h"
#include "devices/cuda/cuda-graph-workspace.h"
#include "moe-stages.cuh"
#include "moe-gguf-common.cuh"
#include "moe-q8-vector.h"
#include "moe-gguf-resident.h"
#include "../linear/qwen4-shared-down.cuh"
#include "../models/qwen4-kernel-image.cuh"
#include "../gguf_mmq/gguf-moe-glm5.h"
#include "moe-gguf-q8.cuh"
#include "moe-route-groups.cuh"
#include "devices/cuda/kernel-benchmark.cuh"
namespace iq2_decode {
using gguf_cache_q8::get_int_b2;
using gguf_cache_q8::get_int_b4;
using gguf_cache_q8::ggml_cuda_dp4a;
}
#include "../gguf-iq2-dot.cuh"
#include "moe-deepseekv41-cache.cuh"
#include "moe-v41-q8.cuh"
#include "cuda-v41-gguf.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "moe-gguf-soa-sm75.cuh"
#include "devices/cuda/cuda-graph-api.cuh"
#include "../sm75-weight-layout.cuh"
#include "../linear/packed-half-weights.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
// Only replace a terminal reduction immediately preceding its consumer on
// this stream. A join, another user or a different output keeps both nodes.
bool q4_moe_soa_sm75::CapturedReduction::match(const void *block, int rows) {
    if (rows < 1 || rows > 8 || !Q4CudaGraphIsCapturingFast() ||
        cudaPeekAtLastError() != cudaSuccess) return false;
    cudaStreamCaptureStatus status{};
    const cudaGraphNode_t *deps = nullptr;
    size_t count = 0;
    if (Q4CudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, nullptr, &deps, &count)
            != cudaSuccess || status != cudaStreamCaptureStatusActive || count != 1) return false;
    node = deps[0];
    return Q4CudaGraphNodeGetDependentNodes(node, nullptr, &count) == cudaSuccess && !count &&
           read(node, block, rows);
}

bool q4_moe_soa_sm75::CapturedReduction::read(cudaGraphNode_t candidate, const void *block, int rows) {
    cudaGraphNodeType type;
    cudaKernelNodeParams p{};
    if (cudaGraphNodeGetType(candidate, &type) != cudaSuccess || type != cudaGraphNodeTypeKernel ||
        !Q4CudaGraphInspectKernel(candidate, p) || p.func != reinterpret_cast<void *>(ReduceMoeSlices) ||
        p.gridDim.x != kDModel / 32 || p.gridDim.y != rows || !p.kernelParams ||
        *static_cast<float **>(p.kernelParams[3]) != block) return false;
    input = {*static_cast<const uint8_t *const **>(p.kernelParams[0]),
             *static_cast<const int32_t **>(p.kernelParams[1]),
             *static_cast<const float **>(p.kernelParams[2]),
             *static_cast<float **>(p.kernelParams[3])};
    return true;
}
#endif

namespace {
// One CTA quantizes a 256-element activation block, using the positive FP32
// scale and round-to-nearest-even of the NUMA expert backend.
__device__ __forceinline__ int QuantizeSymmetricK(float x, float &scale) {
    __shared__ float maxima[8];
    float amax = fabsf(x);
    for (int mask = 16; mask; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
    if (threadIdx.x % 32 == 0) maxima[threadIdx.x / 32] = amax;
    __syncthreads();
    amax = 0;
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, maxima[i]);
    const float inverse = amax == 0 ? 0 : __fdiv_rn(127.f, amax);
    scale = __fdiv_rn(amax, 127.f);
    return __float2int_rn(__fmul_rn(x, inverse));
}

struct Q8Activation {
    float scale;
    int8_t values[QK_K];
};
__global__ void PackQ8Activation(const float *input, Q8Activation *output) {
    const int lane = threadIdx.x;
    float scale;
    const int q = QuantizeSymmetricK(input[blockIdx.x * QK_K + lane], scale);
    output[blockIdx.x].values[lane] = int8_t(q);
    if (lane == 0) output[blockIdx.x].scale = scale;
}
} // namespace

namespace glm5_gguf_cache {
template<bool Packed = false, typename T>
__global__ void Quantize(const T *input, float *output, int columns, float *packed = nullptr, const int32_t *slots = nullptr);
}

namespace {
// Keep dispatch and admission on the same list. Cache slots hold ordinary GGUF
// blocks, either restored from NUMA shards or copied from a canonical snapshot.
#define GGUF_CACHE_TYPES(M) \
    M(Q2_0) M(Q4_0) M(Q4_1) M(Q5_0) M(Q5_1) M(Q8_0) M(Q8_1) \
    M(Q2_K) M(Q3_K) M(Q4_K) M(Q5_K) M(Q6_K) \
    M(IQ1_S) M(IQ1_M) M(IQ2_XXS) M(IQ2_XS) M(IQ2_S) \
    M(IQ3_XXS) M(IQ3_S) M(IQ4_NL) M(IQ4_XS) M(F32) M(F16) M(BF16)

#define GGUF_CACHE_Q8_LEGACY_TYPES(M) M(Q2_0) M(IQ1_M) M(IQ2_XXS) M(IQ2_XS) M(IQ2_S)
#define GGUF_CACHE_Q8_DECODE_TYPES(M) M(IQ3_XXS) M(IQ3_S) M(IQ4_NL) M(IQ4_XS)
#define GGUF_CACHE_Q8_TYPES(M) GGUF_CACHE_Q8_LEGACY_TYPES(M) GGUF_CACHE_Q8_DECODE_TYPES(M)

bool Q8TypeSupported(int type) {
    switch (static_cast<ggml_type>(type)) {
#define Q8_SUPPORTED(name) case GGML_TYPE_##name:
        GGUF_CACHE_Q8_TYPES(Q8_SUPPORTED)
            return true;
#undef Q8_SUPPORTED
        default: return false;
    }
}

// Bits 0/1 select Q8 gate/up and down independently for decode/verifier rows.
// Keep verifier arithmetic independent of row count; resident prefill uses grouped MMQ.
// A verifier row must use the same arithmetic as single-token decode.
int Q8Stages(int gateType, int downType, int hidden, int inter, int rows) {
    if (rows <= 0 || !Q4CudaMoeGGUFCacheWorkspaceBytes(hidden, inter) ||
        !Q4CudaMoeGGUFCacheSupported(gateType, hidden) ||
        !Q4CudaMoeGGUFCacheSupported(downType, inter)) return 0;
    const bool gate = Q8TypeSupported(gateType);
    const bool down = Q8TypeSupported(downType);
    return int(gate) | (int(down) << 1);
}

int NumaOrdinary(int type) {
    switch (type) {
        case GGML_TYPE_Q2_K_R4: return GGML_TYPE_Q2_K;
        case GGML_TYPE_Q3_K_R4: return GGML_TYPE_Q3_K;
        case GGML_TYPE_Q4_K_R4: return GGML_TYPE_Q4_K;
        case GGML_TYPE_IQ2_XXS_R4: return GGML_TYPE_IQ2_XXS;
        case GGML_TYPE_IQ2_XS_R4: return GGML_TYPE_IQ2_XS;
        case GGML_TYPE_IQ2_S_R4: return GGML_TYPE_IQ2_S;
        case GGML_TYPE_IQ3_XXS_R4: return GGML_TYPE_IQ3_XXS;
        default: return type;
    }
}

template<class View> bool NumaStagesSupported(const View &, int) { return true; }
bool NumaStagesSupported(const Q4CudaMoeGGUFCacheView &view, int stages) {
    return (view.numaGateType < 0 || view.numaGateType == view.gateType || (stages & 1)) &&
           (view.numaDownType < 0 || view.numaDownType == view.downType || (stages & 2));
}

size_t Align16(size_t bytes) { return (bytes + 15) & ~size_t(15); }
size_t Q8Bytes(int rows, int columns) {
    return Align16(size_t(rows) * (columns / 32) * sizeof(block_q8_1));
}

size_t Q8WorkspaceBytes(int rows, int hidden, int inter, int topk) {
    const int routes = rows * topk;
    return Q8Bytes(rows, hidden) + Q8Bytes(routes, inter) +
        size_t(routes) * hidden * sizeof(float);
}

// The weight accessor is the only difference between cached records and
// resident tensors. Both views use identical projection and reduction kernels.
struct ResidentView {
    const uint8_t *const *weights;
    const int32_t *indices;
    int experts, gateType, downType, hidden, inter;
    void *workspace;
    size_t workspaceBytes;
    float swigluLimit = 0.f;
};

template<class View>
__device__ __forceinline__ float ExpertSwiglu(float gate, float up, const View &view) {
    if (view.swigluLimit > 0.f) {
        gate = fminf(gate, view.swigluLimit);
        up = fminf(fmaxf(up, -view.swigluLimit), view.swigluLimit);
    }
    return gate / (1.f + expf(-gate)) * up;
}

template<class View> const void *PreparedQ8Input(const View &) { return nullptr; }
const void *PreparedQ8Input(const Q4CudaMoeGGUFCacheView &view) { return view.preparedQ8Input; }

template<class View>
__device__ __forceinline__ int OriginalRoute(const View &, int route) { return route; }
__device__ __forceinline__ int OriginalRoute(const Q4CudaMoeGGUFCacheView &view, int route) {
    return view.routeMap ? view.routeMap[route] : route;
}
template<class View>
int ActiveRoutes(const View &, int routes) { return routes; }
int ActiveRoutes(const Q4CudaMoeGGUFCacheView &view, int routes) {
    return view.routeMap ? view.routeCount : routes;
}
template<class View>
__host__ __device__ const int32_t *DeviceRouteCount(const View &) { return nullptr; }
__host__ __device__ const int32_t *DeviceRouteCount(const Q4CudaMoeGGUFCacheView &view) {
    return view.activeRouteCount;
}
template<class View>
__device__ __forceinline__ bool ActiveRoute(const View &view, int route) {
    const auto *count = DeviceRouteCount(view);
    return !count || route < *count;
}

template<bool IsGate, class View>
__host__ __device__ __forceinline__ int NumaType(const View &) { return -1; }
template<bool IsGate>
__host__ __device__ __forceinline__ int NumaType(const Q4CudaMoeGGUFCacheView &view) {
    return IsGate ? view.numaGateType : view.numaDownType;
}

template<ggml_type Type, int ThreadsPerRow, bool ExactWarp = false>
__device__ __forceinline__ float ProjectionDot(const uint8_t *record,
        int row, size_t rowBytes, int storageType, const block_q8_1 *x,
        int columns, const uint64_t *grid) {
    if constexpr (Type == GGML_TYPE_IQ2_XXS || Type == GGML_TYPE_IQ2_XS ||
                  Type == GGML_TYPE_IQ2_S || Type == GGML_TYPE_IQ3_XXS) {
        if (storageType >= 0 && storageType != Type)
            return gguf_cache_q8::RowDot<Type, ThreadsPerRow, true, ExactWarp>(
                record + size_t(row/4)*4*rowBytes, x, columns, grid, row%4);
    }
    return gguf_cache_q8::RowDot<Type, ThreadsPerRow, false, ExactWarp>(
        record + size_t(row)*rowBytes, x, columns, grid);
}

template<ggml_type Type, int ThreadsPerRow = 32>
__device__ __forceinline__ float2 ProjectionDotPair(const uint8_t *record,
        int gateRow, int upRow, size_t rowBytes, int storageType,
        const block_q8_1 *x, int columns, const uint64_t *grid) {
    // Keep the packing branch outside the accumulation loop, as in RowDot.
    if constexpr (ThreadsPerRow == 16) {
        if (storageType >= 0 && storageType != Type)
            return gguf_cache_q8::RowDotPairExactWarp16<Type, true>(
                record + size_t(gateRow/4)*4*rowBytes, record + size_t(upRow/4)*4*rowBytes,
                x, columns, grid, gateRow%4, upRow%4);
        return gguf_cache_q8::RowDotPairExactWarp16<Type>(record + size_t(gateRow)*rowBytes,
            record + size_t(upRow)*rowBytes, x, columns, grid, 0, 0);
    }
    if (storageType >= 0 && storageType != Type)
        return gguf_cache_q8::RowDotPair<Type, true>(
            record + size_t(gateRow/4)*4*rowBytes, record + size_t(upRow/4)*4*rowBytes,
            x, columns, grid, gateRow%4, upRow%4);
    return gguf_cache_q8::RowDotPair<Type>(record + size_t(gateRow)*rowBytes,
        record + size_t(upRow)*rowBytes, x, columns, grid, 0, 0);
}

template<bool IsGate>
__device__ __forceinline__ const uint8_t *ExpertWeight(
        const Q4CudaMoeGGUFCacheView &view, int route) {
    const int slot = view.routeSlots[route];
    if (slot < 0) return nullptr;
    if (view.recordPointers) return view.recordPointers[slot] + (IsGate ? 0 : view.downOffset);
    return view.records +
        (view.slotOffsets ? view.slotOffsets[slot] : size_t(slot)*view.recordStride) +
        (IsGate ? 0 : view.downOffset);
}
template<bool IsGate>
__device__ __forceinline__ const uint8_t *ExpertWeight(
        const ResidentView &view, int route) {
    const int expert = view.indices[route];
    return expert < 0 || expert >= view.experts ? nullptr :
        view.weights[2*expert + (IsGate ? 0 : 1)];
}

template<typename T>
__device__ __forceinline__ void QuantizeQ8Tile(const T *input, block_q8_1 *output, int columns,
                                               int row, int c) {
    // A complete warp owns a Q8_1 block. columns is divisible by 32.
    if (c >= columns) return;
    const float x = float(input[size_t(row)*columns + c]);
    float maximum = fabsf(x), sum = x;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, mask));
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
    }
    const float scale = maximum / 127.0f;
    auto &q = output[size_t(row)*(columns/32) + c/32];
    q.qs[c%32] = maximum == 0 ? 0 : int8_t(roundf(x / scale));
    if (c%32 == 0) q.ds = __floats2half2_rn(scale, sum);
}

template<typename T>
__global__ void QuantizeQ8(const T *input, block_q8_1 *output, int columns,
                          const int32_t *activeRoutes = nullptr) {
    if (activeRoutes && blockIdx.y >= *activeRoutes) return;
    QuantizeQ8Tile(input, output, columns, blockIdx.y, blockIdx.x * blockDim.x + threadIdx.x);
}

template<ggml_type Type, typename T, bool IsGate, typename View, int ThreadsPerRow = 32, bool ExactWarp = false>
__global__ void Q8Projection(const block_q8_1 *input, T *gate, float *partial,
                            View view, int topk, size_t rowBytes, int firstRoute = 0) {
    using F = gguf_cache_q8::Format<Type>;
    __shared__ uint64_t grid[F::gridSize ? F::gridSize : 1];
    extern __shared__ uint32_t activation[];
    const int route = firstRoute + blockIdx.y;
    if (!ActiveRoute(view, route)) return;
    const int columns = IsGate ? view.hidden : view.inter;
    const auto *x = input + size_t(IsGate ? OriginalRoute(view, route)/topk : route)*(columns/32);
    gguf_cache_q8::StageGrid<Type>(grid);
    for (int i = threadIdx.x; i < columns/32*int(sizeof(block_q8_1))/4; i += blockDim.x)
        activation[i] = reinterpret_cast<const uint32_t *>(x)[i];
    __syncthreads();
    const int row = blockIdx.x*(256/ThreadsPerRow) + threadIdx.x/ThreadsPerRow;
    if (row >= (IsGate ? view.inter : view.hidden)) return;
    const uint8_t *record = ExpertWeight<IsGate>(view, route);
    float value = 0;
    if (record != nullptr) {
        const auto *sharedX = reinterpret_cast<const block_q8_1 *>(activation);
        const int storageType = NumaType<IsGate>(view);
        const int physicalRow = IsGate && storageType >= 0 ? 2*row : row;
        float up = 0;
        const int upRow = storageType >= 0 ? 2*row+1 : row+view.inter;
        if constexpr (IsGate && Type == GGML_TYPE_IQ3_S && ThreadsPerRow == 32) {
            const float2 values = gguf_cache_q8::RowDotPair<Type>(record + size_t(physicalRow)*rowBytes,
                record + size_t(upRow)*rowBytes, sharedX, columns, grid, 0, 0);
            value = values.x;
            up = values.y;
        } else if constexpr (IsGate && (Type == GGML_TYPE_IQ2_S || Type == GGML_TYPE_IQ3_XXS)) {
            const float2 values = ProjectionDotPair<Type, ThreadsPerRow>(record, physicalRow, upRow,
                rowBytes, storageType, sharedX, columns, grid);
            value = values.x;
            up = values.y;
        } else {
            value = ProjectionDot<Type, ThreadsPerRow, ExactWarp>(record, physicalRow, rowBytes,
                storageType, sharedX, columns, grid);
            if constexpr (IsGate)
                up = ProjectionDot<Type, ThreadsPerRow, ExactWarp>(record, upRow, rowBytes,
                    storageType, sharedX, columns, grid);
        }
        if constexpr (IsGate) {
            up = float(DequantizeCast<T>::cast(up));
            value = float(DequantizeCast<T>::cast(value));
            value = ExpertSwiglu(value, up, view);
        }
    }
    if (threadIdx.x%ThreadsPerRow == 0) {
        if constexpr (IsGate) gate[size_t(route)*view.inter + row] = DequantizeCast<T>::cast(value);
        else partial[size_t(OriginalRoute(view, route))*view.hidden + row] = float(DequantizeCast<T>::cast(value));
    }
}

// Split physical grid.y only; the logical route batch has no tuning cutoff.
template<ggml_type Type, typename T, bool IsGate, typename View,
         int ThreadsPerRow = 32, bool ExactWarp = false>
void LaunchQ8Projection(const block_q8_1 *input, T *gate, float *partial,
        const View &view, int topk, int routes, size_t rowBytes) {
    constexpr int outputRows = 256 / ThreadsPerRow;
    const int outputs = IsGate ? view.inter : view.hidden;
    const int columns = IsGate ? view.hidden : view.inter;
    for (int first = 0; first < routes;) {
        const int count = std::min(65535, routes - first);
        Q8Projection<Type, T, IsGate, View, ThreadsPerRow, ExactWarp>
            <<<dim3((outputs + outputRows - 1) / outputRows, count), 256,
               columns / 32 * sizeof(block_q8_1), cudaStreamPerThread>>>(
                input, gate, partial, view, topk, rowBytes, first);
        first += count;
    }
}

template<class View> bool ExactSubwarpEnabled(const View &) { return false; }
bool ExactSubwarpEnabled(const Q4CudaMoeGGUFCacheView &view) { return view.exactSubwarp; }

// Tuned for the SM75 subwarp tile. Other widths retain the generic Q8 path.
bool UseIQ4Subwarp(const Q4CudaMoeGGUFCacheView &view) {
    return view.hidden == q4_moe_soa_sm75::kDModel && view.inter == q4_moe_soa_sm75::kDFf &&
           Q4CudaRuntimeArch() == 75;
}

template<ggml_type Type, typename T, typename View>
void LaunchQ8Gate(const block_q8_1 *input, T *gate, float *partial,
                  const View &view, int topk, int routes, size_t rowBytes) {
    if constexpr (Type == GGML_TYPE_IQ4_XS && std::is_same_v<View, Q4CudaMoeGGUFCacheView> && std::is_same_v<T, float>) {
        if (UseIQ4Subwarp(view)) {
            LaunchQ8Projection<Type, T, true, View, 16, true>(input, gate, partial, view, topk, routes, rowBytes);
            return;
        }
    }
    if (view.hidden == 2560 && view.inter == 640 && ExactSubwarpEnabled(view)) {
        LaunchQ8Projection<Type, T, true, View, 16, true>(input, gate, partial, view, topk, routes, rowBytes);
        return;
    }
    LaunchQ8Projection<Type, T, true, View>(input, gate, partial, view, topk, routes, rowBytes);
}

template<ggml_type Type, typename T, typename View>
void LaunchQ8Down(const block_q8_1 *input, T *gate, float *partial,
                  const View &view, int topk, int routes, size_t rowBytes) {
    // Only 16 Q8 blocks for a 512-column down projection. Share each
    // codebook across four rows per warp, retaining the 32-lane sum tree.
    if constexpr (std::is_same_v<View, Q4CudaMoeGGUFCacheView> &&
                  (gguf_cache_q8::IsIQ2(Type) || Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ3_XXS)) {
        if (view.inter <= 512 && Q4CudaRuntimeArch() == 75) {
            LaunchQ8Projection<Type, T, false, View, 8, true>(input, gate, partial, view, topk, routes, rowBytes);
            return;
        }
    }
    if constexpr (Type == GGML_TYPE_IQ4_NL || Type == GGML_TYPE_IQ4_XS) {
        if constexpr (Type == GGML_TYPE_IQ4_NL) {
            if (view.hidden == 2560 && view.inter == 640 && ExactSubwarpEnabled(view)) {
                LaunchQ8Projection<Type, T, false, View, 8, true>(input, gate, partial, view, topk, routes, rowBytes);
                return;
            }
        }
        if (view.inter <= 1024) {
            LaunchQ8Projection<Type, T, false, View, 16>(input, gate, partial, view, topk, routes, rowBytes);
            return;
        }
    }
    if constexpr (Type == GGML_TYPE_Q2_0) {
        if (view.hidden == 2560 && view.inter == 640 && ExactSubwarpEnabled(view)) {
            LaunchQ8Projection<Type, T, false, View, 8, true>(input, gate, partial, view, topk, routes, rowBytes);
            return;
        }

    }
    LaunchQ8Projection<Type, T, false, View>(input, gate, partial, view, topk, routes, rowBytes);
}

template<typename T>
__global__ void Q8Reduce(const float *partial, T *output, const float *scores,
                         int hidden, int topk, const float *shared = nullptr) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= hidden) return;
    float sum = 0;
    // Keep the same expert order and activation/output rounding as fallback.
    const int firstRoute = blockIdx.y * topk;
    for (int route = firstRoute; route < firstRoute + topk; ++route)
        sum += partial[size_t(route)*hidden + row]*scores[route];
    const size_t dst = size_t(blockIdx.y) * hidden + row;
    if (shared) sum += shared[dst];
    output[dst] = DequantizeCast<T>::cast(sum);
}

template<ggml_type type>
__device__ __forceinline__ void LoadSmallK(const float *base, int lane, float *x) {
    if constexpr (type == GGML_TYPE_Q3_K) {
        const float4 *a = reinterpret_cast<const float4 *>(base) + lane;
        const float4 lo = a[0], hi = a[32];
        x[0] = lo.x; x[1] = lo.y; x[2] = lo.z; x[3] = lo.w;
        x[4] = hi.x; x[5] = hi.y; x[6] = hi.z; x[7] = hi.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = base[lane + 32 * i];
    }
}

// Unpack two 128-column halves together. Each lane still accumulates exactly
// the same eight elements in the same order as Q4GgufGemvBlock.
template<ggml_type Type, class Block>
__device__ __forceinline__ float SmallKDotBlock(const Block &b, int lane, const float *x, float sum) {
    if constexpr (Type == GGML_TYPE_Q3_K) {
        const int group = lane >> 2, j = group >> 1, off = (lane & 7) * 4;
        const int low = b.scales[group], high = b.scales[8 + (group & 3)] >> (group & 4 ? 2 : 0);
        const float d = __half2float(b.d);
        const uint32_t mask = gguf_cache_q8::get_int_b2(b.hmask, off / 4) >> j;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float scale = d * (((low >> (4 * n)) & 15) + ((high >> (4 * n)) & 3) * 16 - 32);
            const uint32_t q = gguf_cache_q8::get_int_b2(b.qs + n * 32, off / 4) >> (2 * j);
            const uint32_t v = (q & 0x03030303u) | (((mask >> (4 * n)) & 0x01010101u) << 2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int code = int((v >> (i * 8)) & 7) - 4;
                sum = fmaf(scale * code, x[n * 4+i], sum);
            }
        }
    } else {
        const float d = __low2float(b.dm), m = __high2float(b.dm);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int q = b.qs[n * 32 + lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int sc = b.scales[n * 8 + 2 * j + lane / 16];
                sum = fmaf((d * (sc & 15)) * ((q >> (2 * j)) & 3) - m * (sc >> 4), x[4 * n + j], sum);
            }
        }
    }
    return sum;
}

// Q4_K and Q5_K share the same 16-byte header. Pairs 2 and 3 borrow
// the top two bits of the scale and minimum bytes of pairs 0 and 1.
struct KPairScales { float dLo, dHi, mLo, mHi; };

__device__ __forceinline__ KPairScales DecodeKPair(uint4 header, int pair) {
    const float d = __half2float(__ushort_as_half(header.x & 0xffff));
    const float dm = __half2float(__ushort_as_half(header.x >> 16));
    const int shift = (pair & 1) * 16;
    const unsigned sc = header.y >> shift, mn = header.z >> shift, hi4 = header.w >> shift;
    const unsigned scales = pair < 2 ? sc & 0x3f3f : (hi4 & 0x0f0f) | ((sc >> 2) & 0x3030);
    const unsigned mins = pair < 2 ? mn & 0x3f3f : ((hi4 >> 4) & 0x0f0f) | ((mn >> 2) & 0x3030);
    return {d * int(scales & 63), d * int(scales >> 8),
            dm * int(mins & 63), dm * int(mins >> 8)};
}

// Accumulate one 256-column Q4_K block. Load the low/high nibble pairs
// together but interleave the FMAs exactly as in dequantize_block_q4_K_impl.
__device__ __forceinline__ float Q4KDotBlock(const block_q4_K &b, int lane, const float *input, float sum = 0.f) {
    const int pair = lane / 8;
    static_assert(offsetof(block_q4_K, scales) == 4 && sizeof(block_q4_K) % 16 == 0);
    const auto scales = DecodeKPair(__ldg(reinterpret_cast<const uint4 *>(&b)), pair);
    const unsigned q = __ldg(reinterpret_cast<const unsigned *>(b.qs) + lane);
    const auto *a = reinterpret_cast<const float4 *>(input) + pair * 16 + lane % 8;
    const float4 lo = a[0], hi = a[8];
    const float x[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum = fmaf(scales.dLo * int((q >> (8*i)) & 15) - scales.mLo, x[i], sum);
        sum = fmaf(scales.dHi * int((q >> (8*i+4)) & 15) - scales.mHi, x[i+4], sum);
    }
    return sum;
}

template<ggml_type type, typename T>
__device__ __forceinline__ float Dot(const void *weight, const T *input,
                                      int columns, int warp, int warps) {
    const int lane = threadIdx.x % 32;
    float sum = 0;
    if constexpr (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        for (int c = warp * 32 + lane; c < columns; c += warps * 32) {
            float w;
            if constexpr (type == GGML_TYPE_F32) w = static_cast<const float *>(weight)[c];
            else if constexpr (type == GGML_TYPE_F16) w = __half2float(static_cast<const half *>(weight)[c]);
            else w = __bfloat162float(static_cast<const __nv_bfloat16 *>(weight)[c]);
            sum = fmaf(float(DequantizeCast<T>::cast(w)), float(input[c]), sum);
        }
    } else if constexpr (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_1) {
        for (int b = warp; b < columns / 32; b += warps) {
            float w;
            if constexpr (type == GGML_TYPE_Q8_1) {
                const auto &q = static_cast<const block_q8_1 *>(weight)[b];
                w = __low2float(q.ds) * q.qs[lane];
            } else {
                using Block = std::conditional_t<type == GGML_TYPE_Q5_0, block_q5_0, block_q5_1>;
                const auto &q = static_cast<const Block *>(weight)[b];
                const int low = (q.qs[lane % 16] >> (4 * (lane / 16))) & 15;
                const int high = (q.qh[lane / 8] >> (lane % 8)) & 1;
                if constexpr (type == GGML_TYPE_Q5_0) w = __half2float(q.d) * (low + 16 * high - 16);
                else w = __low2float(q.dm) * (low + 16 * high) + __high2float(q.dm);
            }
            sum = fmaf(float(DequantizeCast<T>::cast(w)), float(input[b * 32 + lane]), sum);
        }
    } else if (type == GGML_TYPE_Q4_K && std::is_same_v<T, float> &&
               (columns == warps * QK_K || columns == 2 * warps * QK_K) &&
               !((uintptr_t(weight) | uintptr_t(input)) & 15)) {
        // One or two complete blocks per warp for both gate/up and down.
        const auto *blocks = static_cast<const block_q4_K *>(weight);
        const auto *values = reinterpret_cast<const float *>(input);
        sum = Q4KDotBlock(blocks[warp], lane, values + warp * QK_K);
        if (columns == 2 * warps * QK_K)
            sum = Q4KDotBlock(blocks[warp + warps], lane, values + (warp + warps) * QK_K, sum);
    } else if (type == GGML_TYPE_Q8_0 && columns == warps * 512) {
        // Two full 256-column tiles per warp. Unroll both while keeping
        // the same lane assignment, weight rounding and FMA order as GEMV.
        const auto *blocks = static_cast<const block_q8_0 *>(weight);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int b = (warp + (j / 8) * warps) * 8 + j % 8;
            const float w = __half2float(blocks[b].d) * blocks[b].qs[lane];
            sum = fmaf(float(DequantizeCast<T>::cast(w)), float(input[b * 32 + lane]), sum);
        }
    } else if constexpr (std::is_same_v<T, float> && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K)) {
        if (columns % QK_K || reinterpret_cast<uintptr_t>(input) % alignof(float4)) {
            Q4GgufGemvDotOutput<T> dot{input, &sum, 0};
            for (int b = warp; b < (columns + 255) / 256; b += warps)
                Q4GgufGemvBlock<type>(weight, dot, b, lane, columns);
        } else {
            using Block = std::conditional_t<type == GGML_TYPE_Q3_K, block_q3_K, block_q2_K>;
#pragma unroll 2
            for (int k = warp; k < columns / QK_K; k += warps) {
                float x[8];
                LoadSmallK<type>(input + k * QK_K, lane, x);
                sum = SmallKDotBlock<type>(static_cast<const Block *>(weight)[k], lane, x, sum);
            }
        }
    } else {
        Q4GgufGemvDotOutput<T> dot{input, &sum, 0};
        for (int b = warp; b < (columns + 255) / 256; b += warps)
            Q4GgufGemvBlock<type>(weight, dot, b, lane, columns);
    }
    for (int mask = 16; mask; mask >>= 1) sum += __shfl_down_sync(0xffffffff, sum, mask);
    return sum;
}

template<ggml_type Type>
__global__ void SmallKDirect(const float *input, float *output, ResidentView view);

template<ggml_type type, typename T, typename View>
__global__ void Gate(const T *input, T *gateOutput, View view,
                     int topk, size_t rowBytes) {
    const int row = blockIdx.x, route = blockIdx.y;
    if (!ActiveRoute(view, route)) return;
    const uint8_t *record = ExpertWeight<true>(view, route);
    if (record == nullptr) {
        if (threadIdx.x == 0) gateOutput[route * view.inter + row] = DequantizeCast<T>::cast(0);
        return;
    }
    input += size_t(OriginalRoute(view, route)/topk)*view.hidden;
    const int warp = threadIdx.x / 32;
    const bool cross = NumaType<true>(view) >= 0;
    float gate = Dot<type>(record + size_t(cross ? 2*row : row) * rowBytes, input, view.hidden, warp, 4);
    float up = Dot<type>(record + size_t(cross ? 2*row+1 : row+view.inter) * rowBytes, input, view.hidden, warp, 4);
    __shared__ float gates[4], ups[4];
    if (threadIdx.x % 32 == 0) { gates[warp] = gate; ups[warp] = up; }
    __syncthreads();
    if (threadIdx.x == 0) {
        gate = up = 0;
        for (int w = 0; w < 4; ++w) { gate += gates[w]; up += ups[w]; }
        gate = float(DequantizeCast<T>::cast(gate));
        up = float(DequantizeCast<T>::cast(up));
        gateOutput[route * view.inter + row] = DequantizeCast<T>::cast(ExpertSwiglu(gate, up, view));
    }
}

// Each lane covers four low and four high nibbles from the same packed word.
// Both projection rows reuse the activation loads and their four-byte sums.
__device__ __forceinline__ float Q4KPartial(const block_q4_K &w, int lane, int group,
        int xlo, int xhi, int sumLo, int sumHi) {
    uint8_t sc0, sc1, m0, m1;
    get_scale_min_k4(group, w.scales, sc0, m0);
    get_scale_min_k4(group + 1, w.scales, sc1, m1);
    const uint32_t weight = gguf_cache_q8::get_int_b4(w.qs, lane);
    const int lo = gguf_cache_q8::ggml_cuda_dp4a(weight & 0x0f0f0f0f, xlo, 0);
    const int hi = gguf_cache_q8::ggml_cuda_dp4a((weight >> 4) & 0x0f0f0f0f, xhi, 0);
    return __low2float(w.dm) * (sc0 * lo + sc1 * hi) - __high2float(w.dm) * (m0 * sumLo + m1 * sumHi);
}

// Four consecutive Q3_K codes in each half of a 256-element block. The halves
// share the sign-mask byte and the packed scales have one nibble per half.
__device__ __forceinline__ float Q3KPartial(const block_q3_K &w, int lane, int xlo, int xhi) {
    const int word = lane % 8, shift = lane / 8;
    const uint32_t missing = ~gguf_cache_q8::get_int_b2(w.hmask, word);
    const uint32_t lo = gguf_cache_q8::get_int_b2(w.qs, word);
    const uint32_t hi = gguf_cache_q8::get_int_b2(w.qs, 8 + word);
    const int qlo = __vsub4((lo >> (2 * shift)) & 0x03030303, ((missing >> shift) & 0x01010101) << 2);
    const int qhi = __vsub4((hi >> (2 * shift)) & 0x03030303, ((missing >> (shift + 4)) & 0x01010101) << 2);
    const int group = lane / 4;
    const int low = w.scales[group], high = w.scales[8 + group % 4] >> (2 * (group / 4));
    const int scaleLo = ((low & 15) | ((high & 3) << 4)) - 32;
    const int scaleHi = ((low >> 4) | (high & 0x30)) - 32;
    return __half2float(w.d) * (scaleLo * gguf_cache_q8::ggml_cuda_dp4a(qlo, xlo, 0) +
                                scaleHi * gguf_cache_q8::ggml_cuda_dp4a(qhi, xhi, 0));
}

template<ggml_type Type>
__global__ void PackedGate(const Q8Activation *input, float *activation, Q4CudaMoeGGUFCacheView view) {
    const int route = blockIdx.y, lane = threadIdx.x % 32;
    using Block = std::conditional_t<Type == GGML_TYPE_Q3_K, block_q3_K, block_q4_K>;
    const auto *record = reinterpret_cast<const Block *>(ExpertWeight<true>(view, route));
    if (!record && view.preserveMissing) return;
    // The staged grid covers a few tiles per route, even when all slots are
    // empty. Occupied slots advance through the remaining output rows on GPU.
    for (int row = blockIdx.x * 4 + threadIdx.x / 32; row < view.inter; row += gridDim.x * 4) {
        float gate = 0, up = 0;
        if (record) {
            const int blocks = view.hidden / QK_K;
            const bool cross = view.numaGateType >= 0;
            const auto *g = record + size_t(cross ? 2 * row : row) * blocks;
            const auto *u = g + size_t(cross ? 1 : view.inter) * blocks;
            for (int b = 0; b < blocks; ++b) {
                if constexpr (Type == GGML_TYPE_Q3_K) {
                    const int xlo = gguf_cache_q8::get_int_b4(input[b].values, lane);
                    const int xhi = gguf_cache_q8::get_int_b4(input[b].values, lane + 32);
                    gate = fmaf(input[b].scale, Q3KPartial(g[b], lane, xlo, xhi), gate);
                    up = fmaf(input[b].scale, Q3KPartial(u[b], lane, xlo, xhi), up);
                } else {
                    const int group = 2 * (lane / 8), pos = group * 8 + lane % 8;
                    const int xlo = gguf_cache_q8::get_int_b4(input[b].values, pos);
                    const int xhi = gguf_cache_q8::get_int_b4(input[b].values, pos + 8);
                    const int sumLo = gguf_cache_q8::ggml_cuda_dp4a(0x01010101, xlo, 0);
                    const int sumHi = gguf_cache_q8::ggml_cuda_dp4a(0x01010101, xhi, 0);
                    gate = fmaf(input[b].scale, Q4KPartial(g[b], lane, group, xlo, xhi, sumLo, sumHi), gate);
                    up = fmaf(input[b].scale, Q4KPartial(u[b], lane, group, xlo, xhi, sumLo, sumHi), up);
                }
            }
            for (int mask = 16; mask; mask >>= 1) {
                gate += __shfl_down_sync(0xffffffff, gate, mask);
                up += __shfl_down_sync(0xffffffff, up, mask);
            }
        }
        if (lane == 0) activation[size_t(route) * view.inter + row] = ExpertSwiglu(gate, up, view);
    }
}

template<ggml_type type, typename T, typename View>
__global__ void Down(const T *gateOutput, T *output, View view,
                     const float *scores, int topk, size_t rowBytes, float *perExpert, int routes) {
    const int row = blockIdx.x, localRoute = threadIdx.x / 32;
    const int route = blockIdx.y*topk + localRoute;
    // A compact last block can be partial. Compact calls always write
    // perExpert, so these inactive warps never participate in a block barrier.
    if (route >= routes || !ActiveRoute(view, route)) return;
    const uint8_t *record = ExpertWeight<false>(view, route);
    float value = 0;
    if (record != nullptr) {
        const uint8_t *weight = record + size_t(row) * rowBytes;
        value = Dot<type>(
            weight, gateOutput + route * view.inter, view.inter, 0, 1);
    }
    if (perExpert) {
        if constexpr (std::is_same_v<View, Q4CudaMoeGGUFCacheView>) {
            if (!record && view.preserveMissing) return;
        }
        if (threadIdx.x % 32 == 0)
            perExpert[size_t(OriginalRoute(view, route))*view.hidden + row] = float(DequantizeCast<T>::cast(value));
        return;
    }
    extern __shared__ float partial[];
    if (threadIdx.x % 32 == 0) partial[localRoute] = float(DequantizeCast<T>::cast(value)) * scores[route];
    __syncthreads();
    if (threadIdx.x == 0) {
        float result = 0;
        for (int e = 0; e < topk; ++e) result += partial[e];
        output[size_t(blockIdx.y)*view.hidden + row] = DequantizeCast<T>::cast(result);
    }
}

#include "moe-gguf-batch.cuh"
#include "moe-gguf-kbatch.cuh"
template <int ROWS>
__global__ void __launch_bounds__(256, 2) KBatchPrepareSoaSubwarp64Kernel(
    const float *__restrict__ input,
    block_q8_1 *__restrict__ qInput,
    const uint8_t *const *__restrict__ table,
    const int32_t *__restrict__ indices,
    q4_moe_soa_sm75::MoeSoaLptGroups *__restrict__ grp,
    float *__restrict__ outF32,
    kbatch_moe::SharedDown branch) {
    const int tid = int(threadIdx.x);
    const int bid = int(blockIdx.x);
    constexpr int qBase = (ROWS > 1) ? 1 : 0;
    if constexpr (ROWS > 1) {
        if (bid == 0) {
            q4_moe_soa_sm75::BuildMoeSoaLptGroups(table, indices, 256, ROWS * 8, grp);
            return;
        }
    }
    // In verification, quantizing eight rows on two CTAs used to outlast
    // the shared projection. Independent row tiles own complete Q8 blocks.
    constexpr int sBase = qBase + 2 * ROWS;
    if (bid < sBase) {
        const int tile = bid - qBase;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            QuantizeQ8Tile(input, qInput, 2048, tile / 2, ((tile & 1) * 4 + i) * 256 + tid);
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && !defined(CUDA_NO_TENSOR_CORE)
    if constexpr (ROWS >= 4) {
        Qwen4SharedDownTile32Sm75(branch.hidden, branch.weight, outF32, branch.gate,
                                  ROWS, bid - sBase, tid);
        return;
    }
#endif
    Qwen4SharedDownSubwarp64Sm75<ROWS>(branch.hidden, branch.weight, outF32, branch.gate,
                                      bid - sBase, tid);
}

template <typename InT, bool WithSharedDown>
__global__ void __launch_bounds__(256) KBatchPrepareSoaKernel(
    const InT *__restrict__ input,
    block_q8_1 *__restrict__ qInput,
    const uint8_t *const *__restrict__ table,
    const int32_t *__restrict__ indices,
    q4_moe_soa_sm75::MoeSoaLptGroups *__restrict__ grp,
    float *__restrict__ outF32,
    const float *__restrict__ sharedInit,
    kbatch_moe::SharedDown branch,
    int rows) {
    const int tid = int(threadIdx.x);
    const int bid = int(blockIdx.x);
    const int qBase = (rows > 1) ? 1 : 0;
    if (rows > 1 && bid == 0) {
        q4_moe_soa_sm75::BuildMoeSoaLptGroups(table, indices, 256, rows * 8, grp);
        return;
    }
    if constexpr (WithSharedDown) {
        if (branch.width == 512) {
            // Compact 1-wave grid (<=67 CTAs on 68 SMs): 1 LPT + 2 Q8 + 64 SharedDown32!
            const int sBase = qBase + 2;
            if (bid < sBase) {
                const int qHalf = bid - qBase; // 0 -> cols 0..1023, 1 -> cols 1024..2047
                for (int r = 0; r < rows; ++r) {
#pragma unroll
                    for (int t4 = 0; t4 < 4; ++t4) {
                        QuantizeQ8Tile(input, qInput, 2048, r, (qHalf * 4 + t4) * 256 + tid);
                    }
                }
                return;
            }
            Qwen4SharedDownTile32Sm75(branch.hidden, branch.weight, outF32, branch.gate,
                                      rows, bid - sBase, tid);
            return;
        }
    }
    const int qBlocks = rows * 8;
    const int sBase = qBase + qBlocks;
    if (bid < sBase) {
        const int tile = bid - qBase;
        QuantizeQ8Tile(input, qInput, 2048, tile >> 3, ((tile & 7) << 8) + tid);
        return;
    }
    if constexpr (WithSharedDown) {
        Qwen4SharedDownTile<8, 1>(branch.hidden, branch.weight, outF32, branch.gate,
                                  rows, branch.width, 2048, bid - sBase, tid & 31, tid >> 5);
    } else {
        const int tile = bid - sBase;
        const int r = tile >> 3;
        const int c = ((tile & 7) << 8) + tid;
        const size_t idx = size_t(r) * 2048u + size_t(c);
        outF32[idx] = sharedInit ? sharedInit[idx] : 0.0f;
    }
}

template <typename OutT>
__global__ void CastF32ToOutKernel(const float *__restrict__ src, OutT *__restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = DequantizeCast<OutT>::cast(src[i]);
}

bool GroupedIQType(int type) {
    return type==GGML_TYPE_IQ2_XXS || type==GGML_TYPE_IQ2_XS || type==GGML_TYPE_IQ2_S ||
        type==GGML_TYPE_IQ3_XXS || type==GGML_TYPE_IQ3_S || type==GGML_TYPE_IQ4_NL || type==GGML_TYPE_IQ4_XS;
}
const q4core::kernels::Family ggufBatchFamily{5,"moe.gguf.gate_swiglu_down",__DATE__ " " __TIME__,{
    {"cuda.moe.gguf.q8",json11::Json::object{{"backend","cuda"},{"description","Existing Q8_1 expert projections"},{"graph",true}}},
    {"cuda.moe.gguf.grouped",json11::Json::object{{"backend","cuda"},{"description","Full-batch IQ decoded-weight reuse"},
        {"formats","IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS"},{"route_tile",2},{"row_limit","tensor indexing capacity"},{"graph",true}}},
    {"cuda.moe.gguf.grouped_shared",json11::Json::object{{"backend","cuda"},{"description","Grouped IQ with shared activation staging"},
        {"formats","IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS"},{"route_tile",2},{"row_limit","tensor indexing capacity"},
        {"shared_memory","device capacity checked; global input fallback"},{"graph",true}}},
    {"cuda.moe.gguf.q8_tiles_8",json11::Json::object{{"backend","cuda"},
        {"description","Q8 projection with exact virtual-warp output tiles"},
        {"gate_lanes",16},{"down_lanes",8},{"row_limit","tensor indexing capacity"},{"graph",true}}},
    {"cuda.moe.gguf.q8_tiles_16",json11::Json::object{{"backend","cuda"},
        {"description","Q8 projection with exact half-warp output tiles"},
        {"gate_lanes",16},{"down_lanes",16},{"row_limit","tensor indexing capacity"},{"graph",true}}}
}};
const bool ggufBatchRegistered=[] {q4core::kernels::Register(&ggufBatchFamily);return true;}();
template<typename View>
q4core::kernels::Signature GGUFSignature(const q4core::Data &input,const View &view,int topk) {
    const int layout=int(input.dataType) | (ExactSubwarpEnabled(view)?1<<16:0) |
        (std::is_same<View, Q4CudaMoeGGUFCacheView>::value ? (1 << 17) : 0);
    return {{5,Q4CudaGetDevice(),Q4CudaRuntimeArch(),input.dims[0],view.hidden,view.inter,topk,
        view.gateType,view.downType,NumaType<true>(view),NumaType<false>(view),layout}};
}
template<typename T,typename View>
bool Compute(const q4core::Data &,q4core::Data &,q4core::Data &,const View &,const float *,int,float * = nullptr,
    bool = false,const Q4CudaMoeStageEvents * = nullptr,int = -1);
template<typename T,typename View>
struct GGUFKernelContext {
    const q4core::Data &input;q4core::Data &gate,&output;const View &view;
    const float *scores;int topk;float *partial;bool prepared;const Q4CudaMoeStageEvents *events;
    static bool Run(void *opaque,int implementation) {
        auto &c=*static_cast<GGUFKernelContext *>(opaque);
        return Compute<T>(c.input,c.gate,c.output,c.view,c.scores,c.topk,c.partial,c.prepared,c.events,implementation);
    }
    static std::string Unsupported(void *opaque, int implementation) {
        auto &c = *static_cast<GGUFKernelContext *>(opaque);
        if ((implementation == 1 || implementation == 2) &&
                (c.input.dims[0] < 2 || ActiveRoutes(c.view, c.input.dims[0] * c.topk) != c.input.dims[0] * c.topk ||
                 !(GroupedIQType(c.view.gateType) || GroupedIQType(c.view.downType))))
            return "grouped reuse requires full multi-row IQ routes";
        return "";
    }
};

template<ggml_type Type, typename T, typename View>
static void LaunchGate(const T *input, T *output, View view, int topk, int routes) {
    if constexpr (std::is_same_v<T, float> && std::is_same_v<View, ResidentView> &&
                  (Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q3_K)) {
        using namespace q4_moe_soa_sm75;
        if (topk == 8 && routes <= 32 * topk && view.inter == kDFf && view.hidden == kDModel &&
            !view.swigluLimit && !(uintptr_t(input) & 15) && Q4CudaRuntimeArch() == 75) {
            SmallKDirect<Type><<<dim3(kDFf / 2, routes), 128, 0, cudaStreamPerThread>>>(input, output, view);
            return;
        }
    }
    Gate<Type><<<dim3(view.inter, routes), 128, 0, cudaStreamPerThread>>>(
        input, output, view, topk, ggml_row_size(Type, view.hidden));
}

template<typename T, typename View>
bool Compute(const q4core::Data &input, q4core::Data &gate, q4core::Data &output,
             const View &view, const float *scores, int topk, float *perExpert,
             bool q8InputPrepared, const Q4CudaMoeStageEvents *events,
             int implementation) {
    const int rows = input.dims[0], routes = ActiveRoutes(view, rows * topk);
    const int stages = view.workspace && view.workspaceBytes >= Q8WorkspaceBytes(rows, view.hidden, view.inter, topk)
        ? Q8Stages(view.gateType, view.downType, view.hidden, view.inter, rows) : 0;
    if (!NumaStagesSupported(view, stages)) return false;
    // Warmup needs a full output set for numerical validation. Compact route
    // fragments retain their exact fallback; row count is not restricted.
    const bool candidate = stages && (perExpert || (stages & 2)) && routes == rows * topk;
    if (implementation<0 && candidate && q4core::kernels::Enabled()) {
        const auto signature = GGUFSignature(input,view,topk);
        // Stage events belong to the live upload, not to an isolated timing
        // graph. Settle its down weights before numeric/timing trials, without
        // recording over the live scheduler's gate/down timing events.
        if (events && events->downReady && q4core::kernels::NeedsPreparation(signature) &&
            !Q4CudaGraphIsCapturing() && !Q4CudaGraphMemoryPoolActive())
            q4core::kernels::CudaCheck(cudaEventSynchronize(static_cast<cudaEvent_t>(events->downReady)));
        GGUFKernelContext<T,View> context{input,gate,output,view,scores,topk,perExpert,q8InputPrepared,nullptr};
        // Resident experts keep FP32 per-route sums in the ordinary Q8
        // workspace before the unchanged weighted reduction. Validate those
        // sums for every activation dtype, just like the hybrid path.
        float *checkedOutput = perExpert ? perExpert : reinterpret_cast<float *>(
            static_cast<uint8_t *>(view.workspace) + Q8Bytes(rows, view.hidden) + Q8Bytes(routes, view.inter));
        q4core::kernels::CudaCase benchmark{&context,GGUFKernelContext<T,View>::Run,GGUFKernelContext<T,View>::Unsupported,
            checkedOutput,size_t(routes)*view.hidden,false};
        const int selected=q4core::kernels::SelectCuda(ggufBatchFamily,signature,benchmark);
        context.events = events; // Actual execution keeps upload/compute overlap.
        if (selected>=0) {q4core::kernels::Bypass bypass;return q4core::kernels::LaunchCuda(ggufBatchFamily,benchmark,selected);}
    }
    // Unmeasured, disabled and graph-cold signatures retain the reference.
    const bool grouped=implementation==1 || implementation==2;
    const int downLanes = implementation == 3 ? 8 : implementation == 4 ? 16 : 0;
    const block_q8_1 *qInput = nullptr;
    block_q8_1 *qGate = nullptr;
    float *partial = perExpert;
    if (stages) {
        qInput = static_cast<const block_q8_1 *>(PreparedQ8Input(view) ? PreparedQ8Input(view) : view.workspace);
        qGate = reinterpret_cast<block_q8_1 *>(static_cast<uint8_t *>(view.workspace) + Q8Bytes(rows, view.hidden));
        if (!partial)
            partial = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(qGate) + Q8Bytes(routes, view.inter));
    }
    const T *gateInput = static_cast<const T *>(input.cudaData);
    // Pack the single-row gate input once for both projections. The existing
    // Q4_K path also rounds the activation passed to the down projection.
    const bool clippedK = view.swigluLimit > 0.f && std::is_same_v<T, float> &&
        (view.downType == GGML_TYPE_Q4_K || view.downType == GGML_TYPE_Q6_K);
    const bool numaQ4 = clippedK && view.gateType == GGML_TYPE_Q4_K;
    bool packedGate = false;
    const int32_t *quantizeSlots = nullptr;
    if (numaQ4 && (!view.workspace || view.workspaceBytes < size_t(rows) * view.hidden * sizeof(float))) return false;
    if constexpr (std::is_same_v<View, Q4CudaMoeGGUFCacheView> && std::is_same_v<T, float>) {
        packedGate = clippedK && (view.gateType == GGML_TYPE_Q4_K || view.gateType == GGML_TYPE_Q3_K) &&
            perExpert && rows == 1 && !view.routeMap &&
            (view.numaGateType < 0 || view.numaGateType == view.gateType) &&
            view.workspace && view.workspaceBytes >= size_t(view.hidden / QK_K) * sizeof(Q8Activation);
        if (packedGate) {
            auto *packed = static_cast<Q8Activation *>(view.workspace);
            PackQ8Activation<<<view.hidden / QK_K, QK_K, 0, cudaStreamPerThread>>>(gateInput, packed);
            const int tiles = (view.inter + 3) / 4;
            const int blocks = view.preserveMissing ? std::min(tiles, 64) : tiles;
            if (view.preserveMissing) quantizeSlots = view.routeSlots;
            auto *out = static_cast<float *>(gate.cudaData);
            if (view.gateType == GGML_TYPE_Q3_K)
                PackedGate<GGML_TYPE_Q3_K><<<dim3(blocks, routes), 128, 0, cudaStreamPerThread>>>(packed, out, view);
            else
                PackedGate<GGML_TYPE_Q4_K><<<dim3(blocks, routes), 128, 0, cudaStreamPerThread>>>(packed, out, view);
        }
    }
    if (numaQ4 && !packedGate) {
        glm5_gguf_cache::Quantize<<<dim3(view.hidden / QK_K, rows), 256, 0, cudaStreamPerThread>>>(
            gateInput, static_cast<float *>(view.workspace), view.hidden);
        gateInput = static_cast<const T *>(view.workspace);
    }
    bool groupedGate = false;
    const auto gateType = static_cast<ggml_type>(view.gateType);
    const auto downType = static_cast<ggml_type>(view.downType);
    if (stages & 1) {
        if (!q8InputPrepared && !PreparedQ8Input(view))
            QuantizeQ8<<<dim3((view.hidden+255)/256, rows), 256, 0, cudaStreamPerThread>>>(
                static_cast<const T *>(input.cudaData), static_cast<block_q8_1 *>(view.workspace), view.hidden);
        groupedGate = grouped && TryGGUFGroupedProjection<true>(qInput, static_cast<T *>(gate.cudaData), partial, view, rows, topk, routes, false, implementation==2);
        if (!groupedGate)
        switch (gateType) {
#define Q8_GATE(name) case GGML_TYPE_##name: \
            if (downLanes) LaunchQ8Projection<GGML_TYPE_##name, T, true, View, 16, true>( \
                qInput, static_cast<T *>(gate.cudaData), partial, view, topk, routes, \
                ggml_row_size(gateType, view.hidden)); \
            else LaunchQ8Gate<GGML_TYPE_##name>(qInput, static_cast<T *>(gate.cudaData), \
                partial, view, topk, routes, ggml_row_size(gateType, view.hidden)); break;
            GGUF_CACHE_Q8_TYPES(Q8_GATE)
#undef Q8_GATE
            default: return false;
        }
    } else if (!packedGate) {
        switch (gateType) {
#define LAUNCH_GATE(name) case GGML_TYPE_##name: \
            LaunchGate<GGML_TYPE_##name>(gateInput, static_cast<T *>(gate.cudaData), view, topk, routes); break;
            GGUF_CACHE_TYPES(LAUNCH_GATE)
#undef LAUNCH_GATE
            default: return false;
        }
    }
    if (numaQ4)
        glm5_gguf_cache::Quantize<<<dim3(view.inter / QK_K, routes), 256, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(gate.cudaData), static_cast<float *>(gate.cudaData), view.inter, nullptr, quantizeSlots);
    if (stages & 2)
        QuantizeQ8<<<dim3((view.inter+255)/256, routes), 256, 0, cudaStreamPerThread>>>(
            static_cast<const T *>(gate.cudaData), qGate, view.inter, DeviceRouteCount(view));
    // Gate/up and activation quantization do not read down weights. Run them
    // during the remaining DMA, and keep its wait out of scheduler timings.
    if (events && !Q4MoeWaitDown(*events)) return false;
    if (stages & 2) {
        if (!grouped || !TryGGUFGroupedProjection<false>(qGate, static_cast<T *>(gate.cudaData), partial, view, rows, topk, routes, groupedGate, implementation==2))
        switch (downType) {
#define Q8_DOWN(name) case GGML_TYPE_##name: \
            if (downLanes == 8) LaunchQ8Projection<GGML_TYPE_##name, T, false, View, 8, true>( \
                qGate, static_cast<T *>(gate.cudaData), partial, view, topk, routes, \
                ggml_row_size(downType, view.inter)); \
            else if (downLanes == 16) LaunchQ8Projection<GGML_TYPE_##name, T, false, View, 16, true>( \
                qGate, static_cast<T *>(gate.cudaData), partial, view, topk, routes, \
                ggml_row_size(downType, view.inter)); \
            else LaunchQ8Down<GGML_TYPE_##name>(qGate, static_cast<T *>(gate.cudaData), \
                partial, view, topk, routes, ggml_row_size(downType, view.inter)); break;
            GGUF_CACHE_Q8_TYPES(Q8_DOWN)
#undef Q8_DOWN
            default: return false;
        }
        if (!perExpert)
            Q8Reduce<<<dim3((view.hidden+255)/256, rows), 256, 0, cudaStreamPerThread>>>(
                partial, static_cast<T *>(output.cudaData), scores, view.hidden, topk);
    } else {
        switch (downType) {
        // Per-expert kernels never access the combined output. Do not retain
        // that caller-owned temporary address in a reusable resident graph.
#define LAUNCH_DOWN(name) case GGML_TYPE_##name: \
            Down<GGML_TYPE_##name><<<dim3(view.hidden, (routes+topk-1)/topk), topk*32, topk*sizeof(float), cudaStreamPerThread>>>( \
                static_cast<const T *>(gate.cudaData), perExpert ? nullptr : static_cast<T *>(output.cudaData), \
                view, scores, topk, ggml_row_size(downType, view.inter), perExpert, routes); break;
            GGUF_CACHE_TYPES(LAUNCH_DOWN)
#undef LAUNCH_DOWN
            default: return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

struct ResidentLayer {
    struct NativeWorkspace {
        q4core::Data quantized, activation, partial;
    };
    std::map<std::pair<int, int>, std::unique_ptr<NativeWorkspace>> nativeWorkspaces;
    int device = -1, experts = 0, gateType = -1, downType = -1, hidden = 0, inter = 0;
    void *table = nullptr;
    std::vector<const q4core::Data *> sources;
    std::vector<uint8_t *> hostPointers;
    bool soaAligned = false;
    std::atomic<bool> soaRepacked{false};
    std::mutex soaMutex;
    std::atomic<bool> retired{false};
    // A pointer table built by prefill alone does not establish that the
    // native V4.1 decode path and its scratch shape have been warmed.
    std::mutex warmMutex;
    std::set<std::pair<int, int>> warmedShapes;
    void MarkWarm(int rows, int topk) {
        if (Q4CudaGraphIsCapturing()) return;
        std::lock_guard<std::mutex> lock(warmMutex);
        warmedShapes.emplace(rows, topk);
    }
    ~ResidentLayer() {
        if (!table) return;
        int previous = -1;
        if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device) == cudaSuccess) {
            cudaFree(table);
            if (previous != device) cudaSetDevice(previous);
        }
    }
};
struct ResidentRegistry {
    std::mutex mutex;
    std::map<const q4core::Data *, std::shared_ptr<ResidentLayer>> layers;
    std::unordered_map<const q4core::Data *, const q4core::Data *> owners;
};
ResidentRegistry &ResidentLayers() {
    // Data destructors retire every live entry, including during static teardown.
    static auto *registry = new ResidentRegistry;
    return *registry;
}
thread_local std::unordered_map<const q4core::Data *, std::weak_ptr<ResidentLayer>> residentFront;

std::shared_ptr<ResidentLayer> GetResidentLayer(q4core::Data **weights, int count, int device, bool native = false) {
    // Tensor-parallel EP passes a full global slot array whose remote expert
    // entries are null.  Use the first complete local pair as the cache key
    // and metadata source; the grouped route table still retains the global
    // expert numbering and null slots are ignored by PrepareRoutes/Scatter.
    int firstPair = -1;
    for (int slot = 2; slot + 1 < count; slot += 2) {
        if (weights[slot] != nullptr && weights[slot + 1] != nullptr) {
            firstPair = slot;
            break;
        }
    }
    if (firstPair < 0) return {};
    const auto *gate0 = weights[firstPair];
    const auto *down0 = weights[firstPair + 1];
    const auto weightType = native ? q4core::NVFP4 : q4core::DATA_GGUF_FORMAT;
    if (gate0->dataType != weightType ||
        down0->dataType != weightType ||
        gate0->dims.size() != 2 || down0->dims.size() != 2) return {};
    const auto *key = gate0;
    auto front = residentFront.find(key);
    if (front != residentFront.end()) {
        auto layer = front->second.lock();
        if (layer && !layer->retired.load(std::memory_order_acquire) &&
            layer->device == device && (layer->experts + 1)*2 == count) return layer;
        residentFront.erase(front);
    }
    auto &registry = ResidentLayers();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto found = registry.layers.find(key);
    if (found != registry.layers.end()) {
        auto layer = found->second;
        if (layer->device != device || (layer->experts + 1)*2 != count) return {};
        residentFront[key] = layer;
        return layer;
    }
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return {};
    auto layer = std::make_shared<ResidentLayer>();
    layer->device = device;
    // Keep the full global expert count: route indices remain global and
    // grouped Scatter already skips null remote weights on each TP rank.
    layer->experts = count/2 - 1;
    layer->hidden = weights[firstPair]->dims[1];
    layer->inter = weights[firstPair]->dims[0]/2;
    layer->gateType = weights[firstPair]->ggmlType;
    layer->downType = weights[firstPair + 1]->ggmlType;
    if (layer->hidden <= 0 || layer->inter <= 0 || (native
        ? layer->hidden % 32 || layer->inter % 32
        : !Q4CudaMoeGGUFCacheSupported(layer->gateType, layer->hidden) ||
          !Q4CudaMoeGGUFCacheSupported(layer->downType, layer->inter))) return {};
    layer->hostPointers.assign(2*layer->experts, nullptr);
    bool aligned16 = true;
    for (int e = 0; e < layer->experts; ++e) {
        auto *gate = weights[2*(e+1)], *down = weights[2*(e+1)+1];
        if (!gate && !down) continue;
        if (!gate || !down) return {};
        for (int part = 0; part < 2; ++part) {
            auto *weight = part ? down : gate;
            const int rows = part ? layer->hidden : 2*layer->inter;
            const int cols = part ? layer->inter : layer->hidden;
            const int type = part ? layer->downType : layer->gateType;
            if (weight->dataType != weightType ||
                weight->dataDevice != q4core::CUDA || !weight->cudaData ||
                weight->dataDeviceIds != std::vector<int>{device} ||
                (!native && weight->ggmlType != type) || weight->dims != std::vector<int>({rows, cols})) return {};
            if (native && (!weight->directMemory || weight->blockK != 1 || weight->blockM != 32 ||
                    !weight->scales.empty() || weight->expansionBytes < size_t(rows) * (cols / 32) * 17))
                return {};
            auto owner = registry.owners.find(weight);
            if (owner != registry.owners.end() && owner->second != key) return {};
            // Moving just one expert retires the entire pointer table. Its
            // surviving matrices still have their individual packed layouts.
            // Rebuild the table from canonical rows, never a mix of layouts.
            if (!native && Q4CudaUnpackWeight(*weight, nullptr)) weight->IsRepacked = false;
            auto *ptr = static_cast<uint8_t *>(weight->cudaData);
            if ((reinterpret_cast<uintptr_t>(ptr) & 15) != 0) aligned16 = false;
            layer->hostPointers[2*e+part] = ptr;
            layer->sources.push_back(weight);
        }
    }
    layer->soaAligned = !native && aligned16;
    // A local EP shard may have fewer experts than the SM75 queue.
    // Only pad the pointer table, never the weight payload.
    if (layer->soaAligned && layer->experts < q4_moe_soa_sm75::kMaxExperts &&
        gate0->cudaDataBorrowed && Q4CudaRuntimeArch() == 75 &&
        layer->hidden == 2048 && layer->inter == 512) {
        layer->hostPointers.resize(2 * q4_moe_soa_sm75::kMaxExperts, nullptr);
    }
    const auto &pointers = layer->hostPointers;
    const size_t bytes = pointers.size() * sizeof(pointers[0]);
    if (cudaMalloc(&layer->table, bytes) != cudaSuccess) { cudaGetLastError(); return {}; }
    // Complete the one-time upload before publishing it to another stream.
    if (cudaMemcpy(layer->table, pointers.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return {};
    for (const auto *source : layer->sources) registry.owners[source] = key;
    registry.layers[key] = layer;
    if (residentFront.size() > 256) residentFront.clear();
    residentFront[key] = layer;
    return layer;
}

}

size_t Q4CudaMoeGGUFCacheWorkspaceBytes(int hidden, int inter) {
    // Bound shared Q8 input + the largest (IQ1_M) codebook below 48 KiB.
    if (hidden <= 0 || inter <= 0 || hidden > 24576 || inter > 24576 || hidden%32 || inter%32) return 0;
    const size_t v41 = Align16(size_t(8) * (hidden / 256) * sizeof(block_q8_K)) +
                       Align16(size_t(8 * 16) * (inter / 256) * sizeof(block_q8_K));
    return std::max({Q8WorkspaceBytes(1, hidden, inter, 32), v41,
        Q4CudaV41CanonicalGGUFCacheWorkspaceBytes(hidden, inter)});
}

size_t Q4CudaMoeGGUFCacheBatchWorkspaceBytes(int hidden, int inter, int rows, int topk) {
    if (rows <= 0 || topk <= 0 || topk > 32 || rows > INT_MAX / topk ||
        !Q4CudaMoeGGUFCacheWorkspaceBytes(hidden, inter)) return 0;
    const size_t base = (Q8WorkspaceBytes(rows, hidden, inter, topk) + 255) & ~size_t(255);
    return base + q4core::moe_routes::Plan::WorkspaceBytes(rows * topk);
}

bool Q4CudaMoeGGUFCacheNeedsPreparation(const q4core::Data &input,
        const Q4CudaMoeGGUFCacheView &view,int topk) {
    return q4core::kernels::Enabled() && input.dims.size()==2 && input.dims[0]>0 &&
        Q8Stages(view.gateType,view.downType,view.hidden,view.inter,input.dims[0]) &&
        q4core::kernels::NeedsPreparation(GGUFSignature(input,view,topk));
}

bool Q4CudaMoeGGUFPrepareQ8Input(const q4core::Data &input, void *destination, size_t bytes) {
    if (!destination || input.dataDevice != q4core::CUDA || !input.cudaData || input.dims.size() != 2 ||
        input.dims[0] < 1 || input.dims[1] < 1 || input.dims[1] % 32 ||
        bytes < Q8Bytes(input.dims[0], input.dims[1])) return false;
    const int rows = input.dims[0], hidden = input.dims[1];
    auto launch = [&](auto *typed) {
        QuantizeQ8<<<dim3((hidden+255)/256, rows), 256, 0, cudaStreamPerThread>>>(
            typed, static_cast<block_q8_1 *>(destination), hidden);
    };
    switch (input.dataType) {
        case q4core::FLOAT32: launch(static_cast<const float *>(input.cudaData)); break;
        case q4core::FLOAT16: launch(static_cast<const half *>(input.cudaData)); break;
        case q4core::BFLOAT16: launch(static_cast<const __nv_bfloat16 *>(input.cudaData)); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaMoeGGUFCacheQ8Supported(int gateType, int downType, int hidden, int inter) {
    return Q8Stages(gateType, downType, hidden, inter, 1) == 3;
}

bool Q4CudaMoeGGUFCacheNumaSupported(int gateType, int downType,
        int hidden, int inter, int rows) {
    const int gate = NumaOrdinary(gateType), down = NumaOrdinary(downType);
    if (rows <= 0 || !Q4CudaMoeGGUFCacheSupported(gate, hidden) ||
        !Q4CudaMoeGGUFCacheSupported(down, inter)) return false;
    const int stages = Q8Stages(gate, down, hidden, inter, rows);
    return (gateType == gate || ((stages & 1) && inter % 2 == 0)) &&
           (downType == down || ((stages & 2) && hidden % 4 == 0));
}

bool Q4CudaMoeGGUFCacheSupported(int type, int columns) {
    if (columns <= 0) return false;
    switch (static_cast<ggml_type>(type)) {
#define GGUF_SUPPORTED(name) case GGML_TYPE_##name:
        GGUF_CACHE_TYPES(GGUF_SUPPORTED)
#undef GGUF_SUPPORTED
#undef GGUF_CACHE_TYPES
            return columns % ggml_blck_size(static_cast<ggml_type>(type)) == 0;
        default: return false;
    }
}

bool Q4CudaMoeGGUFCacheCompute(const q4core::Data &input, q4core::Data &gate,
        q4core::Data &output, const Q4CudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert) {
    return Q4CudaMoeGGUFCacheComputeStaged(input, gate, output, view, scores, topk, perExpert, {});
}

// Count only successful multi-row dispatches. A route-indexed kernel is not a grouped MMQ.
static bool TrackGguf(bool ok, int rows, int gate, int down, flrt::paths::Event path) {
    return flrt::paths::moe(ok, rows, path, NumaOrdinary(gate) == GGML_TYPE_IQ3_XXS ||
                            NumaOrdinary(down) == GGML_TYPE_IQ3_XXS);
}

bool Q4CudaMoeGGUFCacheComputeStaged(const q4core::Data &input, q4core::Data &gate,
        q4core::Data &output, const Q4CudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert,
        const Q4CudaMoeStageEvents &events) {
    if (input.dims.size() != 2 || input.dims[0] <= 0 || input.dims[1] != view.hidden ||
        topk <= 0 || topk > 32 || input.dims[0] > INT_MAX / topk ||
        !scores || (!view.records && !view.recordPointers) || !view.routeSlots ||
        (view.activeRouteCount && !view.routeMap) ||
        (view.routeMap && (!perExpert || view.routeCount <= 0 || view.routeCount > input.dims[0]*topk)) ||
        !Q4CudaMoeGGUFCacheSupported(view.gateType, view.hidden) ||
        !Q4CudaMoeGGUFCacheSupported(view.downType, view.inter)) return false;
    if ((view.numaGateType >= 0 || view.numaDownType >= 0) &&
        (NumaOrdinary(view.numaGateType) != view.gateType ||
         NumaOrdinary(view.numaDownType) != view.downType ||
         !Q4CudaMoeGGUFCacheNumaSupported(view.numaGateType, view.numaDownType,
             view.hidden, view.inter, input.dims[0]))) return false;
    if (input.dataType == q4core::FLOAT32 && kbatch_moe::CanGroupCachedIQ4(view, input.dims[0], topk)) {
        return TrackGguf(kbatch_moe::CachedIQ4(static_cast<const float *>(input.cudaData), perExpert,
            view, input.dims[0], topk, events), input.dims[0], view.gateType, view.downType, flrt::paths::Indexed);
    }
    if (input.dataType == q4core::FLOAT32 && view.gateType == GGML_TYPE_Q8_0 &&
        view.downType == GGML_TYPE_Q8_0 &&
        q4_gguf_moe::SupportsVector(input.dims[0], topk, view.hidden, view.inter) &&
        view.swigluLimit <= 0 && !view.q8InputPrepared &&
        !view.preparedQ8Input && view.workspace &&
        !((uintptr_t(input.cudaData) | uintptr_t(gate.cudaData) | uintptr_t(view.workspace)) & 15) &&
        view.workspaceBytes >= q4_gguf_moe::VectorScratch(input.dims[0], topk, view.hidden) &&
        Q4CudaRuntimeArch() >= 75) {
        return TrackGguf(q4_gguf_moe::VectorProject({static_cast<const float *>(input.cudaData),
            static_cast<float *>(gate.cudaData), perExpert ? nullptr : static_cast<float *>(output.cudaData),
            perExpert, view.routeSlots, scores, input.dims[0], topk, view.hidden, view.inter,
            view.workspace, view.workspaceBytes}, &view, &events), input.dims[0], view.gateType, view.downType, flrt::paths::Indexed);
    }
    switch (input.dataType) {
        case q4core::FLOAT32: return TrackGguf(Compute<float>(input, gate, output, view, scores, topk, perExpert, view.q8InputPrepared, &events), input.dims[0], view.gateType, view.downType, flrt::paths::Indexed);
        case q4core::FLOAT16: return TrackGguf(Compute<half>(input, gate, output, view, scores, topk, perExpert, view.q8InputPrepared, &events), input.dims[0], view.gateType, view.downType, flrt::paths::Indexed);
        case q4core::BFLOAT16: return TrackGguf(Compute<__nv_bfloat16>(input, gate, output, view, scores, topk, perExpert, view.q8InputPrepared, &events), input.dims[0], view.gateType, view.downType, flrt::paths::Indexed);
        default: return false;
    }
}


namespace glm5_gguf_cache {
#define GLM5_GATE_TYPES(M) M(IQ2_XXS) M(IQ2_S) M(Q2_K) M(Q3_K) M(Q4_K)
#define GLM5_DOWN_Q8_TYPES(M) M(IQ3_XXS) M(IQ4_XS) M(Q2_K) M(Q3_K) M(Q4_K)

template<ggml_type Type> constexpr size_t BlockBytes() {
    if constexpr (Type == GGML_TYPE_Q2_K) return sizeof(block_q2_K);
    if constexpr (Type == GGML_TYPE_Q3_K) return sizeof(block_q3_K);
    if constexpr (Type == GGML_TYPE_Q4_K) return sizeof(block_q4_K);
    if constexpr (Type == GGML_TYPE_IQ2_XXS) return sizeof(block_iq2_xxs);
    if constexpr (Type == GGML_TYPE_IQ2_S) return sizeof(block_iq2_s);
    if constexpr (Type == GGML_TYPE_IQ3_XXS) return sizeof(block_iq3_xxs);
    return sizeof(block_iq4_xs);
}

#include "moe-glm5-k.cuh"

// Read NUMA's interleaved/R4 rows without materializing canonical weights.
// Preserve the canonical decoder's per-lane FMA and warp reduction order;
// GLM's Q8_K/BF16 arithmetic is distinct from the ordinary Q8_1 projections.
template<ggml_type Type, typename T, bool Vector = false>
__device__ __forceinline__ float NumaDot(const uint8_t *record, int row,
        size_t pitch, int storageType, const T *input, int columns, int warp, int warps) {
#if __CUDA_ARCH__ == 750
    if constexpr (Vector && std::is_same_v<T, float> && (Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q3_K || Type == GGML_TYPE_Q4_K)) {
        // Cache allocations are aligned; retain the scalar path for external
        // views into a workspace or weight buffer with a smaller alignment.
        if ((reinterpret_cast<uintptr_t>(input) % 16 | reinterpret_cast<uintptr_t>(record) % 4) == 0) {
            if (storageType >= 0 && storageType != Type)
                return KDotVector<Type, true>(record, row, pitch, input, columns, warp, warps);
            return KDotVector<Type, false>(record, row, pitch, input, columns, warp, warps);
        }
    }
#endif
    if constexpr (Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q3_K || Type == GGML_TYPE_Q4_K) {
        if (storageType >= 0 && storageType != Type) {
            const auto *blocks = record + size_t(row/4)*4*pitch;
            const int lane = threadIdx.x%32;
            float sum = 0;
            Q4GgufGemvDotOutput<T> dot{input, &sum, 0};
            for (int b=warp; b<columns/QK_K; b+=warps) {
                const auto *block = blocks + size_t(b)*4*BlockBytes<Type>();
                auto y = dot + b*QK_K;
                // Preserve each ordinary decoder's lane ownership and FMA order.
                if constexpr (Type == GGML_TYPE_Q2_K) {
                    for (int c=lane; c<QK_K; c+=32)
                        y[c] = DequantizeCast<T>::cast(Q4GgufKRegroupedValue<Type>(block,row%4,c));
                } else if constexpr (Type == GGML_TYPE_Q3_K) {
                    for (int pass=0; pass<2; ++pass) {
                        const int t=lane+32*pass, r=t/4, tid=r/2;
                        const int first=128*(tid/4)+32*(tid%4)+16*(r%2)+4*(t%4);
                        for (int j=0; j<4; ++j)
                            y[first+j] = DequantizeCast<T>::cast(Q4GgufKRegroupedValue<Type>(block,row%4,first+j));
                    }
                } else {
                    const int first=64*(lane/8)+4*(lane%8);
                    for (int j=0; j<4; ++j) for (int half=0; half<2; ++half) {
                        const int c=first+j+32*half;
                        y[c] = DequantizeCast<T>::cast(Q4GgufKRegroupedValue<Type>(block,row%4,c));
                    }
                }
            }
            for (int mask=16; mask; mask>>=1) sum+=__shfl_down_sync(0xffffffff,sum,mask);
            return sum;
        }
    }
    if constexpr (Type == GGML_TYPE_IQ2_XXS || Type == GGML_TYPE_IQ2_S || Type == GGML_TYPE_IQ3_XXS) {
        if (storageType >= 0 && storageType != Type) {
            using Block = std::conditional_t<Type == GGML_TYPE_IQ2_XXS, block_iq2_xxs_r4,
                std::conditional_t<Type == GGML_TYPE_IQ2_S, block_iq2_s_r4, block_iq3_xxs_r4>>;
            const auto *blocks = reinterpret_cast<const Block *>(record + size_t(row / 4) * 4 * pitch);
            const int lane = threadIdx.x % 32, il = lane / 8, ib = lane % 8, r = row % 4;
            float sum = 0;
            Q4GgufGemvDotOutput<T> dot{input, &sum, 0};
            for (int b = warp; b < columns / QK_K; b += warps) {
                const auto &q = blocks[b];
                auto y = dot + b * QK_K + 32 * ib + 8 * il;
                if constexpr (Type == GGML_TYPE_IQ3_XXS) {
                    const uint32_t aux = gguf_cache_q8::R4SignsAndScale(q.sas + 16 * ib + 4 * r);
                    const uint32_t grid0 = iq3xxs_grid[q.qs[32 * ib + 8 * r + 2 * il]];
                    const uint32_t grid1 = iq3xxs_grid[q.qs[32 * ib + 8 * r + 2 * il + 1]];
                    const uint8_t signs = ksigns_iq2xs[(aux >> (7 * il)) & 0x7f];
                    const float d = __half2float(q.d[r]) * (0.5f + (aux >> 28)) * 0.5f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int q0 = (grid0 >> (8u * j)) & 0xffu, q1 = (grid1 >> (8u * j)) & 0xffu;
                        const float sign0 = (signs & (1u << j)) ? -1.f : 1.f;
                        const float sign1 = (signs & (1u << (j + 4))) ? -1.f : 1.f;
                        y[j] = DequantizeCast<T>::cast(d * q0 * sign0);
                        y[j + 4] = DequantizeCast<T>::cast(d * q1 * sign1);
                    }
                } else {
                    uint64_t grid;
                    uint8_t signs;
                    float d;
                    if constexpr (Type == GGML_TYPE_IQ2_XXS) {
                        const uint32_t aux = gguf_cache_q8::R4SignsAndScale(q.sas + 16 * ib + 4 * r);
                        grid = iq2xxs_grid[q.qs[16 * ib + 4 * r + il]];
                        signs = ksigns_iq2xs[(aux >> (7 * il)) & 0x7f];
                        d = __half2float(q.d[r]) * (0.5f + (aux >> 28)) * 0.25f;
                    } else {
                        const unsigned index = q.qs[16 * ib + 4 * r + il] |
                            ((unsigned(q.qh[4 * ib + r]) << (8 - 2 * il)) & 0x300u);
                        grid = iq2s_grid[index];
                        signs = q.signs[16 * ib + 4 * r + il];
                        const int scale = (q.scales[4 * ib + r] >> (4 * (il / 2))) & 15;
                        d = __half2float(q.d[r]) * (0.5f + scale) * 0.25f;
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int value = (grid >> (8u * j)) & 0xffu;
                        const float sign = (signs & (1u << j)) ? -1.f : 1.f;
                        y[j] = DequantizeCast<T>::cast(d * value * sign);
                    }
                }
            }
            for (int mask = 16; mask; mask >>= 1) sum += __shfl_down_sync(0xffffffff, sum, mask);
            return sum;
        }
    }
    return Dot<Type>(record + size_t(row) * pitch, input, columns, warp, warps);
}

// Match iqk_quantize_row_q8_K on the CPU: one FP32 positive scale per
// 256 elements and nearest-even integer rounding. Keep the dequantized
// activation in scratch; original expert weights remain packed in VRAM.
template<bool Packed, typename T>
__global__ void Quantize(const T *input, float *output, int columns, float *packed, const int32_t *slots) {
    if (slots && slots[blockIdx.y] < 0) return;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const size_t offset = size_t(blockIdx.y) * columns + c;
    float scale;
    const int q = QuantizeSymmetricK(float(input[offset]), scale);
    const float value = __fmul_rn(scale, float(q));
    if constexpr (Packed) {
        // Keep canonical gate input for subsequent staged experts. Down input
        // only needs the layout consumed by the vector loads.
        if (output) output[offset] = value;
        const int t = threadIdx.x, lane = (t % 32 / 8) * 8 + t / 32;
        packed[size_t(blockIdx.y) * columns + blockIdx.x * 256 +
            (t % 8 / 4) * 128 + lane * 4 + t % 4] = value;
    } else {
        output[offset] = value;
    }
}

enum class Q2PairLayout { None, Canonical, R4 };

template<ggml_type Type, class View, bool Tp = false, Q2PairLayout Q2Layout = Q2PairLayout::None>
__global__ void Gate(const float *input, __nv_bfloat16 *activation,
                    View view, const float *scores, float limit, int topk, int rank = 0) {
    const int row = blockIdx.x, route = blockIdx.y;
    const int outputRow = row + (Tp ? rank * (view.inter / 2) : 0);
    const int original = OriginalRoute(view, route);
    input += size_t(original / topk) * view.hidden;
    const auto *record = ExpertWeight<true>(view, route);
    if (!record) {
        if (threadIdx.x == 0) activation[size_t(route) * view.inter + outputRow] = __float2bfloat16_rn(0);
        return;
    }
    const size_t pitch = size_t(view.hidden / QK_K) * BlockBytes<Type>();
    const int warp = threadIdx.x / 32;
    const int storage = NumaType<true>(view);
    float gate, up;
    bool paired = false;
#if __CUDA_ARCH__ == 750
    if constexpr (std::is_same_v<View, Q4CudaMoeGGUFCacheView> &&
        (Q2Layout != Q2PairLayout::None || Type == GGML_TYPE_Q3_K || Type == GGML_TYPE_Q4_K)) {
        if ((reinterpret_cast<uintptr_t>(input) % 16 | reinterpret_cast<uintptr_t>(record) % (Q2Layout == Q2PairLayout::R4 ? 8 : 4)) == 0) {
            if constexpr (Q2Layout == Q2PairLayout::R4) {
                gate = KDotQ2R4Pair(record, 2 * row, pitch, input, view.hidden, warp, 4, up);
            } else {
                const int g = storage >= 0 ? 2 * row : row;
                const int u = storage >= 0 ? 2 * row + 1 : row + view.inter / (Tp ? 2 : 1);
                if constexpr (Q2Layout == Q2PairLayout::Canonical) {
                    gate = KDotQ2Pair(record, g, u, pitch, input, view.hidden, warp, 4, up);
                } else {
                    if (storage >= 0 && storage != Type)
                        gate = KDotVector<Type, true, 2>(record, g, pitch, input, view.hidden, warp, 4, u, &up);
                    else
                        gate = KDotVector<Type, false, 2>(record, g, pitch, input, view.hidden, warp, 4, u, &up);
                }
            }
            paired = true;
        }
    }
#endif
    if (!paired) {
        gate = NumaDot<Type, float, std::is_same_v<View, Q4CudaMoeGGUFCacheView>>(record, storage >= 0 ? 2 * row : row,
            pitch, storage, input, view.hidden, warp, 4);
        up = NumaDot<Type, float, std::is_same_v<View, Q4CudaMoeGGUFCacheView>>(record, storage >= 0 ? 2 * row + 1 : row + view.inter / (Tp ? 2 : 1),
            pitch, storage, input, view.hidden, warp, 4);
    }
    __shared__ float gates[4], ups[4];
    if (threadIdx.x % 32 == 0) { gates[warp] = gate; ups[warp] = up; }
    __syncthreads();
    if (threadIdx.x == 0) {
        gate = up = 0;
        for (int i = 0; i < 4; ++i) { gate += gates[i]; up += ups[i]; }
        gate = __bfloat162float(__float2bfloat16_rn(gate));
        up = __bfloat162float(__float2bfloat16_rn(up));
        if (limit > 0) { gate = fminf(gate, limit); up = fmaxf(-limit, fminf(up, limit)); }
        const float value = __fmul_rn(__fmul_rn(gate / (1.f + expf(-gate)), up), scores[original]);
        activation[size_t(route) * view.inter + outputRow] = __float2bfloat16_rn(value);
    }
}

template<ggml_type Type, typename T, class View, bool Tp = false>
__global__ void Down(const T *activation, float *output, View view, int rank = 0) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, route = blockIdx.y;
    if (row >= view.hidden) return;
    const auto *record = ExpertWeight<false>(view, route);
    const size_t pitch = size_t(view.inter / QK_K) * BlockBytes<Type>();
    const float value = record ? NumaDot<Type, T, std::is_same_v<View, Q4CudaMoeGGUFCacheView>>(record, row, pitch, NumaType<false>(view),
        activation + size_t(route) * view.inter, view.inter, 0, 1) : 0;
    if (threadIdx.x % 32 == 0)
        output[size_t(OriginalRoute(view, route)) * view.hidden + row + (Tp ? rank * (view.hidden / 2) : 0)] =
            __bfloat162float(__float2bfloat16_rn(value));
}
// One warp computes two output rows with shared input loads.
template<bool Native>
__global__ void DownQ2Pair(const float *activation, float *output, Q4CudaMoeGGUFCacheView view) {
    const int row = blockIdx.x * 8 + 2 * (threadIdx.x / 32), route = blockIdx.y;
    if (row >= view.hidden) return;
    const auto *record = ExpertWeight<false>(view, route);
    const auto *input = activation + size_t(route) * view.inter;
    const size_t pitch = size_t(view.inter / QK_K) * sizeof(block_q2_K);
    float first = 0, second = 0;
    if (record) {
        if ((reinterpret_cast<uintptr_t>(input) % 16 | reinterpret_cast<uintptr_t>(record) % (Native ? 8 : 4)) == 0) {
            if constexpr (Native)
                first = KDotQ2R4Pair(record, row, pitch, input, view.inter, 0, 1, second);
            else
                first = KDotQ2Pair(record, row, row + 1, pitch, input, view.inter, 0, 1, second);
        } else {
            first = NumaDot<GGML_TYPE_Q2_K, float, true>(record, row, pitch, view.numaDownType, input, view.inter, 0, 1);
            second = NumaDot<GGML_TYPE_Q2_K, float, true>(record, row + 1, pitch, view.numaDownType, input, view.inter, 0, 1);
        }
    }
    if (threadIdx.x % 32 == 0) {
        const size_t offset = size_t(OriginalRoute(view, route)) * view.hidden + row;
        output[offset] = __bfloat162float(__float2bfloat16_rn(first));
        output[offset + 1] = __bfloat162float(__float2bfloat16_rn(second));
    }
}
#include "moe-glm5-iq.cuh"

bool Sm75IQSupported() {
    const int device = Q4CudaGetDevice();
    static thread_local std::map<int, bool> supported;
    const auto it = supported.find(device);
    if (it != supported.end()) return it->second;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) return false;
    return supported[device] = (major == 7 && minor == 5);
}

template<bool GateStage, class View> bool CanonicalIQ(const View &) { return true; }
template<bool GateStage> bool CanonicalIQ(const Q4CudaMoeGGUFCacheView &view) {
    // Native NUMA gate/up rows are interleaved, including ordinary IQ types.
    // Down rows are canonical only for the ordinary type, never its R4 form.
    if constexpr (GateStage) return view.numaGateType < 0;
    return view.numaDownType < 0 || view.numaDownType == view.downType;
}

// Compile Q2 layouts separately so unused branches do not increase registers.
template<ggml_type Type, class View>
void LaunchGate(const float *input, __nv_bfloat16 *activation, const View &view,
        const float *scores, float limit, int topk, int routes) {
    if constexpr (Type == GGML_TYPE_Q2_K && std::is_same_v<View, Q4CudaMoeGGUFCacheView>) {
        if (Sm75IQSupported()) {
            if (view.numaGateType == GGML_TYPE_Q2_K_R4) {
                Gate<Type, View, false, Q2PairLayout::R4><<<dim3(view.inter, routes), 128, 0, cudaStreamPerThread>>>(
                    input, activation, view, scores, limit, topk);
                return;
            }
            if (view.numaGateType < 0 || view.numaGateType == Type) {
                Gate<Type, View, false, Q2PairLayout::Canonical><<<dim3(view.inter, routes), 128, 0, cudaStreamPerThread>>>(
                    input, activation, view, scores, limit, topk);
                return;
            }
        }
    }
    Gate<Type><<<dim3(view.inter, routes), 128, 0, cudaStreamPerThread>>>(
        input, activation, view, scores, limit, topk);
}

template<ggml_type Type, class View>
void LaunchDown(const float *input, float *output, const View &view, int routes) {
    if constexpr (Type == GGML_TYPE_Q2_K && std::is_same_v<View, Q4CudaMoeGGUFCacheView>) {
        if (Sm75IQSupported()) {
            if (view.numaDownType == GGML_TYPE_Q2_K_R4) {
                DownQ2Pair<true><<<dim3((view.hidden + 7) / 8, routes), 128, 0, cudaStreamPerThread>>>(input, output, view);
                return;
            }
            if (view.numaDownType < 0 || view.numaDownType == Type) {
                DownQ2Pair<false><<<dim3((view.hidden + 7) / 8, routes), 128, 0, cudaStreamPerThread>>>(input, output, view);
                return;
            }
        }
    }
    Down<Type><<<dim3((view.hidden + 3) / 4, routes), 128, 0, cudaStreamPerThread>>>(input, output, view);
}

template<class View>
bool Compute(const q4core::Data &input, q4core::Data &activation,
        const View &view, const float *scores, int topk, float swigluLimit,
        float *perExpert, bool q8InputPrepared = false,
        const Q4CudaMoeStageEvents *events = nullptr) {
    const int rows = input.dims[0];
    auto *x = static_cast<float *>(view.workspace);
    auto *y = x + size_t(rows) * view.hidden;
    const int routes = ActiveRoutes(view, rows * topk);
    const size_t xElements = size_t(rows) * view.hidden, yElements = size_t(routes) * view.inter;
    const bool sm75 = rows > 0 && rows <= 32 && routes > 0 && view.hidden == 4096 && view.inter == 2048 &&
        (view.gateType == GGML_TYPE_IQ2_XXS || view.downType == GGML_TYPE_IQ3_XXS) &&
        reinterpret_cast<uintptr_t>(view.workspace) % 16 == 0 &&
        view.workspaceBytes >= (xElements + yElements + std::max(xElements, yElements)) * sizeof(float) &&
        Sm75IQSupported();
    const bool packedGate = sm75 && view.gateType == GGML_TYPE_IQ2_XXS && CanonicalIQ<true>(view);
    const bool packedDown = sm75 && view.downType == GGML_TYPE_IQ3_XXS && CanonicalIQ<false>(view);
    auto *packed = y + yElements;
    q4_gguf_moe::AllocateTensor(activation, q4core::BFLOAT16,
        std::vector<int>({routes, view.inter}), Q4CudaGetDevice());
    if (!q8InputPrepared && !packedGate) glm5_gguf_cache::Quantize<<<dim3(view.hidden / QK_K, rows), 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(input.cudaData), x, view.hidden);
    if (packedGate) {
        if (q8InputPrepared)
            PackIQActivation<<<dim3(view.hidden / 256, rows), 256, 0, cudaStreamPerThread>>>(x, packed, view.hidden);
        else
            Quantize<true><<<dim3(view.hidden / 256, rows), 256, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(input.cudaData), x, view.hidden, packed);
        GateIQ2XXSSm75<<<dim3(view.inter / 2, routes), 128, 0, cudaStreamPerThread>>>(packed,
            static_cast<__nv_bfloat16 *>(activation.cudaData), view, scores, swigluLimit, topk);
    } else switch (view.gateType) {
#define GLM5_GATE(name) case GGML_TYPE_##name: \
        glm5_gguf_cache::LaunchGate<GGML_TYPE_##name>( \
            x, static_cast<__nv_bfloat16 *>(activation.cudaData), view, scores, swigluLimit, topk, routes); break;
        GLM5_GATE_TYPES(GLM5_GATE)
#undef GLM5_GATE
        default: return false;
    }
    // Match the CPU GGUF dot kernels, including IQ4_XS: quantize the BF16
    // activation to Q8_K before down projection. Decoded weights stay FP32.
    {
        if (packedDown)
            Quantize<true><<<dim3(view.inter / 256, routes), 256, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(activation.cudaData), nullptr, view.inter, packed);
        else
            glm5_gguf_cache::Quantize<<<dim3(view.inter / QK_K, routes), 256, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(activation.cudaData), y, view.inter);
        if (events && !Q4MoeWaitDown(*events)) return false;
        if (packedDown) {
            DownIQ3XXSSm75<<<dim3(view.hidden / 4, routes), 128, 0, cudaStreamPerThread>>>(packed, perExpert, view);
        } else switch (view.downType) {
#define GLM5_DOWN(name) case GGML_TYPE_##name: \
            glm5_gguf_cache::LaunchDown<GGML_TYPE_##name>(y, perExpert, view, routes); break;
            GLM5_DOWN_Q8_TYPES(GLM5_DOWN)
#undef GLM5_DOWN
            default: return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}
} // namespace glm5_gguf_cache

bool Q4CudaMoeGlm5GGUFCacheSupported(int gateType, int downType, int hidden, int inter) {
    switch (gateType) {
#define GLM5_CASE(name) case GGML_TYPE_##name:
        GLM5_GATE_TYPES(GLM5_CASE) break;
        default: return false;
    }
    switch (downType) {
        GLM5_DOWN_Q8_TYPES(GLM5_CASE) break;
        default: return false;
    }
#undef GLM5_CASE
    return hidden > 0 && inter > 0 && hidden % QK_K == 0 && inter % QK_K == 0 &&
           Q4CudaMoeGGUFCacheWorkspaceBytes(hidden, inter) >=
               (size_t(hidden) + 16 * size_t(inter)) * sizeof(float);
}
bool Q4CudaMoeGlm5GGUFTpStage(bool down, int rank,
        const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view, const float *scores,
        int topk, float swigluLimit, float *perExpert) {
    using namespace glm5_gguf_cache;
    using View = Q4CudaMoeGGUFCacheView;
    const int rows = input.dims.size() == 2 ? input.dims[0] : 0;
    const int routes = ActiveRoutes(view, rows * topk);
    if (rank < 0 || rank > 1 || rows < 1 || rows > 9 || routes < 1 ||
        topk < 1 || topk > 16 || view.hidden != 4096 || view.inter != 2048 ||
        input.dataType != q4core::BFLOAT16 || !input.cudaData ||
        !view.records || !view.routeSlots || !scores || !perExpert ||
        view.numaGateType >= 0 || view.numaDownType >= 0 ||
        !view.workspace || reinterpret_cast<uintptr_t>(view.workspace) % 16 ||
        view.workspaceBytes < std::max(size_t(rows) * view.hidden, size_t(routes) * view.inter) * sizeof(float) ||
        !Q4CudaMoeGlm5GGUFCacheSupported(view.gateType, view.downType, view.hidden, view.inter) ||
        !Sm75IQSupported()) return false;
    auto *scratch = static_cast<float *>(view.workspace);
    if (!down) {
        q4_gguf_moe::AllocateTensor(activation, q4core::BFLOAT16, {routes, view.inter}, Q4CudaGetDevice());
        if (view.gateType == GGML_TYPE_IQ2_XXS) {
            Quantize<true><<<dim3(16, rows), 256, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(input.cudaData), nullptr, view.hidden, scratch);
            GateIQ2XXSSm75<View, true><<<dim3(512, routes), 128, 0, cudaStreamPerThread>>>(scratch,
                static_cast<__nv_bfloat16 *>(activation.cudaData), view, scores, swigluLimit, topk, rank);
        } else {
            Quantize<<<dim3(16, rows), 256, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(input.cudaData), scratch, view.hidden);
            switch (view.gateType) {
#define GLM5_TP_GATE(name) case GGML_TYPE_##name: \
                Gate<GGML_TYPE_##name, View, true><<<dim3(1024, routes), 128, 0, cudaStreamPerThread>>>( \
                    scratch, static_cast<__nv_bfloat16 *>(activation.cudaData), view, scores, swigluLimit, topk, rank); break;
                GLM5_GATE_TYPES(GLM5_TP_GATE)
#undef GLM5_TP_GATE
                default: return false;
            }
        }
    } else if (view.downType == GGML_TYPE_IQ3_XXS) {
        Quantize<true><<<dim3(8, routes), 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(activation.cudaData), nullptr, view.inter, scratch);
        DownIQ3XXSSm75<View, true><<<dim3(512, routes), 128, 0, cudaStreamPerThread>>>(scratch, perExpert, view, rank);
    } else {
        Quantize<<<dim3(8, routes), 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(activation.cudaData), scratch, view.inter);
        switch (view.downType) {
#define GLM5_TP_DOWN(name) case GGML_TYPE_##name: \
            Down<GGML_TYPE_##name, float, View, true><<<dim3(512, routes), 128, 0, cudaStreamPerThread>>>( \
                scratch, perExpert, view, rank); break;
            GLM5_DOWN_Q8_TYPES(GLM5_TP_DOWN)
#undef GLM5_TP_DOWN
            default: return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}
#undef GLM5_GATE_TYPES
#undef GLM5_DOWN_Q8_TYPES

bool Q4CudaMoeGlm5GGUFCacheNumaSupported(int gateType, int downType, int hidden, int inter) {
    return Q4CudaMoeGlm5GGUFCacheSupported(NumaOrdinary(gateType), NumaOrdinary(downType), hidden, inter) &&
        inter % 2 == 0 && hidden % 4 == 0;
}

bool Q4CudaMoeGlm5GGUFCacheCompute(const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view, const float *scores, int topk,
        float swigluLimit, float *perExpert) {
    return Q4CudaMoeGlm5GGUFCacheComputeStaged(input, activation, view,
        scores, topk, swigluLimit, perExpert, {});
}

bool Q4CudaMoeGlm5GGUFCacheComputeStaged(const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view, const float *scores, int topk,
        float swigluLimit, float *perExpert, const Q4CudaMoeStageEvents &events) {
    const int rows = input.dims.size() == 2 ? input.dims[0] : 0;
    if (input.dataDevice != q4core::CUDA || input.dataType != q4core::BFLOAT16 ||
        rows <= 0 || input.dims[1] != view.hidden || !input.cudaData || topk < 1 || topk > 16 ||
        rows > 65535 / topk ||
        !Q4CudaMoeGlm5GGUFCacheSupported(view.gateType, view.downType, view.hidden, view.inter) ||
        !view.workspace || view.workspaceBytes < size_t(rows) * (size_t(view.hidden) + size_t(topk) * view.inter) * sizeof(float) ||
        (view.routeMap && (view.routeCount <= 0 || view.routeCount > rows * topk)) ||
        !scores || !perExpert || (!view.records && !view.recordPointers) || !view.routeSlots) return false;
    if ((view.numaGateType >= 0 || view.numaDownType >= 0) &&
        (NumaOrdinary(view.numaGateType) != view.gateType || NumaOrdinary(view.numaDownType) != view.downType ||
         !Q4CudaMoeGlm5GGUFCacheNumaSupported(view.numaGateType, view.numaDownType, view.hidden, view.inter))) return false;
    return glm5_gguf_cache::Compute(input, activation, view, scores, topk,
        swigluLimit, perExpert, view.q8InputPrepared, &events);
}

bool Q4CudaMergeMOEGlm5GGUFResident(
        const q4core::Data &input, q4core::Data &activation,
        q4core::Data &workspace, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk, float swigluLimit) {
    using q4_gguf_moe::AllocateTensor;
    const int device = Q4CudaGetDevice();
    if (input.dataDevice != q4core::CUDA || input.dataType != q4core::BFLOAT16 ||
        input.dataDeviceIds != std::vector<int>{device} || !input.cudaData ||
        input.dims.size() != 2 || input.dims[0] <= 0 || topk < 1 || topk > 16 ||
        !indices || !scores || !weights || weightsBatch < 4 || weightsBatch % 2 ||
        !weights[2] || !weights[3] || weights[2]->dims.size() != 2 ||
        input.dims[1] != weights[2]->dims[1]) return false;
    auto layer = GetResidentLayer(weights, weightsBatch, device);
    if (!layer || !Q4CudaMoeGlm5GGUFCacheSupported(
            layer->gateType, layer->downType, layer->hidden, layer->inter)) return false;
    const int rows = input.dims[0], hidden = layer->hidden, inter = layer->inter;
    if (rows > 32) {
        const int chunkRows = std::min(rows, 1024);
        const size_t bytes = q4_gguf_mmq::Glm5GroupedWorkspaceBytes(
            layer->gateType, layer->downType, chunkRows, hidden, inter, layer->experts, topk);
        if (bytes && bytes <= size_t(INT32_MAX)) {
            AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
            AllocateTensor(activation, q4core::BFLOAT16, {chunkRows*topk, inter}, device);
            AllocateTensor(output, q4core::BFLOAT16, {rows, hidden}, device);
            for (int first = 0; first < rows; first += chunkRows) {
                const int count = std::min(chunkRows, rows-first);
                q4core::Data batch, result;
                batch.FakeFrom(input, size_t(first)*hidden*sizeof(__nv_bfloat16));
                batch.Resize({count, hidden});
                result.FakeFrom(output, size_t(first)*hidden*sizeof(__nv_bfloat16));
                result.Resize({count, hidden});
                if (!q4_gguf_mmq::RunGlm5Grouped(batch, activation, result, layer->table,
                        indices + size_t(first)*topk, scores + size_t(first)*topk, workspace.cudaData,
                        layer->gateType, layer->downType, hidden, inter, layer->experts, topk,
                        swigluLimit)) return false;
            }
            return true;
        }
    }
    // Bound workspace and CUDA grid.y independently of prefill length.
    const int chunkRows = std::min(rows, 256);
    const size_t quantBytes = size_t(chunkRows) * (hidden + topk * inter) * sizeof(float);
    const size_t bytes = quantBytes + size_t(chunkRows) * topk * hidden * sizeof(float);
    if (bytes > size_t(INT32_MAX)) return false;
    AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
    AllocateTensor(output, q4core::BFLOAT16, {rows, hidden}, device);
    auto *perExpert = reinterpret_cast<float *>(static_cast<uint8_t *>(workspace.cudaData) + quantBytes);
    for (int first = 0; first < rows; first += chunkRows) {
        const int count = std::min(chunkRows, rows - first);
        q4core::Data batch;
        batch.FakeFrom(input, size_t(first) * hidden * sizeof(__nv_bfloat16));
        batch.Resize({count, hidden});
        const ResidentView view{static_cast<const uint8_t *const *>(layer->table),
            indices + size_t(first) * topk, layer->experts, layer->gateType, layer->downType,
            hidden, inter, workspace.cudaData, quantBytes};
        if (!glm5_gguf_cache::Compute(batch, activation, view,
                scores + size_t(first) * topk, topk, swigluLimit, perExpert)) return false;
        // Both inputs alias the GPU results: reuse GLM's ordered BF16 reduction.
        q4core::cuda::dsv41_cache::Reduce<<<dim3((hidden + 255) / 256, count), 256, 0, cudaStreamPerThread>>>(
            perExpert, perExpert, view.indices, view.indices,
            static_cast<__nv_bfloat16 *>(output.cudaData) + size_t(first) * hidden, hidden, topk);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

void Q4CudaReleaseMoeGGUFResident(const q4core::Data *weight) {
    if (!weight) return;
    if (weight->cudaData && weight->dataType == q4core::DATA_GGUF_FORMAT && !weight->isFake)
        q4core::sm75::ReleaseWeight(weight->cudaData);
    auto &registry = ResidentLayers();
    std::shared_ptr<ResidentLayer> retired;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto owner = registry.owners.find(weight);
        if (owner == registry.owners.end()) return;
        auto layer = registry.layers.find(owner->second);
        if (layer == registry.layers.end()) return;
        retired = std::move(layer->second);
        retired->retired.store(true, std::memory_order_release);
        registry.layers.erase(layer);
        for (const auto *source : retired->sources) registry.owners.erase(source);
    }
    // cudaFree runs outside the registry lock, on the allocation's own GPU.
}

static bool TryEnsureResidentSoa(ResidentLayer &layer, int topk, cudaStream_t stream) {
    if (layer.soaRepacked.load(std::memory_order_acquire)) return topk == 8;
    if (topk != 8 || Q4CudaRuntimeArch() != 75 ||
        q4core::Q4CudaGetLinearExactBatchThreshold() != 0 ||
        !layer.soaAligned || layer.hidden != 2048 || layer.inter != 512 ||
        layer.hostPointers.size() != 2 * q4_moe_soa_sm75::kMaxExperts ||
        !q4_moe_soa_sm75::IsSoaMoePair(layer.gateType, layer.downType) ||
        q4_moe_soa_sm75::GetSmCount() < 8 ||
        !Qwen4HasKernelImage<KBatchPrepareSoaKernel<float, true>, 75>() ||
        !Qwen4HasKernelImage<KBatchPrepareSoaSubwarp64Kernel<4>, 75>() ||
        !Qwen4HasKernelImage<q4_moe_soa_sm75::Sm75PersistentSliceMoeNWKernel<21, 21, 8, 4>, 75>() ||
        !Qwen4HasKernelImage<q4_moe_soa_sm75::Sm75PersistentSliceMoeNWKernel<21, 21, 16, 2>, 75>() ||
        !Qwen4HasKernelImage<q4_moe_soa_sm75::ReduceMoeSlices, 75>() ||
        !Qwen4HasKernelImage<q4_moe_soa_sm75::Sm75SingleRowSliceMoeKernel<21, 21>, 75>()) {
        return false;
    }
    if (Q4CudaGraphIsCapturing()) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    std::lock_guard<std::mutex> lock(layer.soaMutex);
    if (layer.soaRepacked.load(std::memory_order_acquire)) return true;
    if (!q4_moe_soa_sm75::RepackLayerInplace(
            layer.gateType, layer.downType, layer.hostPointers.data(), layer.experts, stream)) {
        return false;
    }
    {
        auto &registry = q4core::sm75::Layouts();
        std::lock_guard<std::mutex> guard(registry.mutex);
        for (size_t i = 0; i < layer.hostPointers.size(); ++i)
            if (auto *ptr = layer.hostPointers[i])
                registry.packed[ptr] = (i & 1) ? q4core::sm75::Layout::ExpertDown
                                               : q4core::sm75::Layout::ExpertGateUp;
    }
    layer.soaRepacked.store(true, std::memory_order_release);
    return true;
}

__global__ void __launch_bounds__(64) AddSharedVec4Kernel(
        float *__restrict__ dst, const float *__restrict__ src, int vec4Count) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx < vec4Count) {
        const float4 a = reinterpret_cast<const float4 *>(dst)[idx];
        const float4 b = reinterpret_cast<const float4 *>(src)[idx];
        reinterpret_cast<float4 *>(dst)[idx] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

static bool RunSoaResidentChunks(const q4core::Data &input, q4core::Data &output, q4core::Data &workspace,
                                 const ResidentLayer &layer, const int32_t *indices, const float *scores,
                                 int topk, int device, const float *shared = nullptr, int region = -1) {
    using q4_gguf_moe::AllocateTensor;
    if (topk != 8 || layer.hidden != 2048 || layer.inter != 512 ||
        layer.hostPointers.size() != 2 * q4_moe_soa_sm75::kMaxExperts) return false;
    const int rows = input.dims[0];
    // Single- and multi-token expert tiles apply their scales in a different
    // order. Keep the original grouping for deterministic sampling.
    const bool ordered = q4core::qwen4::Sm75ReductionScope::Ordered();
    const int maxChunk = std::min(rows, ordered ? 8 : q4_moe_soa_sm75::kGroupRows);
    const size_t qBytes = Align16(Q8Bytes(maxChunk, 2048));
    const size_t grpBytes = Align16(sizeof(q4_moe_soa_sm75::MoeSoaLptGroups));
    const bool needTmpOut = (input.dataType != q4core::FLOAT32);
    const size_t outTmpBytes = needTmpOut ? Align16(size_t(maxChunk) * 2048u * sizeof(float)) : 0u;
    const size_t partialOffset = qBytes + grpBytes + outTmpBytes;
    const size_t totalBytes = partialOffset + (ordered ? q4_moe_soa_sm75::SlicePartialBytes(maxChunk) : 0);
    if (totalBytes > size_t(INT32_MAX)) return false;

    AllocateTensor(output, input.dataType, {rows, 2048}, device);
    AllocateTensor(workspace, q4core::INT8, {int(totalBytes)}, device);

    const auto stream = cudaStreamPerThread;
    auto *qInput = static_cast<block_q8_1 *>(workspace.cudaData);
    auto *grp = reinterpret_cast<q4_moe_soa_sm75::MoeSoaLptGroups *>(
        static_cast<uint8_t *>(workspace.cudaData) + qBytes);
    auto *tmpOut = needTmpOut
        ? reinterpret_cast<float *>(static_cast<uint8_t *>(workspace.cudaData) + qBytes + grpBytes)
        : nullptr;
    const auto *table = static_cast<const uint8_t *const *>(layer.table);
    const kbatch_moe::SharedDown emptyBranch{};

    const bool deferJoin = (rows == 1 && shared != nullptr && region >= 0 && !needTmpOut);
    if (shared && region >= 0 && !deferJoin) Q4CudaGraphMarkParallelJoin(region);

    const size_t elemBytes = input.dataType == q4core::FLOAT32 ? sizeof(float) : sizeof(half);
    for (int first = 0; first < rows; first += maxChunk) {
        const int count = std::min(maxChunk, rows - first);
        const int qBase = (count > 1) ? 1 : 0;
        const int prepGrid = qBase + count * 16;
        const int32_t *idxChunk = indices + size_t(first) * 8;
        const float *scChunk = scores + size_t(first) * 8;
        const float *shChunk = (shared && !deferJoin) ? (shared + size_t(first) * 2048u) : nullptr;
        float *outF32 = needTmpOut
            ? tmpOut
            : (static_cast<float *>(output.cudaData) + size_t(first) * 2048u);

        switch (input.dataType) {
            case q4core::FLOAT32:
                KBatchPrepareSoaKernel<float, false><<<unsigned(prepGrid), 256, 0, stream>>>(
                    static_cast<const float *>(input.cudaData) + size_t(first) * 2048u,
                    qInput, table, idxChunk, grp, outF32, shChunk, emptyBranch, count);
                break;
            case q4core::FLOAT16:
                KBatchPrepareSoaKernel<half, false><<<unsigned(prepGrid), 256, 0, stream>>>(
                    static_cast<const half *>(input.cudaData) + size_t(first) * 2048u,
                    qInput, table, idxChunk, grp, outF32, shChunk, emptyBranch, count);
                break;
            case q4core::BFLOAT16:
                KBatchPrepareSoaKernel<__nv_bfloat16, false><<<unsigned(prepGrid), 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16 *>(input.cudaData) + size_t(first) * 2048u,
                    qInput, table, idxChunk, grp, outF32, shChunk, emptyBranch, count);
                break;
            default:
                return false;
        }
        if (!q4_moe_soa_sm75::LaunchPersistentSliceMoe(
                layer.gateType, layer.downType, table, grp, idxChunk, scChunk,
                qInput, 0.0f, ordered ? reinterpret_cast<float *>(static_cast<uint8_t *>(workspace.cudaData) + partialOffset) : nullptr,
                outF32, count, stream)) {
            return false;
        }
        if (deferJoin) {
            Q4CudaGraphMarkParallelJoin(region);
            AddSharedVec4Kernel<<<8u, 64u, 0, stream>>>(outF32, shared, 512);
        }
        if (needTmpOut) {
            const size_t elems = size_t(count) * 2048u;
            const unsigned blocks = unsigned((elems + 255u) / 256u);
            if (input.dataType == q4core::FLOAT16) {
                CastF32ToOutKernel<half><<<blocks, 256, 0, stream>>>(
                    outF32, reinterpret_cast<half *>(static_cast<uint8_t *>(output.cudaData) + size_t(first) * 2048u * elemBytes), elems);
            } else {
                CastF32ToOutKernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                    outF32, reinterpret_cast<__nv_bfloat16 *>(static_cast<uint8_t *>(output.cudaData) + size_t(first) * 2048u * elemBytes), elems);
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

// One CTA owns a full Q8_1 block of SwiGLU outputs. Preserve the virtual
// 32-lane reduction tree used by the separate resident projections.
template<ggml_type Type>
static __global__ void ResidentIQGateQuant(const block_q8_1 *input, block_q8_1 *gate,
                                          ResidentView view, size_t rowBytes) {
    __shared__ uint64_t grid[gguf_cache_q8::Format<Type>::gridSize];
    __shared__ float values[32];
    const int route = blockIdx.y, local = threadIdx.x / 16;
    const int row = blockIdx.x * 32 + local;
    const uint8_t *record = ExpertWeight<true>(view, route);
    gguf_cache_q8::StageGrid<Type>(grid);
    __syncthreads();
    float value = 0.0f;
    if (record) {
        const auto *x = input + (route / 8) * (view.hidden / 32);
        const float g = ProjectionDot<Type, 16, true>(record, row, rowBytes, -1, x, view.hidden, grid);
        const float u = ProjectionDot<Type, 16, true>(record, row + view.inter, rowBytes, -1, x, view.hidden, grid);
        value = ExpertSwiglu(g, u, view);
    }
    if (threadIdx.x % 16 == 0) values[local] = value;
    __syncthreads();
    if (threadIdx.x < 32)
        QuantizeQ8Tile(values, gate + size_t(route) * (view.inter / 32) + blockIdx.x, 32, 0, threadIdx.x);
}

// One CTA handles a 32-channel tile for one or two routes to the same IQ2
// expert. Two adjacent 8-lane groups compute gate and up in parallel.
template<ggml_type Type>
static __global__ void ResidentIQ2GateQuant(const block_q8_1 *input, block_q8_1 *gate,
                                           ResidentView view, size_t rowBytes, q4core::moe_routes::Plan plan) {
    const int group = blockIdx.y;
    if (group >= *plan.groups) return;
    const int first = plan.starts[group], last = plan.starts[group + 1];
    const auto *weight = reinterpret_cast<const uint8_t *>(plan.records[group]);
    __shared__ uint64_t grid[gguf_cache_q8::Format<Type>::gridSize];
    __shared__ float values[2][32];
    gguf_cache_q8::StageGrid<Type>(grid);
    const int r0 = plan.entries[first], r1 = plan.entries[last - 1];
    const int local = threadIdx.x / 16, up = (threadIdx.x / 8) & 1;
    const int row = blockIdx.x * 32 + local + up * 512;
    const uint8_t *w = weight + row * rowBytes;
    const int lane = threadIdx.x & 7;
    __syncthreads();
    auto compute = [&](auto count) {
        constexpr int n = decltype(count)::value;
        // Four virtual lanes per physical lane. Blocks b and b+4 accumulate
        // together, then fold lanes 16 and 8 before the physical shuffles.
        // Unroll all four slots so the accumulator stays in registers.
        float acc[n][4]{};
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
#pragma unroll
            for (int i = 0; i < n; ++i) {
                const auto *x = input + (i ? r1 : r0) / 8 * 64 + b * 8;
                acc[i][b % 4] += gguf_cache_q8::DotIQ2<Type>(w, x, b, lane * 2, grid);
            }
        }
#pragma unroll
        for (int i = 0; i < n; ++i) {
            float v = __fadd_rn(acc[i][0], acc[i][2]) + __fadd_rn(acc[i][1], acc[i][3]);
#pragma unroll
            for (int d = 4; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d, 8);
            const float partner = __shfl_xor_sync(0xffffffffu, v, 8, 16);
            if (threadIdx.x % 16 == 0) values[i][local] = ExpertSwiglu(v, partner, view);
        }
    };
    if (last - first == 1) compute(std::integral_constant<int, 1>{});
    else compute(std::integral_constant<int, 2>{});
    __syncthreads();
    const int warp = threadIdx.x / 32;
    if (warp < last - first)
        QuantizeQ8Tile(values[warp], gate + (warp ? r1 : r0) * 16 + blockIdx.x, 32, 0, threadIdx.x % 32);
}

template<class F>
static bool DispatchResidentIQ(int type, F fn) {
    switch (type) {
#define RESIDENT_IQ(T) case GGML_TYPE_##T: fn(std::integral_constant<ggml_type, GGML_TYPE_##T>{}); return true;
        RESIDENT_IQ(IQ1_M) RESIDENT_IQ(IQ2_XXS) RESIDENT_IQ(IQ2_XS) RESIDENT_IQ(IQ2_S)
        RESIDENT_IQ(IQ3_XXS) RESIDENT_IQ(IQ3_S)
#undef RESIDENT_IQ
        default: return false;
    }
}

static bool IsResidentIQ(int type) {
    return DispatchResidentIQ(type, [](auto) {});
}

// Both callers guard the SM120 top-8 shape. A packed eight-row launch also
// computes the shared down projection while building the compact IQ2 plan.
static bool RunResidentIQ(const q4core::Data &input, q4core::Data &output, const ResidentView &view,
                          const float *scores, bool paired, const float *shared, int region,
                          kbatch_moe::SharedDown branch = {}) {
    constexpr int topk = 8;
    const int rows = input.dims[0], routes = rows * topk;
    auto *qInput = static_cast<block_q8_1 *>(view.workspace);
    auto *qGate = reinterpret_cast<block_q8_1 *>(static_cast<uint8_t *>(view.workspace) + Q8Bytes(rows, view.hidden));
    const auto *x = static_cast<const float *>(input.cudaData);
    const dim3 grid(view.inter / 32, routes);
    const uint64_t *down = nullptr;
    if (paired) {
        using q4core::moe_routes::Plan;
        const size_t offset = kbatch_moe::KBatchPlanOffset(rows, view.hidden, view.inter, topk, true);
        Plan plan(static_cast<uint8_t *>(view.workspace) + offset, routes, Plan::TemporaryBytes(routes));
        kbatch_moe::PrepareCompact(x, qInput, view, nullptr, plan, rows, routes, 1, branch);
        DispatchResidentIQ(view.gateType, [&](auto type) {
            if constexpr (gguf_cache_q8::IsIQ2(decltype(type)::value))
                ResidentIQ2GateQuant<decltype(type)::value><<<grid, 512, 0, cudaStreamPerThread>>>(
                    qInput, qGate, view, ggml_row_size(type, view.hidden), plan);
        });
        down = plan.keys;
    } else {
        QuantizeQ8<<<dim3(view.hidden / 256, rows), 256, 0, cudaStreamPerThread>>>(x, qInput, view.hidden);
        DispatchResidentIQ(view.gateType, [&](auto type) {
            ResidentIQGateQuant<decltype(type)::value><<<grid, 512, 0, cudaStreamPerThread>>>(
                qInput, qGate, view, ggml_row_size(type, view.hidden));
        });
    }
    if (!branch.output) Q4CudaGraphMarkParallelJoin(region);
    DispatchResidentIQ(view.downType, [&](auto type) {
        kbatch_moe::KBatchDownTop8<decltype(type)::value, true><<<dim3(view.hidden / 4, rows), 256, 0, cudaStreamPerThread>>>(
            qGate, view, scores, shared, static_cast<float *>(output.cudaData), ggml_row_size(type, view.inter), down);
    });
    return cudaGetLastError() == cudaSuccess;
}

namespace {
// Q2_K/Q3_K use FP32 inputs, including in mixed-format layers. Group
// repeated routes without going through the input quantizer. Two warps
// share the four partials of the original gate and up projections.
template<ggml_type Type, int Rows, int Inter>
__device__ __forceinline__ void SmallKPair(const float *input, float *output,
        const uint8_t *record, const int *routes) {
    using namespace q4_moe_soa_sm75;
    using Block = std::conditional_t<Type == GGML_TYPE_Q3_K, block_q3_K, block_q2_K>;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * 2 + warp / 2;
    const auto *w = reinterpret_cast<const Block *>(record) + row * kNbGU;
    float2 acc[Rows][2] = {};
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int k = warp % 2 + part * 2 + tile * 4;
#pragma unroll
            for (int t = 0; t < Rows; ++t) {
                float x[8];
                LoadSmallK<Type>(input + (routes[t] / 8) * kDModel + k * QK_K, lane, x);
                auto &r = acc[t][part];
                r.x = SmallKDotBlock<Type>(w[k], lane, x, r.x);
                r.y = SmallKDotBlock<Type>(w[Inter * kNbGU + k], lane, x, r.y);
            }
        }
    }
    __shared__ float2 partial[Rows][2][4];
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            auto &r = acc[t][part];
#pragma unroll
            for (int d = 16; d; d >>= 1) {
                r.x += __shfl_down_sync(0xffffffffu, r.x, d);
                r.y += __shfl_down_sync(0xffffffffu, r.y, d);
            }
            if (!lane) partial[t][warp / 2][part * 2 + warp % 2] = r;
        }
    }
    __syncthreads();
    if (threadIdx.x < 2 * Rows) {
        const int t = threadIdx.x / 2, col = threadIdx.x % 2;
        float g = 0, u = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            g += partial[t][col][i].x;
            u += partial[t][col][i].y;
        }
        output[routes[t] * Inter + blockIdx.x * 2 + col] = g / (1.f + expf(-g)) * u;
    }
}

// For the wider resident experts, keep the original route order and
// write directly to the existing gate tensor without a routing plan.
template<ggml_type Type>
__global__ void SmallKDirect(const float *input, float *output, ResidentView view) {
    constexpr int inter = q4_moe_soa_sm75::kDFf;
    const int route = blockIdx.y;
    const auto *record = ExpertWeight<true>(view, route);
    if (!record) {
        if (threadIdx.x < 2) output[route * inter + blockIdx.x * 2 + threadIdx.x] = 0.f;
        return;
    }
    SmallKPair<Type, 1, inter>(input, output, record, &route);
}

} // namespace

template<ggml_type Type>
__global__ void SmallKGate(const float *input, float *output, q4core::moe_routes::Plan plan) {
    const int group = blockIdx.y;
    if (group >= *plan.groups) return;
    const auto *record = reinterpret_cast<const uint8_t *>(plan.records[group]);
    const int start = plan.starts[group];
    if (plan.starts[group + 1] - start == 2)
        SmallKPair<Type, 2, QK_K>(input, output, record, plan.entries + start);
    else
        SmallKPair<Type, 1, QK_K>(input, output, record, plan.entries + start);
}

// The route plan omits masked experts. Their gate rows have no producer.
__global__ void QuantizeRoutedGate(const float *gate, block_q8_1 *output, const uint64_t *down) {
    if (down[blockIdx.x]) QuantizeQ8Tile(gate, output, QK_K, blockIdx.x, threadIdx.x);
}

static bool TryResidentBatch(const q4core::Data &input, q4core::Data &output, q4core::Data &workspace,
                             ResidentLayer &layer, const int32_t *indices, const float *scores,
                             int topk, int device, const float *shared = nullptr, int region = -1,
                             bool halfReduction = false) {
    using q4_gguf_moe::AllocateTensor;
    const int rows = input.dims[0];
    if (input.dataType == q4core::FLOAT32 && layer.gateType == GGML_TYPE_Q8_0 &&
        layer.downType == GGML_TYPE_Q8_0 && layer.soaAligned &&
        q4_gguf_moe::SupportsVector(rows, topk, layer.hidden, layer.inter) &&
        !(uintptr_t(input.cudaData) & 15) && Q4CudaRuntimeArch() >= 75) {
        // The plan, partials and gate outputs have disjoint lifetimes from
        // other MoE scratch. Keep a single graph-stable allocation.
        const size_t scratch = q4_gguf_moe::VectorScratch(rows, topk, layer.hidden);
        const size_t gateBytes = size_t(rows) * topk * layer.inter * sizeof(float);
        AllocateTensor(workspace, q4core::INT8, {int(scratch + gateBytes)}, device);
        auto *gate = static_cast<uint8_t *>(workspace.cudaData);
        if (uintptr_t(gate) & 15) return false;
        AllocateTensor(output, halfReduction ? q4core::FLOAT16 : input.dataType, {rows, layer.hidden}, device);
        return q4_gguf_moe::VectorProject({static_cast<const float *>(input.cudaData),
            reinterpret_cast<float *>(gate), output.cudaData, nullptr, indices, scores, rows, topk,
            layer.hidden, layer.inter, gate + gateBytes, scratch,
            static_cast<const uint8_t *const *>(layer.table), layer.experts, shared, halfReduction, region});
    }
    const bool iqDown = layer.downType == GGML_TYPE_IQ4_XS;
    if (input.dataType == q4core::FLOAT32 && layer.soaAligned &&
        (layer.gateType == GGML_TYPE_Q2_K || layer.gateType == GGML_TYPE_Q3_K) &&
        ((iqDown && shared && halfReduction) ||
         (layer.downType == GGML_TYPE_Q4_K && !shared && !halfReduction)) &&
        layer.hidden == 2048 && layer.inter == QK_K && topk == 8 && rows >= 2 && rows <= 8 &&
        layer.experts <= q4core::moe_routes::GroupThreads && layer.sources.size() == 2 * size_t(layer.experts) &&
        !(uintptr_t(input.cudaData) & 15) &&
        Q4CudaRuntimeArch() >= 75) {
        const int routes = rows * topk;
        using Plan = q4core::moe_routes::Plan;
        const size_t gateBytes = size_t(routes) * QK_K * sizeof(float);
        const size_t planOffset = gateBytes + (iqDown ? Q8Bytes(routes, QK_K) : 0);
        const size_t bytes = planOffset + Plan::WorkspaceBytes(routes);
        AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
        auto *base = static_cast<uint8_t *>(workspace.cudaData);
        if (uintptr_t(base) & 15) return false;
        AllocateTensor(output, halfReduction ? q4core::FLOAT16 : q4core::FLOAT32, {rows, layer.hidden}, device);
        const auto *x = static_cast<const float *>(input.cudaData);
        auto *gate = reinterpret_cast<float *>(base);
        const ResidentView view{static_cast<const uint8_t *const *>(layer.table), indices,
            layer.experts, layer.gateType, layer.downType, layer.hidden, layer.inter, base, bytes};
        Plan plan(base + planOffset, routes, Plan::TemporaryBytes(routes));
        const auto stream = cudaStreamPerThread;
        // Only the CSR builder runs. Each tile holds one or two routes.
        kbatch_moe::KBatchPrepare<float><<<1, q4core::moe_routes::GroupThreads, 0, stream>>>(
            x, nullptr, view, nullptr, plan, routes, 1);
        const dim3 grid(QK_K / 2, routes);
        if (layer.gateType == GGML_TYPE_Q2_K)
            SmallKGate<GGML_TYPE_Q2_K><<<grid, 128, 0, stream>>>(x, gate, plan);
        else
            SmallKGate<GGML_TYPE_Q3_K><<<grid, 128, 0, stream>>>(x, gate, plan);
        if (iqDown) {
            auto *qGate = reinterpret_cast<block_q8_1 *>(base + gateBytes);
            QuantizeRoutedGate<<<routes, QK_K, 0, stream>>>(gate, qGate, plan.keys);
            if (region >= 0) Q4CudaGraphMarkParallelJoin(region);
            kbatch_moe::KBatchDownTop8<GGML_TYPE_IQ4_XS, false, 1, half>
                <<<dim3(layer.hidden / 4, rows), 256, 0, stream>>>(
                    qGate, view, scores, shared, static_cast<half *>(output.cudaData),
                    sizeof(block_iq4_xs), plan.keys);
        } else {
            Down<GGML_TYPE_Q4_K><<<dim3(layer.hidden, rows), topk * 32, topk * sizeof(float), stream>>>(
                gate, static_cast<float *>(output.cudaData), view, scores, topk, sizeof(block_q4_K), nullptr, routes);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (halfReduction) return false;
    if (layer.soaRepacked.load(std::memory_order_acquire) ||
        (rows <= 8 && topk == 8 && TryEnsureResidentSoa(layer, topk, cudaStreamPerThread))) {
        return RunSoaResidentChunks(input, output, workspace, layer, indices, scores, topk, device, shared, region);
    }
    const bool lowIQ = input.dataType == q4core::FLOAT32 && rows >= 2 && rows <= 8 && topk == 8 &&
                       layer.experts == 256 && Q4CudaRuntimeArch() == 75;
    const bool kBatch = kbatch_moe::IsKBatchSupported(layer.gateType, layer.downType, layer.hidden, layer.inter, lowIQ);
    const bool fuse = input.dataType == q4core::FLOAT32 &&
        kbatch_moe::CanFuseSharedTop8(rows, layer.hidden, layer.inter, topk, shared);
    if (!kBatch && !(fuse && IsResidentIQ(layer.gateType) && IsResidentIQ(layer.downType))) return false;
    const bool compact = rows > 1 && layer.experts <= q4core::moe_routes::GroupThreads;
    const bool paired = !kBatch && compact && gguf_cache_q8::IsIQ2(layer.gateType);
    // Non-compact KBatch needs partials for invalid routes. Unpaired IQ
    // projections read route IDs directly and need no group plan.
    const bool direct = fuse && (rows == 1 || compact);
    const size_t bytes = kBatch || paired
        ? kbatch_moe::KBatchWorkspaceBytes(rows, layer.hidden, layer.inter, topk, direct)
        : Q8Bytes(rows, layer.hidden) + Q8Bytes(rows * topk, layer.inter);
    if (!bytes || bytes > size_t(INT32_MAX)) return false;
    AllocateTensor(output, input.dataType, {rows, layer.hidden}, device);
    AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
    const ResidentView view{static_cast<const uint8_t *const *>(layer.table), indices,
        layer.experts, layer.gateType, layer.downType, layer.hidden, layer.inter, workspace.cudaData, bytes};
    if (!kBatch) return RunResidentIQ(input, output, view, scores, paired, shared, region);
    switch (input.dataType) {
        case q4core::FLOAT32: return kbatch_moe::TryRunKBatch<float>(input, output, view, scores, rows, topk, direct, shared, region);
        case q4core::FLOAT16: return kbatch_moe::TryRunKBatch<half>(input, output, view, scores, rows, topk, false);
        case q4core::BFLOAT16: return kbatch_moe::TryRunKBatch<__nv_bfloat16>(input, output, view, scores, rows, topk, false);
        default: return false;
    }
}

bool q4core::TryGgufRoutedMoe(const Data &input, const Data &router, const Data &up, const Data &down,
                      const Data &gate, Data **weights, int count, float scale,
                      Data &ids, Data &scores, Data &output, Data &workspace, Data &shared, bool halfShard) {
    using q4_gguf_moe::AllocateTensor;
    const int rows = input.dims.size() == 2 ? input.dims[0] : 0;
    if (rows != 8 && (rows < 1 || rows > 8 || Q4CudaRuntimeArch() != 75)) return false;
    // The packed path keeps the same FP32 router, FP16 shared expert, Q8_1
    // activations and top-k accumulation as the unfused resident implementation.
    if (count != 514 || !weights || !weights[2] || weights[2]->dataType != DATA_GGUF_FORMAT ||
        input.dataType != FLOAT32 || input.dims[1] != 2048 ||
        weights[0] || weights[1] || !weights[3] || router.dataType != FLOAT16 || gate.dataType != FLOAT16 ||
        router.dims != std::vector<int>{256, 2048} || gate.dims != std::vector<int>{1, 2048} ||
        down.dims.size() != 2 || down.dims[0] != 2048 || down.dims[1] <= 0 || down.dims[1] % 64 ||
        up.dims != std::vector<int>{2 * down.dims[1], 2048}) return false;
    const int device = Q4CudaGetDevice();
    for (const Data *d : {&input, &router, &gate, &up, &down}) {
        if (d->dataDevice != CUDA || !d->cudaData || d->multiDeviceData || d->dataDeviceIds.size() != 1 ||
            d->dataDeviceIds.front() != device || (uintptr_t(d->cudaData) & 15)) return false;
    }
    auto layer = GetResidentLayer(weights, count, device);
    if (!layer || layer->hidden != 2048 || layer->inter != (halfShard ? 256 : 512) || layer->experts != 256) return false;
    if (!halfShard && TryEnsureResidentSoa(*layer, 8, cudaStreamPerThread)) {
        const size_t qBytes = Align16(Q8Bytes(rows, 2048));
        const size_t partialOffset = qBytes + Align16(sizeof(q4_moe_soa_sm75::MoeSoaLptGroups));
        const bool ordered = q4core::qwen4::Sm75ReductionScope::Ordered();
        const size_t soaBytes = partialOffset + (ordered ? q4_moe_soa_sm75::SlicePartialBytes(rows) : 0);
        Data hidden, gates;
        AllocateTensor(hidden, FLOAT16, {rows, down.dims[1]}, device);
        AllocateTensor(gates, FLOAT32, {rows}, device);
        AllocateTensor(ids, INT32, {rows, 8}, device);
        AllocateTensor(scores, FLOAT32, {rows, 8}, device);
        AllocateTensor(output, FLOAT32, input.dims, device);
        AllocateTensor(workspace, INT8, {int(soaBytes)}, device);
        const void *w2 = nullptr;
        if (!LaunchGgufRouterShared(input, router, up, down, gate, scale, ids, scores, hidden, gates, w2)) return false;
        const auto stream = cudaStreamPerThread;
        auto *qInput = static_cast<block_q8_1 *>(workspace.cudaData);
        auto *grp = reinterpret_cast<q4_moe_soa_sm75::MoeSoaLptGroups *>(
            static_cast<uint8_t *>(workspace.cudaData) + qBytes);
        const auto *table = static_cast<const uint8_t *const *>(layer->table);
        const auto *idxPtr = static_cast<const int32_t *>(ids.cudaData);
        const auto *scPtr = static_cast<const float *>(scores.cudaData);
        auto *outF32 = static_cast<float *>(output.cudaData);
        const kbatch_moe::SharedDown branch{static_cast<const half *>(hidden.cudaData),
            static_cast<const half *>(w2), outF32, static_cast<const float *>(gates.cudaData), down.dims[1]};
        if (down.dims[1] == 512 && rows >= 1 && rows <= 8) {
            const unsigned prepGrid = unsigned((rows > 1 ? 1 : 0) + 2 * rows + 64);
            const auto *inF32 = static_cast<const float *>(input.cudaData);
            auto prepare = [&](auto size) {
                KBatchPrepareSoaSubwarp64Kernel<decltype(size)::value><<<prepGrid, 256, 0, stream>>>(
                    inF32, qInput, table, idxPtr, grp, outF32, branch);
            };
            switch (rows) {
                case 1: prepare(std::integral_constant<int, 1>{}); break;
                case 2: prepare(std::integral_constant<int, 2>{}); break;
                case 3: prepare(std::integral_constant<int, 3>{}); break;
                case 4: prepare(std::integral_constant<int, 4>{}); break;
                case 5: prepare(std::integral_constant<int, 5>{}); break;
                case 6: prepare(std::integral_constant<int, 6>{}); break;
                case 7: prepare(std::integral_constant<int, 7>{}); break;
                case 8: prepare(std::integral_constant<int, 8>{}); break;
            }
        } else {
            static thread_local int prepDevice = -1;
            if (prepDevice != device) {
                (void)cudaFuncSetAttribute(KBatchPrepareSoaKernel<float, true>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                prepDevice = device;
            }
            const int prepGrid = ((rows > 1) ? 1 : 0) + rows * 8 + 128;
            KBatchPrepareSoaKernel<float, true><<<unsigned(prepGrid), 256, 0, stream>>>(
                static_cast<const float *>(input.cudaData), qInput, table, idxPtr, grp, outF32, nullptr, branch, rows);
        }
        return TrackGguf(q4_moe_soa_sm75::LaunchPersistentSliceMoe(
            layer->gateType, layer->downType, table, grp, idxPtr, scPtr, qInput, 0.0f,
            ordered ? reinterpret_cast<float *>(static_cast<uint8_t *>(workspace.cudaData) + partialOffset) : nullptr,
            outF32, rows, stream) &&
            cudaGetLastError() == cudaSuccess, input.dims[0], layer->gateType, layer->downType, flrt::paths::Batched);
    }
    if (rows == 1 && !halfShard) return false;
    const bool paired = gguf_cache_q8::IsIQ2(layer->gateType) && Q4CudaRuntimeArch() == 120 &&
                        IsResidentIQ(layer->downType);
    if (!paired && !kbatch_moe::IsKBatchSupported(layer->gateType, layer->downType, 2048, layer->inter,
                                                  rows > 1 && Q4CudaRuntimeArch() == 75)) return false;
    if (Q4CudaRuntimeArch() == 75 &&
        !Qwen4HasKernelImage<kbatch_moe::KBatchPrepare<float, true>, 75>()) return false;
    const size_t bytes = kbatch_moe::KBatchWorkspaceBytes(rows, 2048, layer->inter, 8, true);
    if (!bytes || bytes > INT32_MAX) return false;
    Data hidden, gates;
    AllocateTensor(hidden, FLOAT16, {rows, down.dims[1]}, device);
    AllocateTensor(gates, FLOAT32, {rows}, device);
    AllocateTensor(ids, INT32, {rows, 8}, device);
    AllocateTensor(scores, FLOAT32, {rows, 8}, device);
    AllocateTensor(output, halfShard ? FLOAT16 : FLOAT32, input.dims, device);
    AllocateTensor(shared, FLOAT32, input.dims, device);
    AllocateTensor(workspace, INT8, {int(bytes)}, device);
    const void *w2 = nullptr;
    if (!LaunchGgufRouterShared(input, router, up, down, gate, scale, ids, scores, hidden, gates, w2)) return false;
    const ResidentView view{static_cast<const uint8_t *const *>(layer->table), static_cast<const int *>(ids.cudaData),
        layer->experts, layer->gateType, layer->downType, 2048, layer->inter, workspace.cudaData, bytes};
    const kbatch_moe::SharedDown branch{static_cast<const half *>(hidden.cudaData), static_cast<const half *>(w2),
        static_cast<float *>(shared.cudaData), static_cast<const float *>(gates.cudaData), down.dims[1]};
    if (paired)
        return TrackGguf(RunResidentIQ(input, output, view, static_cast<const float *>(scores.cudaData), paired, branch.output, -1, branch), input.dims[0], layer->gateType, layer->downType, flrt::paths::Batched);
    return TrackGguf(kbatch_moe::TryRunKBatch<float>(input, output, view, static_cast<const float *>(scores.cudaData),
                                            rows, 8, true, nullptr, -1, branch), input.dims[0], layer->gateType, layer->downType, flrt::paths::Batched);
}

// The attention scratch is idle on this stream. Packed Q4_K must fit in
// existing storage or fall back without growing the decode buffer.
namespace {
class GroupedScratch {
    void *temporary = nullptr;
public:
    void *data = nullptr;
    GroupedScratch(q4core::Data &workspace, size_t bytes, int device, bool borrowOnly = false) {
        const bool capturing = Q4CudaGraphIsCapturingFast();
        if (!capturing) {
            size_t available = 0;
            auto *attention = Q4CudaTryGetFlashInferFloatWorkspace(&available);
            if (attention && available >= bytes) {
                data = attention;
                return;
            }
        }
        if (!borrowOnly) {
            q4_gguf_moe::AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
            data = workspace.cudaData;
        } else if (!capturing && !Q4CudaGraphPreparationActive()) {
            temporary = q4core::TryAllocatePrefillTemporary(device, bytes);
            const auto &pool = q4core::CurrentPrefillWorkspace();
            if (!temporary && pool && pool->Device() == device)
                temporary = q4core::AllocateCudaWorkspace(pool, bytes, false);
            data = temporary;
        }
    }
    ~GroupedScratch() { if (temporary) q4core::TryFreeCudaWorkspace(temporary); }
    GroupedScratch(const GroupedScratch &) = delete;
    GroupedScratch &operator=(const GroupedScratch &) = delete;
};
} // namespace

bool q4core::TryGgufPrefillWithShared(const Data &input, const Data &index, const Data &score,
                                      const Data &down, const Data &gate, Data &output,
                                      Data &workspace, Data **weights, int count) {
    using namespace q4_moe_soa_sm75;
    if (input.dims.size() != 2 || input.dims[0] < 256 || input.dims[1] != kDModel ||
        down.dims != input.dims || gate.dims.empty() ||
        index.dims.size() != 2 || index.dims[0] != input.dims[0] ||
        index.dims[1] != 8 || score.dims != index.dims ||
        count < 4 || count % 2 || !weights || weights[0] || weights[1] || !weights[2] ||
        Q4CudaRuntimeArch() != 75) return false;
    const int device = Q4CudaGetDevice();
    // The fused kernel walks flat arrays, so views with padded rows must fall back.
    auto local = [&](const Data &d, DataType type) {
        if (d.dataType != type || d.dataDevice != CUDA || !d.cudaData || d.multiDeviceData ||
            d.dataDeviceIds.size() != 1 || d.dataDeviceIds.front() != device ||
            d.strides.size() != d.dims.size()) return false;
        uint64_t stride = 1;
        for (size_t i = d.dims.size(); i-- > 0;) {
            if (d.strides[i] != stride) return false;
            stride *= d.dims[i];
        }
        return true;
    };
    if (!local(input, FLOAT16) || !local(down, FLOAT16) || !local(gate, FLOAT16) ||
        !local(index, INT32) || !local(score, FLOAT32) || gate.Count(0) != input.dims[0] ||
        ((uintptr_t(input.cudaData) | uintptr_t(down.cudaData)) & 15)) return false;
    auto layer = GetResidentLayer(weights, count, device);
    if (!layer || layer->hidden != kDModel ||
        (layer->inter != 256 && layer->inter != kDFf)) return false;
    const bool packed = layer->soaRepacked.load(std::memory_order_acquire);
    if (!SupportsGated(layer->gateType, layer->downType, packed)) return false;
    const size_t bytes = Q4CudaMoeGGUFGroupedWorkspaceBytes(layer->gateType, layer->downType,
        input.dims[0], kDModel, layer->inter, layer->experts, 8);
    if (!bytes || bytes > size_t(INT32_MAX)) return false;
    q4_gguf_moe::AllocateTensor(output, FLOAT16, input.dims, device);
    if (uintptr_t(output.cudaData) & 15) return false;
    GroupedScratch scratch(workspace, bytes, device, packed && layer->gateType == kTypeQ4K);
    if (!scratch.data) return false;
    return TrackGguf(RunGated(input, output, layer->table, static_cast<const int *>(index.cudaData),
        static_cast<const float *>(score.cudaData), scratch.data,
        layer->gateType, layer->downType, layer->inter, layer->experts, packed, down, gate), input.dims[0], layer->gateType, layer->downType, flrt::paths::Grouped);
}

bool q4core::TryGgufExpertsWithShared(const Data &input, const Data &index, const Data &score,
                                      const Data &shared, Data &output, Data &workspace,
                                      Data **weights, int count, int region, bool halfReduction) {
    if (count < 4 || count % 2 || !weights || weights[0] || weights[1] || !weights[2] || !weights[3] ||
        weights[2]->dataType != DATA_GGUF_FORMAT || weights[2]->dims.size() != 2 ||
        input.dims.size() != 2 || input.dims[0] <= 0 || input.dims[0] > 32 ||
        input.dims[1] != weights[2]->dims[1] || shared.Count(0) != input.Count(0) ||
        index.dims.size() != 2 || index.dims[0] != input.dims[0] || score.dims != index.dims ||
        index.dims[1] < 1 || index.dims[1] > 32) return false;
    const int device = Q4CudaGetDevice();
    auto local = [&](const Data &d, DataType type) {
        return d.dataType == type && d.dataDevice == CUDA && d.cudaData && !d.multiDeviceData &&
               d.dataDeviceIds.size() == 1 && d.dataDeviceIds.front() == device;
    };
    if (!local(input, FLOAT32) || !local(shared, FLOAT32) || !local(index, INT32) ||
        !local(score, FLOAT32) || !local(*weights[2], DATA_GGUF_FORMAT)) return false;
    auto layer = GetResidentLayer(weights, count, device);
    return layer && TrackGguf(TryResidentBatch(input, output, workspace, *layer, static_cast<const int32_t *>(index.cudaData),
        static_cast<const float *>(score.cudaData), index.dims[1], device,
        static_cast<const float *>(shared.cudaData), region, halfReduction), input.dims[0], layer->gateType, layer->downType, flrt::paths::Batched);
}

bool Q4CudaPrepareResidentGGUF(q4core::Data **table, int count, int topk) {
    auto layer = GetResidentLayer(table, count, Q4CudaGetDevice());
    if (!layer) return false;
    // Finish any optional in-place packing before a graph can record
    // canonical addresses. Other architectures use their normal layout.
    TryEnsureResidentSoa(*layer, topk, cudaStreamPerThread);
    return true;
}

bool Q4CudaMergeMOEGGUFResidentIndexed(
        const q4core::Data &input, q4core::Data &gate,
        q4core::Data &workspace, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk) {
    using q4_gguf_moe::AllocateTensor;
    if (topk <= 0 || topk > 32 || !indices || !scores ||
        input.dataDevice != q4core::CUDA || !input.cudaData || input.dims.size() != 2 || input.dims[0] <= 0 ||
        !q4_gguf_moe::IsActivationType(input.dataType) ||
        !weights || weightsBatch < 4 || weightsBatch%2 || !weights[2] || !weights[3] ||
        weights[2]->dataType != q4core::DATA_GGUF_FORMAT || weights[2]->dims.size() != 2 ||
        weights[2]->dataDevice != q4core::CUDA || weights[3]->dataDevice != q4core::CUDA) return false;
    const int device = Q4CudaGetDevice();
    if (input.dataDeviceIds != std::vector<int>{device} || input.dims[1] != weights[2]->dims[1]) return false;
    auto layer = GetResidentLayer(weights, weightsBatch, device);
    if (!layer) return false;
    if (layer->soaRepacked.load(std::memory_order_acquire)) {
        using namespace q4_moe_soa_sm75;
        const int rows = input.dims[0];
        if (rows > 32 && topk == 8 && IsSoaMoeDownType(layer->downType) &&
            (IsSoaMoeDownType(layer->gateType) ||
             (layer->gateType == kTypeIQ1M && input.dataType == q4core::FLOAT16))) {
            const size_t bytes = Q4CudaMoeGGUFGroupedWorkspaceBytes(
                layer->gateType, layer->downType, rows, layer->hidden, layer->inter, kMaxExperts, topk);
            if (bytes && bytes <= size_t(INT32_MAX)) {
                AllocateTensor(output, input.dataType, {rows, layer->hidden}, device);
                GroupedScratch scratch(workspace, bytes, device);
                if (!scratch.data) return false;
                return TrackGguf(RunGrouped(input, gate, output, layer->table, indices, scores, scratch.data,
                                  bytes, layer->gateType, layer->downType), input.dims[0], layer->gateType, layer->downType, flrt::paths::Grouped);
            }
        }
        return TrackGguf(RunSoaResidentChunks(input, output, workspace, *layer, indices, scores, topk, device), input.dims[0], layer->gateType, layer->downType, flrt::paths::Batched);
    }
    const int rows = input.dims[0];
    if (rows > 32) {
        int chunkRows = rows;
        size_t bytes = Q4CudaMoeGGUFGroupedWorkspaceBytes(
            layer->gateType, layer->downType, chunkRows, layer->hidden,
            layer->inter, layer->experts, topk);
        while ((!bytes || bytes > size_t(INT32_MAX)) && chunkRows > 64) {
            chunkRows = (chunkRows + 1) / 2;
            bytes = Q4CudaMoeGGUFGroupedWorkspaceBytes(
                layer->gateType, layer->downType, chunkRows, layer->hidden,
                layer->inter, layer->experts, topk);
        }
        if (!bytes || bytes > size_t(INT32_MAX)) return false;
        AllocateTensor(output, input.dataType, {rows, layer->hidden}, device);
        AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
        if (layer->gateType == GGML_TYPE_IQ1_M)
            AllocateTensor(gate, input.dataType, {chunkRows*topk, layer->inter}, device);
        else
            AllocateTensor(gate, input.dataType, {1, 1}, device);
        if (chunkRows == rows) {
            return TrackGguf(Q4CudaMoeGGUFGrouped(input, gate, output, layer->table,
                indices, scores, workspace.cudaData, layer->gateType,
                layer->downType, layer->hidden, layer->inter, layer->experts, topk), input.dims[0], layer->gateType, layer->downType, flrt::paths::Grouped);
        }
        const size_t elemBytes = input.dataType == q4core::FLOAT32 ? sizeof(float) : sizeof(half);
        for (int first = 0; first < rows; first += chunkRows) {
            const int count = std::min(chunkRows, rows - first);
            q4core::Data inSlice, outSlice;
            inSlice.FakeFrom(input, size_t(first) * layer->hidden * elemBytes);
            inSlice.Resize({count, layer->hidden});
            outSlice.FakeFrom(output, size_t(first) * layer->hidden * elemBytes);
            outSlice.Resize({count, layer->hidden});
            if (!Q4CudaMoeGGUFGrouped(inSlice, gate, outSlice, layer->table,
                    indices + size_t(first) * topk, scores + size_t(first) * topk,
                    workspace.cudaData, layer->gateType, layer->downType,
                    layer->hidden, layer->inter, layer->experts, topk)) return false;
        }
        return TrackGguf(true, rows, layer->gateType, layer->downType, flrt::paths::Grouped);
    }
    if (TryResidentBatch(input, output, workspace, *layer, indices, scores, topk, device))
        return TrackGguf(true, rows, layer->gateType, layer->downType, flrt::paths::Batched);
    const int routes = rows * topk;
    AllocateTensor(gate, input.dataType, {routes, layer->inter}, device);
    AllocateTensor(output, input.dataType, {rows, layer->hidden}, device);
    const size_t bytes = Q8Stages(
        layer->gateType, layer->downType, layer->hidden, layer->inter, rows)
        ? Q8WorkspaceBytes(rows, layer->hidden, layer->inter, topk) : 0;
    if (bytes) AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
    const ResidentView view{static_cast<const uint8_t *const *>(layer->table), indices,
        layer->experts, layer->gateType, layer->downType, layer->hidden, layer->inter,
        bytes ? workspace.cudaData : nullptr, bytes};
    switch (input.dataType) {
        case q4core::FLOAT32: return TrackGguf(Compute<float>(input, gate, output, view, scores, topk), input.dims[0], layer->gateType, layer->downType, flrt::paths::Indexed);
        case q4core::FLOAT16: return TrackGguf(Compute<half>(input, gate, output, view, scores, topk), input.dims[0], layer->gateType, layer->downType, flrt::paths::Indexed);
        case q4core::BFLOAT16: return TrackGguf(Compute<__nv_bfloat16>(input, gate, output, view, scores, topk), input.dims[0], layer->gateType, layer->downType, flrt::paths::Indexed);
        default: return false;
    }
}

bool Q4CudaMergeMOEV41GGUFResident(
        const q4core::Data &input, q4core::Data &gate, q4core::Data &activation,
        q4core::Data &workspace, q4core::Data &output, q4core::Data **weights,
        int weightsBatch, const q4core::Data &indices, const q4core::Data &scores,
        float sharedScale, float swigluLimit, bool compactEpRoutes) {
    using q4_gguf_moe::AllocateTensor;
    const int device = Q4CudaGetDevice();
    if (input.dataDevice != q4core::CUDA || input.dataType != q4core::BFLOAT16 ||
        input.dataDeviceIds != std::vector<int>{device} || !input.cudaData ||
        input.dims.size() != 2 || input.dims[0] <= 0 || input.dims[0] > 4096 ||
        !weights || weightsBatch < 4 || weightsBatch%2 ||
        (weights[0] && sharedScale != 0) ||
        indices.dataDevice != q4core::CUDA || indices.dataType != q4core::INT32 ||
        scores.dataDevice != q4core::CUDA || scores.dataType != q4core::FLOAT32 ||
        indices.dataDeviceIds != input.dataDeviceIds || scores.dataDeviceIds != input.dataDeviceIds ||
        indices.dims.size() != 2 || indices.dims[0] != input.dims[0] ||
        indices.dims[1] <= 0 || indices.dims[1] > 32 || scores.dims != indices.dims ||
        !indices.cudaData || !scores.cudaData || !std::isfinite(swigluLimit) || swigluLimit < 0)
        return false;
    // Validate before constructing a persistent pointer table or launching work.
    auto layer = GetResidentLayer(weights, weightsBatch, device);
    if (!layer || !Q4CudaV41GGUFSupported(layer->gateType, layer->downType)) return false;
    const int hidden = input.dims[1], inter = layer->inter;
    if (hidden <= 0 || inter <= 0 || hidden > 24576 || inter > 24576 ||
        hidden%256 || inter%256 || layer->hidden != hidden) return false;
    const int rows = input.dims[0], topk = indices.dims[1], routes = rows*topk;
    if (compactEpRoutes && (rows > 8 || topk > 16)) return false;
    size_t bytes = (size_t(rows)*(hidden/32) + size_t(routes)*(inter/32))*sizeof(block_q8_1) +
        size_t(routes)*hidden*sizeof(__nv_bfloat16);
    const size_t groupedBytes = Q4CudaV41GGUFGroupedWorkspaceBytes(layer->gateType, layer->downType,
            rows, hidden, inter, layer->experts, topk);
    // Preserve the original large-batch fallback for unsupported MMQ formats
    // or hardware; do not multiply every token with a GEMV kernel.
    if (rows > 32 && !groupedBytes) return false;
    bytes = ((bytes+255)&~size_t(255)) + groupedBytes;
    if (compactEpRoutes) bytes += (1 + 2*routes)*sizeof(int32_t);
    if (routes > 65535 || bytes > size_t(INT32_MAX)) return false;
    AllocateTensor(gate, q4core::BFLOAT16, {routes, 2*inter}, device);
    if (!compactEpRoutes) AllocateTensor(activation, q4core::BFLOAT16, {routes, inter}, device);
    AllocateTensor(workspace, q4core::INT8, {int(bytes)}, device);
    AllocateTensor(output, q4core::FLOAT32, {rows, hidden}, device);
    q4core::Q4Check(Q4CudaRunV41GGUF(input, gate, activation, workspace,
        output, layer->table, static_cast<const int32_t *>(indices.cudaData),
        static_cast<const float *>(scores.cudaData), layer->gateType, layer->downType,
        hidden, inter, layer->experts, topk, swigluLimit, compactEpRoutes), "V4.1 resident GGUF CUDA launch failed.");
    layer->MarkWarm(rows, topk);
    return true;
}

namespace v41_native_resident {
__global__ void Gate(const __nv_bfloat16 *input, const int32_t *ids, const float *scores,
        const uint8_t *const *weights, __nv_bfloat16 *activation,
        int rows, int hidden, int inter, int experts, int topk, float limit, const float *siluTable) {
    const int route = blockIdx.y, expert = ids[route];
    if (expert < 0 || expert >= experts || !weights[2 * expert]) return;
    const int column = blockIdx.x * 32 + threadIdx.x / 16;
    const uint8_t *gate = weights[2 * expert];
    const uint8_t *scale = gate + size_t(2 * inter) * (hidden / 2);
    using namespace q4core::cuda::dsv41_cache;
    const float2 pair = DotGateUp<true>(input + size_t(route / topk) * hidden,
        gate + size_t(column) * (hidden / 2), gate + size_t(column + inter) * (hidden / 2), hidden,
        scale + size_t(column) * (hidden / 32), scale + size_t(column + inter) * (hidden / 32));
    StoreGate(pair, scores[route], activation, route, inter, limit, siluTable);
}
__global__ void Down(const __nv_bfloat16 *activation, const int32_t *ids,
        const uint8_t *const *weights, float *partial, int hidden, int inter, int experts) {
    const int route = blockIdx.y, expert = ids[route];
    if (expert < 0 || expert >= experts || !weights[2 * expert + 1]) return;
    const int column = blockIdx.x * 8 + threadIdx.x / 16;
    const uint8_t *down = weights[2 * expert + 1];
    using namespace q4core::cuda::dsv41_cache;
    const float value = Dot<true>(activation + size_t(route) * inter,
        down + size_t(column) * (inter / 2), inter,
        down + size_t(hidden) * (inter / 2) + size_t(column) * (inter / 32));
    if ((threadIdx.x & 15) == 0) partial[size_t(route) * hidden + column] = BFloat(value);
}
__global__ void Reduce(const float *partial, const int32_t *ids,
        const uint8_t *const *weights, float *output, int hidden, int experts, int topk) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    __shared__ int order[16];
    if (threadIdx.x < topk) {
        const int r = threadIdx.x, id = ids[row * topk + r];
        int rank = 0;
        for (int i = 0; i < topk; ++i) {
            const int other = ids[row * topk + i];
            rank += other < id || (other == id && i < r);
        }
        order[rank] = r;
    }
    __syncthreads();
    if (col >= hidden) return;
    float sum = 0;
    for (int i = 0; i < topk; ++i) {
        const int route = row * topk + order[i], expert = ids[route];
        if (expert >= 0 && expert < experts && weights[2 * expert])
            sum = __fadd_rn(sum, partial[size_t(route) * hidden + col]);
    }
    output[size_t(row) * hidden + col] = sum;
}
}

bool Q4CudaMergeMOEV41NativeResident(
        const q4core::Data &input, q4core::Data &output, q4core::Data **weights, int weightsBatch,
        const q4core::Data &indices, const q4core::Data &scores, float swigluLimit) {
    using namespace q4core;
    using q4_gguf_moe::AllocateTensor;
    const int device = Q4CudaGetDevice();
    if (input.dataType != BFLOAT16 || input.dims.size() != 2 || input.dims[0] < 1 || input.dims[0] > 8 ||
        indices.dataType != q4core::INT32 || scores.dataType != FLOAT32 || indices.dims != scores.dims ||
        indices.dims.size() != 2 || indices.dims[0] != input.dims[0] ||
        indices.dims[1] < 1 || indices.dims[1] > 16 || !std::isfinite(swigluLimit) || swigluLimit < 0)
        return false;
    for (const Data *d : {&input, &indices, &scores})
        if (d->dataDevice != CUDA || !d->cudaData || d->multiDeviceData ||
            d->dataDeviceIds != std::vector<int>{device}) return false;
    const float *siluTable = Q4CudaBFloat16SiluTable();
    if (!siluTable) return false;
    auto layer = GetResidentLayer(weights, weightsBatch, device, true);
    if (!layer || layer->hidden != input.dims[1]) return false;
    const int rows = input.dims[0], topk = indices.dims[1], hidden = layer->hidden, inter = layer->inter;
    // Host layers reuse the operator scratch tensors after a resident
    // layer. Keep native graph scratch with its weight table and shape so
    // subsequent CPU/disk execution cannot retire captured device pointers.
    auto &owned = layer->nativeWorkspaces[{rows, topk}];
    if (!owned) {
        if (Q4CudaGraphIsCapturingFast()) return false;
        owned = std::make_unique<ResidentLayer::NativeWorkspace>();
    }
    auto &quantized = owned->quantized;
    auto &activation = owned->activation;
    auto &partial = owned->partial;
    AllocateTensor(quantized, BFLOAT16, input.dims, device);
    AllocateTensor(activation, BFLOAT16, {rows * topk, inter}, device);
    AllocateTensor(partial, FLOAT32, {rows * topk, hidden}, device);
    AllocateTensor(output, FLOAT32, input.dims, device);
    if (!Q4CudaQuantizeActivationGroup32(input, quantized)) return false;
    const auto *table = static_cast<const uint8_t *const *>(layer->table);
    const auto *ids = static_cast<const int32_t *>(indices.cudaData);
    v41_native_resident::Gate<<<dim3(inter / 32, rows * topk), 512, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(quantized.cudaData), ids, static_cast<const float *>(scores.cudaData),
        table, static_cast<__nv_bfloat16 *>(activation.cudaData), rows, hidden, inter, layer->experts, topk, swigluLimit, siluTable);
    v41_native_resident::Down<<<dim3(hidden / 8, rows * topk), 128, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(activation.cudaData), ids, table,
        static_cast<float *>(partial.cudaData), hidden, inter, layer->experts);
    v41_native_resident::Reduce<<<dim3((hidden + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(partial.cudaData), ids, table,
        static_cast<float *>(output.cudaData), hidden, layer->experts, topk);
    Q4Check(cudaGetLastError() == cudaSuccess, "V4.1 native resident launch failed");
    layer->MarkWarm(rows, topk);
    return true;
}

bool Q4CudaV41GGUFGraphReady(const q4core::Data *layerKey, int rows, int topk) {
    if (!layerKey || rows < 1 || topk < 1) return false;
    auto &registry = ResidentLayers();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto it = registry.layers.find(layerKey);
    if (it == registry.layers.end()) return false;
    auto &layer = *it->second;
    std::lock_guard<std::mutex> warmLock(layer.warmMutex);
    return layer.table && !layer.retired.load(std::memory_order_acquire) &&
        layer.warmedShapes.count({rows, topk}) != 0;
}

namespace v41_gguf_cache {
// Match GGML Q8_K/K32's signed maximum and round-to-nearest-even quants.
// K32 only changes partial-sum metadata, which these integer dot kernels
// calculate directly. The input has already crossed the FP8 block-32 boundary.
__global__ void Quantize(const __nv_bfloat16 *input, block_q8_K *output, int columns) {
    const int c = threadIdx.x;
    const float x = __bfloat162float(input[size_t(blockIdx.y) * columns + blockIdx.x * 256 + c]);
    q4core::cuda::v41_gguf::QuantizeQ8K(x,
        output[size_t(blockIdx.y) * (columns / 256) + blockIdx.x]);
}

template<bool Gate>
__device__ float Dot(const uint8_t *weight, const block_q8_K *input, int row, int columns) {
    const int lane = threadIdx.x % 32, r = row % 4, blocks = columns / 256;
    float result = 0;
    for (int b = 0; b < blocks; ++b) {
        int dot = 0, bias = 0;
        float scale, minimum;
        if constexpr (Gate) {
            const auto &w = reinterpret_cast<const block_q2_k_r4 *>(weight)[size_t(row / 4) * blocks + b];
            scale = __half2float(reinterpret_cast<const half *>(w.d)[r]);
            minimum = __half2float(reinterpret_cast<const half *>(w.d)[r + 4]);
            // Four adjacent activations share a scale. R4 stores their
            // packed weights in one aligned word; keep the integer sum
            // exact with DP4A before the original per-block FP32 FMAs.
            #pragma unroll
            for (int c = lane * 4; c < 256; c += 128) {
                const int pos = c % 32;
                const uint32_t packed = *reinterpret_cast<const uint32_t *>(
                    w.qs + 32 * (c / 32) + 4 * r + 16 * (pos / 16));
                const int q = (packed >> (2 * ((pos % 16) / 4))) & 0x03030303;
                const int s = w.scales[4 * (c / 16) + r];
                const int x = *reinterpret_cast<const int *>(input[b].qs + c);
                dot += (s & 15) * gguf_cache_q8::ggml_cuda_dp4a(q, x, 0);
                bias += (s >> 4) * gguf_cache_q8::ggml_cuda_dp4a(0x01010101, x, 0);
            }
        } else {
            const auto &w = reinterpret_cast<const block_q4_k_r4 *>(weight)[size_t(row / 4) * blocks + b];
            scale = __half2float(reinterpret_cast<const half *>(w.d)[r]);
            minimum = __half2float(reinterpret_cast<const half *>(w.d)[r + 4]);
            #pragma unroll
            for (int c = lane * 4; c < 256; c += 128) {
                const int pos = c % 32, index = 4 * (c / 32) + r;
                const int high = (w.scales_h[index % 16] >> (4 * (index / 16))) & 15;
                const int low = w.scales_l[index];
                const uint32_t packed = *reinterpret_cast<const uint32_t *>(
                    w.qs + 64 * (c / 32) + 4 * r + 32 * ((pos % 8) / 4) + 16 * (pos / 16));
                const int q = (packed >> (4 * ((pos % 16) / 8))) & 0x0f0f0f0f;
                const int x = *reinterpret_cast<const int *>(input[b].qs + c);
                dot += ((low & 15) + 16 * (high & 3)) * gguf_cache_q8::ggml_cuda_dp4a(q, x, 0);
                bias += ((low >> 4) + 16 * (high >> 2)) * gguf_cache_q8::ggml_cuda_dp4a(0x01010101, x, 0);
            }
        }
        for (int mask = 16; mask; mask >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, mask);
            bias += __shfl_down_sync(0xffffffff, bias, mask);
        }
        result = fmaf(input[b].d * scale, float(dot), result);
        result = fmaf(-input[b].d * minimum, float(bias), result);
    }
    return result;
}

__global__ void Gate(const block_q8_K *input, __nv_bfloat16 *activation,
                     Q4CudaMoeGGUFCacheView view, const float *scores, int topk, float limit) {
    const int column = blockIdx.x * 4 + threadIdx.x / 32, route = blockIdx.y;
    if (column >= view.inter) return;
    if (view.routeSlots[route] < 0) {
        if (threadIdx.x % 32 == 0) activation[size_t(route) * view.inter + column] = __float2bfloat16_rn(0);
        return;
    }
    const uint8_t *record = view.records + (view.slotOffsets ? view.slotOffsets[view.routeSlots[route]] : size_t(view.routeSlots[route]) * view.recordStride);
    input += size_t((view.routeMap ? view.routeMap[route] : route) / topk) * (view.hidden / 256);
    using q4core::cuda::dsv41_cache::BFloat;
    // NUMA preserves the cross-interleaved gate/up row pairs in R4 blocks.
    float gate = BFloat(Dot<true>(record, input, 2 * column, view.hidden));
    float up = BFloat(Dot<true>(record, input, 2 * column + 1, view.hidden));
    if (threadIdx.x % 32 == 0) {
        if (limit > 0) { gate = fminf(gate, limit); up = fmaxf(-limit, fminf(up, limit)); }
        const float value = __fmul_rn(__fmul_rn(gate / (1.f + expf(-gate)), up), scores[view.routeMap ? view.routeMap[route] : route]);
        activation[size_t(route) * view.inter + column] = __float2bfloat16_rn(value);
    }
}

__global__ void Down(const block_q8_K *activation, float *output, Q4CudaMoeGGUFCacheView view) {
    const int column = blockIdx.x * 4 + threadIdx.x / 32, route = blockIdx.y;
    if (column >= view.hidden || view.routeSlots[route] < 0) return;
    const uint8_t *weight = view.records + (view.slotOffsets ? view.slotOffsets[view.routeSlots[route]] : size_t(view.routeSlots[route]) * view.recordStride) + view.downOffset;
    const float value = Dot<false>(weight, activation + size_t(route) * (view.inter / 256), column, view.inter);
    if (threadIdx.x % 32 == 0)
        output[size_t(view.routeMap ? view.routeMap[route] : route) * view.hidden + column] = q4core::cuda::dsv41_cache::BFloat(value);
}
} // namespace v41_gguf_cache

bool Q4CudaMoeV41GGUFCacheCompute(const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view, const float *scores, int topk,
        float swigluLimit, float *perExpert) {
    if (Q4CudaV41GGUFSupported(view.gateType, view.downType))
        return Q4CudaMoeV41CanonicalGGUFCacheCompute(input, view,
            scores, topk, swigluLimit, perExpert);
    if (input.dataType != q4core::BFLOAT16 || input.dims.size() != 2 || !input.cudaData ||
        input.dims[0] < 1 || input.dims[0] > 8 || input.dims[1] != view.hidden ||
        view.hidden <= 0 || view.inter <= 0 || view.hidden % 256 || view.inter % 256 || topk < 1 || topk > 16 ||
        view.gateType != GGML_TYPE_Q2_K_R4 || view.downType != GGML_TYPE_Q4_K_R4 ||
        !scores || !perExpert || !view.workspace || !view.routeSlots || !view.records) return false;
    const int rows = input.dims[0], routes = view.routeMap ? view.routeCount : rows * topk;
    if (routes < 1 || routes > rows * topk || view.activeRouteCount) return false;
    const size_t inputBytes = Align16(size_t(rows) * (view.hidden / 256) * sizeof(block_q8_K));
    const size_t gateBytes = Align16(size_t(routes) * (view.inter / 256) * sizeof(block_q8_K));
    if (view.workspaceBytes < inputBytes + gateBytes) return false;
    auto *qInput = static_cast<block_q8_K *>(view.workspace);
    auto *qGate = reinterpret_cast<block_q8_K *>(static_cast<uint8_t *>(view.workspace) + inputBytes);
    activation.dataType = q4core::BFLOAT16;
    activation.Resize({routes, view.inter});
    activation.ToDevice(q4core::DataDevice::CUDA, input.dataDeviceIds, false);
    activation.Allocate(false);
    if (!view.q8InputPrepared) v41_gguf_cache::Quantize<<<dim3(view.hidden / 256, rows), 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(input.cudaData), qInput, view.hidden);
    v41_gguf_cache::Gate<<<dim3((view.inter + 3) / 4, routes), 128, 0, cudaStreamPerThread>>>(
        qInput, static_cast<__nv_bfloat16 *>(activation.cudaData), view, scores, topk, swigluLimit);
    if (!Q4CudaQuantizeActivationGroup32(activation, activation)) return false;
    v41_gguf_cache::Quantize<<<dim3(view.inter / 256, routes), 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(activation.cudaData), qGate, view.inter);
    v41_gguf_cache::Down<<<dim3((view.hidden + 3) / 4, routes), 128, 0, cudaStreamPerThread>>>(qGate, perExpert, view);
    return cudaGetLastError() == cudaSuccess;
}
