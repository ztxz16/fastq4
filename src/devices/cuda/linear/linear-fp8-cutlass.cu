#include "core/environment.h"
#include "devices/cuda/linear_policy.cuh"
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "core/tensor.h"
#include <thread>
#include "../low_latency/data_layout.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fp8-fused.h"
#include "cutlass-dispatch.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"

namespace q4_cuda_cutlass_fp8 {

template <typename Kernel>
struct Q4EnableSm120Family : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)
        Kernel::operator()(std::forward<Args>(args)...);
#else
        printf("This kernel only supports sm120/sm121.\n");
        asm("trap;");
#endif
#endif
    }
};

using namespace cute;

template <class T>
struct Q4CutlassIdentity {
    CUTLASS_HOST_DEVICE T operator()(T const &value) const {
        return value;
    }
};

template <class OutType>
using Q4CutlassExactResidualCallbacks =
    cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<
            cutlass::plus, OutType, OutType,
            cutlass::FloatRoundStyle::round_to_nearest>,
        cutlass::epilogue::fusion::Sm90EVT<
            cutlass::epilogue::fusion::Sm90Compute<
                Q4CutlassIdentity, OutType, float,
                cutlass::FloatRoundStyle::round_to_nearest>,
            cutlass::epilogue::fusion::Sm90AccFetch>,
        cutlass::epilogue::fusion::Sm90SrcFetch<OutType>>;

template <class OutType, int ScaleGranularityM, int ScaleGranularityN, int ScaleGranularityK,
          class MmaTileShape, class ClusterShape, class EpilogueScheduler,
          class MainloopScheduler, bool SwapAB = false, bool ExactResidual = false>
struct Q4CutlassFp8BlockwiseGemm {
    static constexpr bool swap_ab = SwapAB;
    static constexpr bool exact_residual = ExactResidual;
    using ElementAB = cutlass::float_e4m3_t;

    using ElementA = ElementAB;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutATranspose = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
    static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

    using ElementB = ElementAB;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutBTranspose = typename cutlass::layout::LayoutTranspose<LayoutB>::type;
    static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

    using ElementD = OutType;
    using LayoutD = cutlass::layout::RowMajor;
    using LayoutDTranspose = typename cutlass::layout::LayoutTranspose<LayoutD>::type;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ElementC = std::conditional_t<ExactResidual, OutType, void>;
    using LayoutC = LayoutD;
    using LayoutCTranspose = LayoutDTranspose;
    static constexpr int AlignmentC = AlignmentD;

    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementBlockScale = float;

    using ScaleConfig = std::conditional_t<
        SwapAB,
        cutlass::detail::Sm120BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN,
                                                   ScaleGranularityK, UMMA::Major::K,
                                                   UMMA::Major::MN>,
        cutlass::detail::Sm120BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN,
                                                   ScaleGranularityK, UMMA::Major::MN,
                                                   UMMA::Major::K>>;

    using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
    using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

    using ArchTag = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassTensorOp;

    static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;
    using ElementScalar = float;
    using DefaultOperation = std::conditional_t<
        ExactResidual,
        Q4CutlassExactResidualCallbacks<OutType>,
        cutlass::epilogue::fusion::LinearCombination<
            ElementD, ElementCompute, ElementC, ElementScalar, RoundStyle>>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        ArchTag, OperatorClass, MmaTileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, ElementCompute,
        ElementC, std::conditional_t<SwapAB, LayoutCTranspose, LayoutC>, AlignmentC,
        ElementD, std::conditional_t<SwapAB, LayoutDTranspose, LayoutD>, AlignmentD,
        EpilogueScheduler, DefaultOperation>::CollectiveOp;

    using CollectiveMainloop = std::conditional_t<
        SwapAB,
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass, ElementB, cute::tuple<LayoutBTranspose, LayoutSFA>,
            AlignmentB, ElementA, cute::tuple<LayoutATranspose, LayoutSFB>, AlignmentA,
            ElementAccumulator, MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            MainloopScheduler>::CollectiveOp,
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass, ElementA, cute::tuple<LayoutA, LayoutSFA>, AlignmentA,
            ElementB, cute::tuple<LayoutB, LayoutSFB>, AlignmentB, ElementAccumulator,
            MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<
                static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
            MainloopScheduler>::CollectiveOp>;

    using KernelType = Q4EnableSm120Family<cutlass::gemm::kernel::GemmUniversal<
        Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>>;

    struct GemmKernel : public KernelType {};
};

template <typename OutType, bool ExactResidual = false>
struct Q4Sm120Fp8DefaultConfig {
    using KernelSchedule = cutlass::gemm::collective::KernelScheduleAuto;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = Q4CutlassFp8BlockwiseGemm<
        OutType, 1, 128, 128, TileShape, ClusterShape, EpilogueSchedule,
        KernelSchedule, false, ExactResidual>;
};

template <typename OutType, bool ExactResidual = false>
struct Q4Sm120Fp8PingpongConfig {
    using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_64, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = Q4CutlassFp8BlockwiseGemm<
        OutType, 1, 128, 128, TileShape, ClusterShape, EpilogueSchedule,
        KernelSchedule, false, ExactResidual>;
};

template <typename OutType, bool ExactResidual, int TileRows>
struct Q4Sm120Fp8SwapABConfig {
    using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedBlockwiseCooperativeSm120;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_128, Int<TileRows>, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = Q4CutlassFp8BlockwiseGemm<
        OutType, 128, 1, 128, TileShape, ClusterShape, EpilogueSchedule,
        KernelSchedule, true, ExactResidual>;
};

struct Q4CutlassFp8Scratch {
    std::mutex mutex;
    cutlass::float_e4m3_t *input = nullptr;
    float *inputScales = nullptr;
    size_t inputElems = 0;
    size_t scaleElems = 0;
    // CUDA graphs retain the exact scratch addresses observed during capture.
    // Qwen3.5 pre-captures increasing batch sizes, so growing this buffer must
    // not free storage that an earlier graph still references.
    std::vector<cutlass::float_e4m3_t*> retiredInputs;
    std::vector<float*> retiredInputScales;
};

struct Q4CutlassFp8WeightCache {
    std::mutex mutex;
    cutlass::float_e4m3_t *weightTN = nullptr;
    float *weightScales = nullptr;
    const float *hostScales = nullptr;
    bool ownsWeightTN = false;
    size_t scaleCount = 0;
    int inFeatures = 0;
    int outFeatures = 0;
    int blockM = 0;
    int blockK = 0;
};

// Registry locks protect CPU-only map access. Never hold them across CUDA
// calls: a stream may be waiting for a TP peer that needs another cache entry.
// Entries are never erased, so their addresses remain valid after lookup.
static std::mutex g_cutlassScratchMutex;
static std::map<int, Q4CutlassFp8Scratch> g_cutlassScratchByDevice;
static std::mutex g_cutlassWeightMutex;
static std::map<std::pair<int, const void*>, Q4CutlassFp8WeightCache> g_cutlassWeightCache;

static bool Q4CutlassIsStreamCapturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaError_t state = cudaStreamIsCapturing(stream, &status);
    return state == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

static bool Q4CutlassFp8CompiledForRuntimeArch(int arch) {
    switch (arch) {
#if defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120)
    case 120:
        return true;
#endif
#if defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121)
    case 121:
        return true;
#endif
    default:
        return false;
    }
}

__device__ inline float Q4CutlassToFloat(half x) {
    return __half2float(x);
}

__device__ inline float Q4CutlassToFloat(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename T>
struct Q4CutlassInputFp8QuantTraits;

template <>
struct Q4CutlassInputFp8QuantTraits<half> {
    __device__ static inline float ToFloat(uint16_t bits) {
        return __half2float(__ushort_as_half(bits));
    }
    __device__ static inline half FromBits(uint16_t bits) {
        return __ushort_as_half(bits);
    }
};

template <>
struct Q4CutlassInputFp8QuantTraits<__nv_bfloat16> {
    __device__ static inline float ToFloat(uint16_t bits) {
        return __bfloat162float(__ushort_as_bfloat16(bits));
    }
    __device__ static inline __nv_bfloat16 FromBits(uint16_t bits) {
        return __ushort_as_bfloat16(bits);
    }
};

template <typename T>
__device__ inline void Q4CutlassLoad4AsFloat(const T *__restrict__ ptr, float (&values)[4]) {
    static_assert(sizeof(T) == 2, "FP8 input quantization expects 16-bit source elements");
    uint2 packed = *reinterpret_cast<const uint2 *>(ptr);
    values[0] = Q4CutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.x & 0xffffu));
    values[1] = Q4CutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.x >> 16));
    values[2] = Q4CutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.y & 0xffffu));
    values[3] = Q4CutlassInputFp8QuantTraits<T>::ToFloat((uint16_t)(packed.y >> 16));
}

__device__ inline uint8_t Q4CutlassFloatToFp8Byte(float v) {
    v = fminf(448.0f, fmaxf(-448.0f, v));
    return cutlass::float_e4m3_t(v).storage;
}

template <>
__device__ inline void Q4CutlassLoad4AsFloat<float>(const float *ptr, float (&values)[4]) {
    const float4 v = *reinterpret_cast<const float4 *>(ptr);
    values[0] = v.x;
    values[1] = v.y;
    values[2] = v.z;
    values[3] = v.w;
}

__device__ inline uint32_t Q4CutlassPackFp8x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    uint32_t b0 = Q4CutlassFloatToFp8Byte(v0);
    uint32_t b1 = Q4CutlassFloatToFp8Byte(v1);
    uint32_t b2 = Q4CutlassFloatToFp8Byte(v2);
    uint32_t b3 = Q4CutlassFloatToFp8Byte(v3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

template <typename T>
__global__ void Q4CutlassQuantInputFp8Kernel(
    const T *input, cutlass::float_e4m3_t *quant, float *scales,
    int rows, int cols, int scaleCols) {
    int row = blockIdx.x;
    int group = blockIdx.y;
    int base = group * 128;
    __shared__ float reduce[256];

    float maxAbs = 0.0f;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        int col = base + i;
        float v = col < cols ? Q4CutlassToFloat(input[(size_t)row * cols + col]) : 0.0f;
        maxAbs = fmaxf(maxAbs, fabsf(v));
    }
    reduce[threadIdx.x] = maxAbs;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    float scale = fmaxf(reduce[0], 1.0e-10f) * (1.0f / 448.0f);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        int col = base + i;
        if (col < cols) {
            float v = Q4CutlassToFloat(input[(size_t)row * cols + col]) / scale;
            v = fminf(448.0f, fmaxf(-448.0f, v));
            quant[(size_t)row * cols + col] = cutlass::float_e4m3_t(v);
        }
    }
    if (threadIdx.x == 0) {
        // CUTLASS blockwise SFA layout is physically K-block-major:
        // offset = k_block * rows + row.
        scales[(size_t)group * rows + row] = scale;
    }
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(256) Q4CutlassQuantInputFp8PackedWarpKernel(
    const T *__restrict__ input, cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales, int rows, int cols, int scaleCols) {
    int warpId = threadIdx.x >> 5;
    int laneId = threadIdx.x & 31;
    int task = blockIdx.x * WARPS_PER_BLOCK + warpId;
    int totalTasks = rows * scaleCols;
    if (task >= totalTasks) {
        return;
    }

    int row = task / scaleCols;
    int group = task - row * scaleCols;
    int base = group * 128;
    size_t blockOffset = (size_t)row * cols + base;

    float values[4];
    Q4CutlassLoad4AsFloat(input + blockOffset + laneId * 4, values);

    float maxAbs = fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                         fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maxAbs = fmaxf(maxAbs, __shfl_down_sync(0xffffffff, maxAbs, offset));
    }
    maxAbs = __shfl_sync(0xffffffff, maxAbs, 0);

    float scale = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
    if (laneId == 0) {
        // CUTLASS blockwise SFA layout is physically K-block-major:
        // offset = k_block * rows + row.
        scales[(size_t)group * rows + row] = scale;
    }
    float invScale = 1.0f / scale;

    uint32_t packed = Q4CutlassPackFp8x4(values[0] * invScale, values[1] * invScale,
                                             values[2] * invScale, values[3] * invScale);
    reinterpret_cast<uint32_t *>(quant + blockOffset)[laneId] = packed;
}

// Fuse Qwen3.5 GDN's exact 128-wide output RMSNorm, FP16 SiLU gate and
// blockwise FP8 activation quantization.  The reduction and FP16 rounding
// deliberately match Q4RMSNormSiluMulHalf128HeadMajorCombinedGateExactKernel
// followed by Q4CutlassQuantInputFp8PackedWarpKernel.
template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(256)
Q4CutlassGdnOutputGateQuantInputFp8Half128HeadMajorKernel(
    const half *__restrict__ headMajorInput,
    const float *__restrict__ normWeight,
    const half *__restrict__ combinedGateInput,
    cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales,
    int rows, int seqLen, int paddedSeqLen,
    int gateStride, int gateOffset, int gateHeads, float eps) {
    constexpr int channels = 128;
    int warpId = threadIdx.x >> 5;
    int laneId = threadIdx.x & 31;
    int task = blockIdx.x * WARPS_PER_BLOCK + warpId;
    int totalTasks = rows * gateHeads;
    if (task >= totalTasks) {
        return;
    }

    int row = task / gateHeads;
    int head = task - row * gateHeads;
    int batch = row / seqLen;
    int tokenInBatch = row - batch * seqLen;
    const half *input =
        headMajorInput +
        (((size_t)batch * gateHeads + head) * paddedSeqLen +
         tokenInBatch) * channels;
    const half *gate =
        combinedGateInput + (size_t)row * gateStride +
        gateOffset + head * channels;

    // Preserve the old kernel's two independent 64-value reductions and the
    // final lane-0 addition.  This is needed for bitwise-stable FP16 output.
    const half2 *input2 = reinterpret_cast<const half2 *>(input);
    float2 value0 = __half22float2(input2[laneId]);
    float2 value1 = __half22float2(input2[laneId + 32]);
    float sum0 = value0.x * value0.x + value0.y * value0.y;
    float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    float rowScale = 0.0f;
    if (laneId == 0) {
        rowScale = rsqrtf((sum0 + sum1) / channels + eps);
    }
    rowScale = __shfl_sync(0xffffffffu, rowScale, 0);

    int col = laneId * 4;
    uint2 packedInput =
        *reinterpret_cast<const uint2 *>(input + col);
    uint2 packedGate =
        *reinterpret_cast<const uint2 *>(gate + col);
    half inputValues[4] = {
        __ushort_as_half((uint16_t)(packedInput.x & 0xffffu)),
        __ushort_as_half((uint16_t)(packedInput.x >> 16)),
        __ushort_as_half((uint16_t)(packedInput.y & 0xffffu)),
        __ushort_as_half((uint16_t)(packedInput.y >> 16)),
    };
    half gateValues[4] = {
        __ushort_as_half((uint16_t)(packedGate.x & 0xffffu)),
        __ushort_as_half((uint16_t)(packedGate.x >> 16)),
        __ushort_as_half((uint16_t)(packedGate.y & 0xffffu)),
        __ushort_as_half((uint16_t)(packedGate.y >> 16)),
    };
    float values[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
#ifdef CUDA_NO_TENSOR_CORE
        float gateFloat = __half2float(gateValues[item]);
        half siluGate = __float2half(
            gateFloat / (1.0f + expf(-gateFloat)));
#else
        half siluGate = __hdiv(
            gateValues[item],
            __hadd(__float2half(1.0f), hexp(-gateValues[item])));
#endif
        half rms = __float2half_rn(
            __half2float(inputValues[item]) * rowScale *
            __ldg(normWeight + col + item));
#ifdef CUDA_NO_TENSOR_CORE
        half rounded = __float2half(
            __half2float(rms) * __half2float(siluGate));
#else
        half rounded = __hmul(rms, siluGate);
#endif
        values[item] = __half2float(rounded);
    }

    float maxAbs =
        fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
              fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maxAbs = fmaxf(
            maxAbs,
            __shfl_down_sync(0xffffffffu, maxAbs, offset));
    }
    maxAbs = __shfl_sync(0xffffffffu, maxAbs, 0);
    float scale =
        fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
    if (laneId == 0) {
        scales[(size_t)head * rows + row] = scale;
    }
    float invScale = 1.0f / scale;
    size_t blockOffset =
        (size_t)row * gateHeads * channels +
        head * channels;
    uint32_t packed = Q4CutlassPackFp8x4(
        values[0] * invScale, values[1] * invScale,
        values[2] * invScale, values[3] * invScale);
    reinterpret_cast<uint32_t *>(
        quant + blockOffset)[laneId] = packed;
}

// Fuse the exact 5120-wide RMSNorm used by Qwen3.5/3.6 with the following
// blockwise FP8 activation quantization.  The first phase deliberately
// preserves Q4RMSNormHalfVirtual1024Kernel's virtual-thread reduction
// order.  The quantization phase rounds each normalized value through FP16
// before computing the per-128 scale, matching the materialized RMSNorm
// output consumed by Q4CutlassQuantInputFp8PackedWarpKernel.  Some GDN
// projections also need that FP16 value for a second, non-FP8 projection;
// MaterializeNorm stores the same rounded value without another input pass.
template <bool MaterializeNorm>
__global__ __launch_bounds__(512)
void Q4CutlassRMSNormQuantInputFp8Half5120Kernel(
    const half *__restrict__ input, const float *__restrict__ normWeight,
    half *__restrict__ normOutput,
    cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales, int rows, float eps) {
    constexpr int kChannels = 5120;
    constexpr int kScaleCols = kChannels / 128;
    constexpr int kPhysicalThreads = 512;
    constexpr int kVirtualThreads = 1024;
    constexpr int kPhysicalWarps = kPhysicalThreads / 32;
    __shared__ float warpSums[kVirtualThreads / 32];
    __shared__ float rowScaleShared;

    int row = blockIdx.x;
    input += (size_t)row * kChannels;
    quant += (size_t)row * kChannels;
    if constexpr (MaterializeNorm) {
        normOutput += (size_t)row * kChannels;
    }
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    constexpr int kHalf2Channels = kChannels / 2;
    const half2 *input2 = reinterpret_cast<const half2 *>(input);

    float sum0 = 0.0f;
    for (int i = tid; i < kHalf2Channels; i += kVirtualThreads) {
        float2 value = __half22float2(input2[i]);
        sum0 += value.x * value.x + value.y * value.y;
    }
    float sum1 = 0.0f;
    for (int i = tid + kPhysicalThreads;
         i < kHalf2Channels; i += kVirtualThreads) {
        float2 value = __half22float2(input2[i]);
        sum1 += value.x * value.x + value.y * value.y;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    if (lane == 0) {
        warpSums[warp] = sum0;
        warpSums[warp + kPhysicalWarps] = sum1;
    }
    __syncthreads();

    if (warp == 0) {
        float value = warpSums[lane];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) {
            rowScaleShared = rsqrtf(value / kChannels + eps);
        }
    }
    __syncthreads();

    float rowScale = rowScaleShared;
    for (int group = warp; group < kScaleCols;
         group += kPhysicalWarps) {
        int col = group * 128 + lane * 4;
        uint2 packedInput =
            *reinterpret_cast<const uint2 *>(input + col);
        half inputValues[4] = {
            __ushort_as_half((uint16_t)(packedInput.x & 0xffffu)),
            __ushort_as_half((uint16_t)(packedInput.x >> 16)),
            __ushort_as_half((uint16_t)(packedInput.y & 0xffffu)),
            __ushort_as_half((uint16_t)(packedInput.y >> 16)),
        };
        half roundedValues[4];
        float values[4];
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            roundedValues[item] = __float2half_rn(
                __half2float(inputValues[item]) * rowScale *
                __ldg(normWeight + col + item));
            values[item] = __half2float(roundedValues[item]);
        }
        if constexpr (MaterializeNorm) {
            uint2 packedNorm;
            packedNorm.x =
                (uint32_t)__half_as_ushort(roundedValues[0]) |
                ((uint32_t)__half_as_ushort(roundedValues[1]) << 16);
            packedNorm.y =
                (uint32_t)__half_as_ushort(roundedValues[2]) |
                ((uint32_t)__half_as_ushort(roundedValues[3]) << 16);
            *reinterpret_cast<uint2 *>(normOutput + col) = packedNorm;
        }

        float maxAbs =
            fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                  fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            maxAbs = fmaxf(
                maxAbs,
                __shfl_down_sync(0xffffffffu, maxAbs, offset));
        }
        maxAbs = __shfl_sync(0xffffffffu, maxAbs, 0);
        float scale =
            fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
        if (lane == 0) {
            scales[(size_t)group * rows + row] = scale;
        }
        float invScale = 1.0f / scale;
        uint32_t packed = Q4CutlassPackFp8x4(
            values[0] * invScale, values[1] * invScale,
            values[2] * invScale, values[3] * invScale);
        reinterpret_cast<uint32_t *>(quant + group * 128)[lane] =
            packed;
    }
}

__device__ inline float Q4CutlassRoundedSwiglu(half gate, half up) {
#ifdef CUDA_NO_TENSOR_CORE
    float x = __half2float(gate);
    float y = __half2float(up);
    half rounded = __float2half((x / (1.0 + expf(-x))) * y);
#else
    half rounded = __hmul(__hdiv(gate, __hadd(__float2half(1.0), hexp(-gate))), up);
#endif
    return __half2float(rounded);
}

__device__ inline float Q4CutlassRoundedSwiglu(__nv_bfloat16 gate, __nv_bfloat16 up) {
    float x = __bfloat162float(gate);
    float y = __bfloat162float(up);
    __nv_bfloat16 rounded = __float2bfloat16((x / (1.0f + expf(-x))) * y);
    return __bfloat162float(rounded);
}

template <typename T>
__device__ inline void Q4CutlassLoad4RoundedSwiglu(
    const T *__restrict__ gatePtr, const T *__restrict__ upPtr, float (&values)[4]) {
    uint2 gatePacked = *reinterpret_cast<const uint2 *>(gatePtr);
    uint2 upPacked = *reinterpret_cast<const uint2 *>(upPtr);
    values[0] = Q4CutlassRoundedSwiglu(
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.x & 0xffffu)),
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.x & 0xffffu)));
    values[1] = Q4CutlassRoundedSwiglu(
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.x >> 16)),
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.x >> 16)));
    values[2] = Q4CutlassRoundedSwiglu(
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.y & 0xffffu)),
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.y & 0xffffu)));
    values[3] = Q4CutlassRoundedSwiglu(
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(gatePacked.y >> 16)),
        Q4CutlassInputFp8QuantTraits<T>::FromBits((uint16_t)(upPacked.y >> 16)));
}

template <typename T, int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(256) Q4CutlassSwigluQuantInputFp8PackedWarpKernel(
    const T *__restrict__ gateup, cutlass::float_e4m3_t *__restrict__ quant,
    float *__restrict__ scales, int rows, int cols, int gateupStride, int scaleCols) {
    int warpId = threadIdx.x >> 5;
    int laneId = threadIdx.x & 31;
    int task = blockIdx.x * WARPS_PER_BLOCK + warpId;
    int totalTasks = rows * scaleCols;
    if (task >= totalTasks) {
        return;
    }

    int row = task / scaleCols;
    int group = task - row * scaleCols;
    int base = group * 128;
    size_t gateOffset = (size_t)row * gateupStride + base + laneId * 4;
    size_t blockOffset = (size_t)row * cols + base;

    float values[4];
    Q4CutlassLoad4RoundedSwiglu(gateup + gateOffset, gateup + gateOffset + cols, values);

    float maxAbs = fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])),
                         fmaxf(fabsf(values[2]), fabsf(values[3])));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maxAbs = fmaxf(maxAbs, __shfl_down_sync(0xffffffff, maxAbs, offset));
    }
    maxAbs = __shfl_sync(0xffffffff, maxAbs, 0);

    float scale = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
    if (laneId == 0) {
        scales[(size_t)group * rows + row] = scale;
    }
    float invScale = 1.0f / scale;

    uint32_t packed = Q4CutlassPackFp8x4(values[0] * invScale, values[1] * invScale,
                                             values[2] * invScale, values[3] * invScale);
    reinterpret_cast<uint32_t *>(quant + blockOffset)[laneId] = packed;
}

static bool Q4CutlassUseWarpQuant() {
    static const bool enabled = []() {
        const char *env = ::q4core::Environment("FASTQ4_CUDA_CUTLASS_LINEAR_FP8_WARP_QUANT");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0 &&
               std::strcmp(env, "no") != 0 && std::strcmp(env, "NO") != 0;
    }();
    return enabled;
}

static bool Q4CutlassUseFusedSwigluQuant() {
    static const bool enabled = []() {
        const char *env = ::q4core::Environment("FASTQ4_CUDA_CUTLASS_LINEAR_FP8_SWIGLU_QUANT");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0 &&
               std::strcmp(env, "no") != 0 && std::strcmp(env, "NO") != 0;
    }();
    return enabled;
}

static int Q4CutlassEnvInt(const char *name, int fallback) {
    const char *v = ::q4core::Environment(name);
    if (v == nullptr || v[0] == '\0') {
        return fallback;
    }
    char *end = nullptr;
    long value = std::strtol(v, &end, 10);
    if (end == v || value <= 0 || value > 4096) {
        return fallback;
    }
    return (int)value;
}

template <typename T>
__global__ void Q4CutlassAddFloatBiasKernel(T *output, const float *bias, int rows, int cols) {
    size_t total = (size_t)rows * cols;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)blockDim.x * gridDim.x) {
        int col = idx % cols;
        float v = Q4CutlassToFloat(output[idx]) + bias[col];
        output[idx] = T(v);
    }
}

static bool Q4CutlassEnsureScratch(
    int rows, int cols, cudaStream_t stream, Q4CutlassFp8Scratch *&scratch) {
    int scaleCols = (cols + 127) / 128;
    size_t inputElems = (size_t)rows * cols;
    size_t scaleElems = (size_t)rows * scaleCols;
    int device = Q4CudaGetDevice();
    Q4CutlassFp8Scratch *entry = nullptr;
    {
        std::lock_guard<std::mutex> guard(g_cutlassScratchMutex);
        entry = &g_cutlassScratchByDevice[device];
    }
    std::lock_guard<std::mutex> guard(entry->mutex);
    auto &deviceScratch = *entry;
    if (Q4CutlassIsStreamCapturing(stream) &&
        (deviceScratch.inputElems < inputElems || deviceScratch.scaleElems < scaleElems)) {
        return false;
    }
    if (deviceScratch.inputElems < inputElems) {
        cutlass::float_e4m3_t *newInput =
            (cutlass::float_e4m3_t*)Q4CudaMalloc(inputElems);
        if (newInput == nullptr) {
            return false;
        }
        if (deviceScratch.input != nullptr) {
            deviceScratch.retiredInputs.push_back(deviceScratch.input);
        }
        deviceScratch.input = newInput;
        deviceScratch.inputElems = inputElems;
    }
    if (deviceScratch.scaleElems < scaleElems) {
        float *newInputScales =
            (float*)Q4CudaMalloc(scaleElems * sizeof(float));
        if (newInputScales == nullptr) {
            return false;
        }
        if (deviceScratch.inputScales != nullptr) {
            deviceScratch.retiredInputScales.push_back(deviceScratch.inputScales);
        }
        deviceScratch.inputScales = newInputScales;
        deviceScratch.scaleElems = scaleElems;
    }
    scratch = &deviceScratch;
    return scratch->input != nullptr && scratch->inputScales != nullptr;
}

static bool Q4CutlassEnsureWeightCache(
    q4core::Data &weight, int inFeatures, int outFeatures,
    cudaStream_t stream, Q4CutlassFp8WeightCache *&cache) {
    // FP8 Marlin warmup repacks cudaData in place. CUTLASS aliases cudaData
    // as row-major FP8, so accepting that layout silently produces bad logits.
    if (Q4CudaHasFp8MarlinLayout(weight)) {
        return false;
    }
    const void *key = weight.cudaData;
    if (key == nullptr || weight.scales.empty() || weight.blockM != 128 || weight.blockK != 128) {
        return false;
    }
    int device = Q4CudaGetDevice();
    Q4CutlassFp8WeightCache *entryPtr = nullptr;
    {
        std::lock_guard<std::mutex> guard(g_cutlassWeightMutex);
        entryPtr = &g_cutlassWeightCache[std::make_pair(device, key)];
    }
    std::lock_guard<std::mutex> guard(entryPtr->mutex);
    auto &entry = *entryPtr;
    if (entry.weightTN != nullptr &&
        entry.inFeatures == inFeatures && entry.outFeatures == outFeatures &&
        entry.blockM == weight.blockM && entry.blockK == weight.blockK &&
        entry.hostScales == weight.scales.data() && entry.scaleCount == weight.scales.size()) {
        cache = &entry;
        return true;
    }
    if (Q4CutlassIsStreamCapturing(stream)) {
        return false;
    }
    if (entry.weightTN != nullptr && entry.ownsWeightTN) {
        Q4CudaFree(entry.weightTN);
    }
    entry.weightTN = nullptr;
    entry.ownsWeightTN = false;
    if (entry.weightScales != nullptr) {
        Q4CudaFree(entry.weightScales);
        entry.weightScales = nullptr;
    }

    size_t scaleBytes = weight.scales.size() * sizeof(float);
    // CUTLASS consumes fastq4's native packed [out][in] FP8 bytes directly.
    // Keep an alias here; allocating another weightTN copy doubles FP8 weight VRAM.
    entry.weightTN = (cutlass::float_e4m3_t*)weight.cudaData;
    entry.ownsWeightTN = false;
    entry.weightScales = (float*)Q4CudaMalloc(scaleBytes);
    if (entry.weightTN == nullptr || entry.weightScales == nullptr) {
        return false;
    }
    // CUTLASS SFB layout for B scales matches fastq4's native
    // [out_block][in_block] row-major order.
    cudaError_t state = cudaMemcpyAsync(entry.weightScales, weight.scales.data(), scaleBytes,
                                        cudaMemcpyHostToDevice, stream);
    if (state != cudaSuccess) {
        return false;
    }
    state = cudaStreamSynchronize(stream);
    if (state != cudaSuccess) {
        return false;
    }
    entry.inFeatures = inFeatures;
    entry.outFeatures = outFeatures;
    entry.blockM = weight.blockM;
    entry.blockK = weight.blockK;
    entry.hostScales = weight.scales.data();
    entry.scaleCount = weight.scales.size();
    cache = &entry;
    return true;
}

// One CTA per 16 output columns. Each warp computes two K blocks and
// the first warp combines them in the same order as the CUTLASS GEMM.
constexpr int kDownWarps = 24;
__global__ void Q4Fp8Down8x2048(
        const uint8_t *__restrict__ x, const uint8_t *__restrict__ w,
        const float *__restrict__ sx, const float *__restrict__ sw,
        __nv_bfloat16 *__restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int K = 6144, N = 2048, groups = K / 128;
    const int lane = threadIdx.x & 31, quad = lane & 3, row = lane / 4;
    const int col = 16 * blockIdx.x;
    __shared__ float4 partial[groups][32];
    __shared__ float2 scales[groups][4];
#pragma unroll
    for (int g = threadIdx.x / 32; g < groups; g += kDownWarps) {
        const int k = 128 * g + 4 * quad;
        auto load = [&](const uint8_t *p, int i, int offset) {
            return *reinterpret_cast<const uint32_t *>(p + i * K + k + offset);
        };
        float4 d = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 128; j += 32) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                : "r"(load(w, col + row, j)), "r"(load(w, col + row + 8, j)),
                  "r"(load(w, col + row, j + 16)), "r"(load(w, col + row + 8, j + 16)),
                  "r"(load(x, row, j)), "r"(load(x, row, j + 16)));
        }
        partial[g][lane] = d;
        if (lane < 4) {
            const float2 t = reinterpret_cast<const float2 *>(sx)[g * 4 + lane];
            const float v = sw[(col / 128) * groups + g];
            scales[g][lane] = make_float2(t.x * v, t.y * v);
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float4 v = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int g = 0; g < groups; ++g) {
            const auto d = partial[g][lane];
            const auto s = scales[g][quad];
            v.x = fmaf(d.x, s.x, v.x); v.y = fmaf(d.y, s.y, v.y);
            v.z = fmaf(d.z, s.x, v.z); v.w = fmaf(d.w, s.y, v.w);
        }
        out += (quad * 2) * N + col + row;
        out[0] = __float2bfloat16_rn(v.x);
        out[N] = __float2bfloat16_rn(v.y);
        out[8] = __float2bfloat16_rn(v.z);
        out[N + 8] = __float2bfloat16_rn(v.w);
    }
#endif
}

template <typename Gemm>
static bool Q4RunCutlassFp8Blockwise(
    cutlass::float_e4m3_t *input, cutlass::float_e4m3_t *weightTN,
    float *inputScales, float *weightScales, typename Gemm::ElementD *output,
    int batch, int outFeatures, int inFeatures, cudaStream_t stream) {
    static constexpr bool swapAB = Gemm::swap_ab;
    using GemmKernel = typename Gemm::GemmKernel;
    using StrideA = typename GemmKernel::StrideA;
    using StrideB = typename GemmKernel::StrideB;
    using StrideC = typename GemmKernel::StrideC;
    using StrideD = typename GemmKernel::StrideD;
    using LayoutSFA = typename Gemm::LayoutSFA;
    using LayoutSFB = typename Gemm::LayoutSFB;
    using ScaleConfig = typename Gemm::ScaleConfig;

    StrideA aStride = cutlass::make_cute_packed_stride(
        StrideA{}, cute::make_shape(batch, inFeatures, 1));
    StrideB bStride = cutlass::make_cute_packed_stride(
        StrideB{}, cute::make_shape(outFeatures, inFeatures, 1));
    StrideC cStride = cutlass::make_cute_packed_stride(
        StrideC{}, swapAB ? cute::make_shape(outFeatures, batch, 1)
                          : cute::make_shape(batch, outFeatures, 1));
    StrideD dStride = cutlass::make_cute_packed_stride(
        StrideD{}, swapAB ? cute::make_shape(outFeatures, batch, 1)
                          : cute::make_shape(batch, outFeatures, 1));

    LayoutSFA layoutSFA = swapAB
        ? ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(outFeatures, batch, inFeatures, 1))
        : ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(batch, outFeatures, inFeatures, 1));
    LayoutSFB layoutSFB = swapAB
        ? ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(outFeatures, batch, inFeatures, 1))
        : ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(batch, outFeatures, inFeatures, 1));

    typename GemmKernel::MainloopArguments mainloopArgs{};
    mainloopArgs.layout_SFA = layoutSFA;
    mainloopArgs.layout_SFB = layoutSFB;
    if constexpr (swapAB) {
        mainloopArgs.ptr_A = weightTN;
        mainloopArgs.dA = bStride;
        mainloopArgs.ptr_B = input;
        mainloopArgs.dB = aStride;
        mainloopArgs.ptr_SFA = weightScales;
        mainloopArgs.ptr_SFB = inputScales;
    } else {
        mainloopArgs.ptr_A = input;
        mainloopArgs.dA = aStride;
        mainloopArgs.ptr_B = weightTN;
        mainloopArgs.dB = bStride;
        mainloopArgs.ptr_SFA = inputScales;
        mainloopArgs.ptr_SFB = weightScales;
    }

    auto problemShape = swapAB ? cute::make_shape(outFeatures, batch, inFeatures, 1)
                               : cute::make_shape(batch, outFeatures, inFeatures, 1);
    typename GemmKernel::EpilogueArguments epilogueArgs{{}, output, cStride, output, dStride};
    cutlass::KernelHardwareInfo hwInfo;
    const int device = Q4CudaGetDevice();
    hwInfo.device_id = device;
    static int sCachedSmCount[64] = {};
    int smCount = (device >= 0 && device < 64) ? sCachedSmCount[device] : 0;
    if (smCount <= 0) {
        smCount = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
        if (device >= 0 && device < 64 && smCount > 0) sCachedSmCount[device] = smCount;
    }
    hwInfo.sm_count = smCount;

    typename GemmKernel::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        problemShape,
        mainloopArgs,
        epilogueArgs,
        hwInfo};

    using GemmOp = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    GemmOp gemm;
    cutlass::Status status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        return false;
    }
    size_t workspaceBytes = GemmOp::get_workspace_size(args);
    void *workspace = nullptr;
    if (workspaceBytes > 0) {
        if (Q4CutlassIsStreamCapturing(stream)) {
            return false;
        }
        workspace = Q4CudaMalloc(workspaceBytes);
        if (workspace == nullptr) {
            return false;
        }
    }
    status = gemm.run(args, workspace, stream);
    if (workspace != nullptr) {
        Q4CudaFree(workspace);
    }
    return status == cutlass::Status::kSuccess;
}

template <bool ExactResidual = false, typename OutType>
static bool Q4DispatchCutlassFp8Blockwise(
    cutlass::float_e4m3_t *input, cutlass::float_e4m3_t *weightTN,
    float *inputScales, float *weightScales, OutType *output,
    int batch, int outFeatures, int inFeatures, cudaStream_t stream) {
    // The SM120 ping-pong blockwise kernel can produce run-to-run differences
    // for Qwen3.5's wide projections (for example a 92-token prefill), which
    // is enough to change greedy decoding. Use the deterministic SwapAB path.
    if (batch <= 256) {
        // Wide projections can fill the device with fewer CTAs and reuse each
        // weight tile across more rows. Keep narrow and short GEMMs on 32 rows.
        if (batch >= 192 && outFeatures >= 4096 && inFeatures >= 4096) {
            using Gemm = typename Q4Sm120Fp8SwapABConfig<OutType, ExactResidual, 64>::Gemm;
            return Q4RunCutlassFp8Blockwise<Gemm>(
                input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
        }
        if (batch >= 2048 && outFeatures == 4096 && inFeatures == 2048) {
        using SwGemm = typename Q4Sm120Fp8SwapABConfig<OutType, ExactResidual, 64>::Gemm;
        return Q4RunCutlassFp8Blockwise<SwGemm>(
            input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
    }
    using Gemm =
            typename Q4Sm120Fp8SwapABConfig<OutType, ExactResidual, 32>::Gemm;
        return Q4RunCutlassFp8Blockwise<Gemm>(
            input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
    }
    using Gemm =
        typename Q4Sm120Fp8DefaultConfig<OutType, ExactResidual>::Gemm;
    return Q4RunCutlassFp8Blockwise<Gemm>(
        input, weightTN, inputScales, weightScales, output, batch, outFeatures, inFeatures, stream);
}

} // namespace q4_cuda_cutlass_fp8

#endif

// The verifier and HC carry FP32 residuals. Quantize directly from them and
// store the FP32 accumulator, including when replaying with graph-owned scratch.
bool q4core::qwen4::TryBlockFp8Projection(const Data &input, Data &weight, Data &output, bool fullDraftHead) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;
    if (input.dataType != FLOAT32 || input.dims.empty() || weight.dataType != FP8_E4M3 ||
        weight.dims.size() != 2 || weight.blockM != 128 || weight.blockK != 128) return false;
    const int width = weight.dims[1], columns = weight.dims[0];
    if (width <= 0 || columns <= 0 || width % 128 || columns % 128 || input.dims.back() != width ||
        weight.scales.size() != size_t(columns / 128) * (width / 128)) return false;
    const int device = Q4CudaGetDevice();
    if (!cuda::low_latency::DenseData(input, device) || !cuda::low_latency::DenseData(weight, device) ||
        cuda::low_latency::DataOverlap(output, input) || cuda::low_latency::DataOverlap(output, weight) ||
        !Q4CutlassFp8CompiledForRuntimeArch(Q4CudaRuntimeArch())) return false;
    const auto rowCount = input.Count(0) / width;
    if (!rowCount || rowCount > INT_MAX / (width / 128)) return false;
    // A full draft vocabulary fills the GPU along its output axis even with two
    // requests. Reuse the weight tiles across rows; a single row favors GEMV.
    if (!(fullDraftHead ? CudaCutlassFp8Allowed(int(rowCount), 2) : CudaCutlassFp8Allowed(int(rowCount))))
        return false;
    const int rows = int(rowCount), blocks = rows * (width / 128);
    cudaStream_t stream = cudaStreamPerThread;
    if (Q4CudaHasFp8MarlinLayout(weight)) return false;
    auto *weightScales = Q4CudaBlockFp8Scales(weight);
    if (!weightScales) return false;
    void *scratch = nullptr;
    if (Q4CudaTryMalloc(&scratch, size_t(rows) * width + size_t(blocks) * sizeof(float)) !=
        FASTQ4_CUDA_TRY_MALLOC_SUCCESS || !scratch) return false;
    std::unique_ptr<void, decltype(&Q4CudaFree)> lease(scratch, Q4CudaFree);
    auto *packed = static_cast<cutlass::float_e4m3_t *>(scratch);
    auto *scales = reinterpret_cast<float *>(packed + size_t(rows) * width);
    auto shape = input.dims;
    shape.back() = columns;
    if (!PrepareOutput(output, FLOAT32, shape, device)) return false;
    constexpr int warps = 8;
    Q4CutlassQuantInputFp8PackedWarpKernel<float, warps><<<1 + (blocks - 1) / warps, 256, 0, stream>>>(
        static_cast<const float *>(input.cudaData), packed, scales, rows, width, width / 128);
    checkCudaErrors("block FP8 projection activation quantization", cudaGetLastError());
    return Q4DispatchCutlassFp8Blockwise(packed, static_cast<cutlass::float_e4m3_t *>(weight.cudaData),
        scales, weightScales,
        static_cast<float *>(output.cudaData), rows, columns, width, stream);
#else
    return false;
#endif
}

static bool Q4CudaCutlassLinearFP8E4M3Block128Impl(
    const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k, bool exactResidual, q4core::Data *second = nullptr) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;

    if (n <= 0 || m <= 0 || k <= 0 || (m % 128) != 0 || (k % 128) != 0 ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        weight.dataType != q4core::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 || weight.scales.empty() ||
        output.dataType != input.dataType ||
        (input.dataType != q4core::DataType::FLOAT16 &&
         input.dataType != q4core::DataType::BFLOAT16) ||
        (exactResidual && (input.dataType != q4core::DataType::FLOAT16 || !bias.dims.empty() ||
                           output.dataDevice != q4core::DataDevice::CUDA || output.cudaData == nullptr ||
                           output.Count(0) != (uint64_t)n * k)) ||
        (bias.dims.size() > 0 && bias.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }
    int arch = Q4CudaRuntimeArch();
    if (!Q4CutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    Q4CutlassFp8Scratch *scratch = nullptr;
    Q4CutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!Q4CutlassEnsureScratch(n, m, stream, scratch) ||
        !Q4CutlassEnsureWeightCache(weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = Q4CudaPrepareInput(input);
    void *outputData = Q4CudaPrepareOutput(output);
    if (inputData == nullptr || outputData == nullptr) {
        Q4CudaFinishInput(input, inputData);
        Q4CudaFinishOutput(output, outputData);
        return false;
    }

    int scaleCols = (m + 127) / 128;
    if (Q4CutlassUseWarpQuant() && (m % 128) == 0) {
        constexpr int warpQuantWarps = 8;
        int tasks = n * scaleCols;
        dim3 grid((tasks + warpQuantWarps - 1) / warpQuantWarps);
        if (input.dataType == q4core::DataType::FLOAT16) {
            Q4CutlassQuantInputFp8PackedWarpKernel<half, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                (const half*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            Q4CutlassQuantInputFp8PackedWarpKernel<__nv_bfloat16, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                (const __nv_bfloat16*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    } else {
        dim3 grid(n, scaleCols);
        if (input.dataType == q4core::DataType::FLOAT16) {
            Q4CutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                (const half*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            Q4CutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                (const __nv_bfloat16*)inputData, scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        Q4CudaFinishInput(input, inputData);
        Q4CudaFinishOutput(output, outputData);
        return false;
    }

    bool ok = false;
    if (input.dataType == q4core::DataType::FLOAT16) {
        if (exactResidual) {
            ok = Q4DispatchCutlassFp8Blockwise<true>(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        } else {
            ok = Q4DispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        }
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            Q4CutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (half*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    } else {
        const int width = second ? output.dims.back() : k;
        if (arch == 120 && n == 8 && m == 6144 && k == 2048 && !second &&
            (reinterpret_cast<uintptr_t>(cache->weightTN) & 3) == 0) {
            Q4Fp8Down8x2048<<<k / 16, kDownWarps * 32, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(scratch->input),
                reinterpret_cast<const uint8_t *>(cache->weightTN),
                scratch->inputScales, cache->weightScales, static_cast<__nv_bfloat16 *>(outputData));
            ok = cudaGetLastError() == cudaSuccess;
        } else {
            ok = Q4DispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::bfloat16_t*)outputData, n, width, m, stream);
        }
        if (ok && second) {
            // The joined weight and its scale plane have the same row-block boundary.
            ok = Q4DispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN + size_t(width) * m, scratch->inputScales,
                cache->weightScales + size_t(width / 128) * (m / 128),
                static_cast<cutlass::bfloat16_t *>(second->cudaData), n, k - width, m, stream);
        }
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            Q4CutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (__nv_bfloat16*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    }

    Q4CudaFinishInput(input, inputData);
    Q4CudaFinishOutput(output, outputData);
    return ok;
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    (void)exactResidual;
    return false;
#endif
}

bool Q4CudaCutlassLinearFP8E4M3Block128(
    const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    return Q4CudaCutlassLinearFP8E4M3Block128Impl(
        input, weight, bias, output, n, m, k, false);
}

bool Q4CudaCutlassCanLinearFP8E4M3Block128(
    const q4core::Data &weight, q4core::DataType actType, int n, int m, int k) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;
    if (!q4core::CudaCutlassFp8Allowed(n) || m <= 0 || k <= 0 || (m % 128) != 0 || (k % 128) != 0) return false;
    if (actType != q4core::DataType::FLOAT16 && actType != q4core::DataType::BFLOAT16) return false;
    if (weight.dataDevice != q4core::DataDevice::CUDA || weight.cudaData == nullptr ||
        weight.dataType != q4core::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 || weight.scales.empty() ||
        Q4CudaHasFp8MarlinLayout(weight)) return false;
    const int arch = Q4CudaRuntimeArch();
    return Q4CutlassFp8CompiledForRuntimeArch(arch);
#else
    (void)weight; (void)actType; (void)n; (void)m; (void)k;
    return false;
#endif
}

bool Q4CudaCutlassAcquireFp8InputScratch(int rows, int cols, void **quantOut, float **scalesOut) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;
    if (!quantOut || !scalesOut || rows <= 0 || cols <= 0 || (cols % 128) != 0) return false;
    const int arch = Q4CudaRuntimeArch();
    if (!Q4CutlassFp8CompiledForRuntimeArch(arch) || !Q4CutlassUseWarpQuant()) return false;
    Q4CutlassFp8Scratch *scratch = nullptr;
    if (!Q4CutlassEnsureScratch(rows, cols, 0, scratch)) return false;
    *quantOut = scratch->input;
    *scalesOut = scratch->inputScales;
    return true;
#else
    (void)rows; (void)cols; (void)quantOut; (void)scalesOut;
    return false;
#endif
}

bool Q4CudaCutlassLinearFP8E4M3Block128FromPreQuant(
    const void *quantInput, const float *inputScales, q4core::Data &weight,
    q4core::Data &output, int n, int m, int k) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;
    if (!quantInput || !inputScales || !Q4CudaCutlassCanLinearFP8E4M3Block128(weight, output.dataType, n, m, k) ||
        output.dataDevice != q4core::DataDevice::CUDA || output.cudaData == nullptr) return false;
    Q4CutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!Q4CutlassEnsureWeightCache(weight, m, k, stream, cache)) return false;
    void *outputData = Q4CudaPrepareOutput(output);
    if (!outputData) return false;
    bool ok = false;
    if (output.dataType == q4core::DataType::FLOAT16) {
        ok = Q4DispatchCutlassFp8Blockwise(
            const_cast<cutlass::float_e4m3_t *>(static_cast<const cutlass::float_e4m3_t *>(quantInput)),
            cache->weightTN, const_cast<float *>(inputScales), cache->weightScales,
            static_cast<cutlass::half_t *>(outputData), n, k, m, stream);
    } else {
        ok = Q4DispatchCutlassFp8Blockwise(
            const_cast<cutlass::float_e4m3_t *>(static_cast<const cutlass::float_e4m3_t *>(quantInput)),
            cache->weightTN, const_cast<float *>(inputScales), cache->weightScales,
            static_cast<cutlass::bfloat16_t *>(outputData), n, k, m, stream);
    }
    Q4CudaFinishOutput(output, outputData);
    return ok;
#else
    (void)quantInput; (void)inputScales; (void)weight; (void)output; (void)n; (void)m; (void)k;
    return false;
#endif
}

bool Q4CudaCutlassLinearFP8E4M3Block128Multi(
    const q4core::Data &input, q4core::Data *const *weights, q4core::Data *const *outputs, int count,
    const std::function<void()> &afterQuantize, const std::function<void(int)> &afterEach) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;
    if (count < 2 || count > 8 || !weights || !outputs || input.dataDevice != q4core::DataDevice::CUDA ||
        input.cudaData == nullptr || input.dims.empty() ||
        (input.dataType != q4core::DataType::FLOAT16 && input.dataType != q4core::DataType::BFLOAT16)) {
        return false;
    }
    const int m = input.dims.back();
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > INT_MAX) return false;
    const int n = static_cast<int>(n64);
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i] || weights[i]->dims.size() != 2 || weights[i]->dims[1] != m ||
            outputs[i]->dataType != input.dataType || outputs[i]->dataDevice != q4core::DataDevice::CUDA ||
            outputs[i]->cudaData == nullptr) return false;
        if (!Q4CudaCutlassCanLinearFP8E4M3Block128(*weights[i], input.dataType, n, m, weights[i]->dims[0]))
            return false;
    }

    Q4CutlassFp8Scratch *scratch = nullptr;
    Q4CutlassFp8WeightCache *caches[8] = {};
    cudaStream_t stream = 0;
    if (!Q4CutlassEnsureScratch(n, m, stream, scratch)) return false;
    for (int i = 0; i < count; ++i) {
        if (!Q4CutlassEnsureWeightCache(*weights[i], m, weights[i]->dims[0], stream, caches[i]))
            return false;
    }

    void *inputData = Q4CudaPrepareInput(input);
    if (!inputData) return false;
    const int scaleCols = (m + 127) / 128;
    if (Q4CutlassUseWarpQuant() && (m % 128) == 0) {
        constexpr int warpQuantWarps = 8;
        const int tasks = n * scaleCols;
        dim3 grid((tasks + warpQuantWarps - 1) / warpQuantWarps);
        if (input.dataType == q4core::DataType::FLOAT16) {
            Q4CutlassQuantInputFp8PackedWarpKernel<half, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                static_cast<const half *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            Q4CutlassQuantInputFp8PackedWarpKernel<__nv_bfloat16, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    } else {
        dim3 grid(n, scaleCols);
        if (input.dataType == q4core::DataType::FLOAT16) {
            Q4CutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                static_cast<const half *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        } else {
            Q4CutlassQuantInputFp8Kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(inputData), scratch->input, scratch->inputScales, n, m, scaleCols);
        }
    }
    Q4CudaFinishInput(input, inputData);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (afterQuantize) afterQuantize();

    bool ok = true;
    for (int i = 0; i < count && ok; ++i) {
        const int k = weights[i]->dims[0];
        void *outputData = Q4CudaPrepareOutput(*outputs[i]);
        if (!outputData) { ok = false; break; }
        if (input.dataType == q4core::DataType::FLOAT16) {
            ok = Q4DispatchCutlassFp8Blockwise(
                scratch->input, caches[i]->weightTN, scratch->inputScales, caches[i]->weightScales,
                static_cast<cutlass::half_t *>(outputData), n, k, m, stream);
        } else {
            ok = Q4DispatchCutlassFp8Blockwise(
                scratch->input, caches[i]->weightTN, scratch->inputScales, caches[i]->weightScales,
                static_cast<cutlass::bfloat16_t *>(outputData), n, k, m, stream);
        }
        Q4CudaFinishOutput(*outputs[i], outputData);
        if (ok && afterEach) afterEach(i);
    }
    return ok;
#else
    (void)input; (void)weights; (void)outputs; (void)count; (void)afterQuantize; (void)afterEach;
    return false;
#endif
}

bool Q4CudaCutlassBf16Fp8Split(const q4core::Data &input, q4core::Data &weight,
                                    q4core::Data &left, q4core::Data &right) {
    if (input.dims.size() != 2 || weight.dims.size() != 2 || left.dims.size() != 2 || right.dims.size() != 2 ||
        input.dataType != q4core::BFLOAT16 || left.dataType != input.dataType || right.dataType != input.dataType ||
        !left.cudaData || !right.cudaData || input.dims[0] != left.dims[0] || input.dims[0] != right.dims[0] ||
        input.dims[1] != weight.dims[1] || left.dims[1] + right.dims[1] != weight.dims[0] ||
        left.dims[1] <= 0 || right.dims[1] <= 0 || left.dims[1] % 128 || right.dims[1] % 128) return false;
    return Q4CudaCutlassLinearFP8E4M3Block128Impl(
        input, weight, q4core::Data(), left, input.dims[0], input.dims[1], weight.dims[0], false, &right);
}

bool Q4CudaCutlassLinearFP8E4M3Block128Add(
    const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    return Q4CudaCutlassLinearFP8E4M3Block128Impl(
        input, weight, bias, output, n, m, k, true);
}

static bool Q4CudaCutlassLinearFP8E4M3Block128FromRMSNormImpl(
    const q4core::Data &input, q4core::Data &normWeight, float eps,
    q4core::Data *normOutput,
    q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;

    if (!Q4CutlassUseWarpQuant() ||
        n < 64 || m != 5120 || k <= 0 || (k % 128) != 0 ||
        input.cudaData == nullptr || normWeight.cudaData == nullptr ||
        weight.cudaData == nullptr || output.cudaData == nullptr ||
        input.dataType != q4core::DataType::FLOAT16 ||
        output.dataType != q4core::DataType::FLOAT16 ||
        input.dims.empty() || input.dims.back() != m ||
        (normOutput != nullptr &&
         (normOutput->cudaData == nullptr ||
          normOutput->dataType != q4core::DataType::FLOAT16 ||
          normOutput->dims != input.dims)) ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        normWeight.Count(0) != m ||
        weight.dims.size() != 2 ||
        weight.dims[0] != k || weight.dims[1] != m ||
        weight.dataType != q4core::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 ||
        weight.scales.empty() ||
        (bias.dims.size() > 0 &&
         bias.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }
    int arch = Q4CudaRuntimeArch();
    if (!Q4CutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    Q4CutlassFp8Scratch *scratch = nullptr;
    Q4CutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!Q4CutlassEnsureScratch(n, m, stream, scratch) ||
        !Q4CutlassEnsureWeightCache(
            weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = Q4CudaPrepareInput(input);
    void *outputData = Q4CudaPrepareOutput(output);
    void *normOutputData = normOutput == nullptr ?
        nullptr : Q4CudaPrepareOutput(*normOutput);
    if (inputData == nullptr || outputData == nullptr ||
        (normOutput != nullptr && normOutputData == nullptr)) {
        Q4CudaFinishInput(input, inputData);
        if (normOutput != nullptr) {
            Q4CudaFinishOutput(*normOutput, normOutputData);
        }
        Q4CudaFinishOutput(output, outputData);
        return false;
    }

    if (normOutput != nullptr) {
        Q4CutlassRMSNormQuantInputFp8Half5120Kernel<true>
            <<<n, 512, 0, stream>>>(
                (const half *)inputData,
                (const float *)normWeight.cudaData,
                (half *)normOutputData,
                scratch->input, scratch->inputScales, n, eps);
    } else {
        Q4CutlassRMSNormQuantInputFp8Half5120Kernel<false>
            <<<n, 512, 0, stream>>>(
                (const half *)inputData,
                (const float *)normWeight.cudaData,
                nullptr,
                scratch->input, scratch->inputScales, n, eps);
    }
    bool ok = cudaGetLastError() == cudaSuccess;
    if (ok) {
        ok = Q4DispatchCutlassFp8Blockwise(
            scratch->input, cache->weightTN,
            scratch->inputScales, cache->weightScales,
            (cutlass::half_t *)outputData, n, k, m, stream);
    }
    if (ok && bias.dims.size() > 0) {
        int threads = 256;
        int blocks = (int)std::min<size_t>(
            4096, ((size_t)n * k + threads - 1) / threads);
        Q4CutlassAddFloatBiasKernel
            <<<blocks, threads, 0, stream>>>(
                (half *)outputData,
                (const float *)bias.cudaData, n, k);
        ok = cudaGetLastError() == cudaSuccess;
    }

    Q4CudaFinishInput(input, inputData);
    if (normOutput != nullptr) {
        Q4CudaFinishOutput(*normOutput, normOutputData);
    }
    Q4CudaFinishOutput(output, outputData);
    return ok;
#else
    (void)input;
    (void)normWeight;
    (void)eps;
    (void)normOutput;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    return false;
#endif
}

bool Q4CudaCutlassLinearFP8E4M3Block128FromRMSNorm(
    const q4core::Data &input, q4core::Data &normWeight, float eps,
    q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    if (Q4CudaCutlassLinearFP8E4M3Block128FromRMSNormImpl(
            input, normWeight, eps, nullptr,
            weight, bias, output, n, m, k)) {
        return true;
    }
    return q4core::TryQ4CudaBlockFp8RMSNormLinear(
        input, normWeight, eps, nullptr, weight, bias, output, n, m, k);
}

bool Q4CudaCutlassLinearFP8E4M3Block128FromRMSNormMaterialize(
    const q4core::Data &input, q4core::Data &normWeight, float eps,
    q4core::Data &normOutput,
    q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    if (Q4CudaCutlassLinearFP8E4M3Block128FromRMSNormImpl(
            input, normWeight, eps, &normOutput,
            weight, bias, output, n, m, k)) {
        return true;
    }
    return q4core::TryQ4CudaBlockFp8RMSNormLinear(
        input, normWeight, eps, &normOutput, weight, bias, output, n, m, k);
}

static bool Q4CudaCutlassLinearFP8E4M3Block128FromGdnOutputGateImpl(
    const q4core::Data &headMajorInput,
    q4core::Data &normWeight,
    const q4core::Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k,
    bool exactResidual) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;

    auto isDense = [](const q4core::Data &data) {
        if (data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; --i) {
            if (data.strides[i] != expected) {
                return false;
            }
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };

    int minBatch = std::max(
        Q4CutlassEnvInt(
            "FASTQ4_CUDA_CUTLASS_LINEAR_FP8_MIN_BATCH", 8),
        q4core::Q4CudaGetLinearExactBatchThreshold());
    if (!Q4CutlassUseWarpQuant() ||
        batch <= 0 || seqLen <= 0 || gateOffset < 0 ||
        gateHeads <= 0 || n < minBatch ||
        n != batch * seqLen || m != gateHeads * 128 ||
        m <= 0 || k <= 0 || (m % 128) != 0 ||
        (k % 128) != 0 || !std::isfinite(eps) || eps < 0.0f ||
        headMajorInput.dataDevice != q4core::DataDevice::CUDA ||
        combinedGateInput.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        headMajorInput.cudaData == nullptr ||
        combinedGateInput.cudaData == nullptr ||
        normWeight.cudaData == nullptr ||
        weight.cudaData == nullptr ||
        headMajorInput.dataType != q4core::DataType::FLOAT16 ||
        combinedGateInput.dataType != q4core::DataType::FLOAT16 ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        output.dataType != q4core::DataType::FLOAT16 ||
        normWeight.Count(0) != 128 ||
        !isDense(headMajorInput) || !isDense(combinedGateInput) ||
        headMajorInput.dims.size() != 4 ||
        headMajorInput.dims[0] != batch ||
        headMajorInput.dims[1] != gateHeads ||
        headMajorInput.dims[2] < seqLen ||
        headMajorInput.dims[3] != 128 ||
        combinedGateInput.dims.empty() ||
        weight.dims.size() != 2 ||
        weight.dims[0] != k || weight.dims[1] != m ||
        weight.dataType != q4core::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 ||
        weight.scales.empty() ||
        output.dims.empty() || output.dims.back() != k ||
        output.Count(0) != (uint64_t)n * k ||
        (exactResidual && !bias.dims.empty()) ||
        (bias.dims.size() > 0 &&
         bias.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }

    int gateStride = combinedGateInput.dims.back();
    if (gateOffset > gateStride ||
        m > gateStride - gateOffset ||
        combinedGateInput.Count(0) !=
            (uint64_t)n * gateStride) {
        return false;
    }
    int64_t tasks64 = (int64_t)n * gateHeads;
    if (tasks64 <= 0 ||
        tasks64 > std::numeric_limits<int>::max()) {
        return false;
    }

    int arch = Q4CudaRuntimeArch();
    if (!Q4CutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    Q4CutlassFp8Scratch *scratch = nullptr;
    Q4CutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!Q4CutlassEnsureScratch(n, m, stream, scratch) ||
        !Q4CutlassEnsureWeightCache(
            weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = Q4CudaPrepareInput(headMajorInput);
    void *gateData = Q4CudaPrepareInput(combinedGateInput);
    void *outputData = Q4CudaPrepareOutput(output);
    if (inputData == nullptr ||
        gateData == nullptr || outputData == nullptr) {
        Q4CudaFinishInput(headMajorInput, inputData);
        Q4CudaFinishInput(combinedGateInput, gateData);
        Q4CudaFinishOutput(output, outputData);
        return false;
    }

    constexpr int warpQuantWarps = 8;
    int tasks = (int)tasks64;
    dim3 grid(
        (tasks + warpQuantWarps - 1) / warpQuantWarps);
    Q4CutlassGdnOutputGateQuantInputFp8Half128HeadMajorKernel<
        warpQuantWarps>
        <<<grid, warpQuantWarps * 32, 0, stream>>>(
            (const half *)inputData,
            (const float *)normWeight.cudaData,
            (const half *)gateData,
            scratch->input, scratch->inputScales,
            n, seqLen, headMajorInput.dims[2],
            gateStride, gateOffset, gateHeads, eps);
    bool ok = cudaGetLastError() == cudaSuccess;
    if (ok) {
        if (exactResidual) {
            ok = Q4DispatchCutlassFp8Blockwise<true>(
                scratch->input, cache->weightTN,
                scratch->inputScales, cache->weightScales,
                (cutlass::half_t *)outputData,
                n, k, m, stream);
        } else {
            ok = Q4DispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN,
                scratch->inputScales, cache->weightScales,
                (cutlass::half_t *)outputData,
                n, k, m, stream);
        }
    }
    if (ok && bias.dims.size() > 0) {
        int threads = 256;
        int blocks = (int)std::min<size_t>(
            4096, ((size_t)n * k + threads - 1) / threads);
        Q4CutlassAddFloatBiasKernel
            <<<blocks, threads, 0, stream>>>(
                (half *)outputData,
                (const float *)bias.cudaData, n, k);
        ok = cudaGetLastError() == cudaSuccess;
    }

    Q4CudaFinishInput(headMajorInput, inputData);
    Q4CudaFinishInput(combinedGateInput, gateData);
    Q4CudaFinishOutput(output, outputData);
    return ok;
#else
    (void)headMajorInput;
    (void)normWeight;
    (void)combinedGateInput;
    (void)batch;
    (void)seqLen;
    (void)gateOffset;
    (void)gateHeads;
    (void)eps;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    (void)exactResidual;
    return false;
#endif
}

bool Q4CudaCutlassLinearFP8E4M3Block128FromGdnOutputGate(
    const q4core::Data &headMajorInput,
    q4core::Data &normWeight,
    const q4core::Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    if (Q4CudaCutlassLinearFP8E4M3Block128FromGdnOutputGateImpl(
            headMajorInput, normWeight, combinedGateInput,
            batch, seqLen, gateOffset, gateHeads, eps,
            weight, bias, output, n, m, k, false)) {
        return true;
    }
    return q4core::TryQ4CudaBlockFp8GdnOutputGateLinear(
        headMajorInput, normWeight, combinedGateInput,
        batch, seqLen, gateOffset, gateHeads, eps,
        weight, bias, output, n, m, k, false);
}

bool Q4CudaCutlassLinearFP8E4M3Block128FromGdnOutputGateAdd(
    const q4core::Data &headMajorInput,
    q4core::Data &normWeight,
    const q4core::Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    if (Q4CudaCutlassLinearFP8E4M3Block128FromGdnOutputGateImpl(
            headMajorInput, normWeight, combinedGateInput,
            batch, seqLen, gateOffset, gateHeads, eps,
            weight, bias, output, n, m, k, true)) {
        return true;
    }
    return q4core::TryQ4CudaBlockFp8GdnOutputGateLinear(
        headMajorInput, normWeight, combinedGateInput,
        batch, seqLen, gateOffset, gateHeads, eps,
        weight, bias, output, n, m, k, true);
}

// Check only backend-wide prerequisites here. Input-specific validation stays
// in the implementation so this remains a reusable, side-effect-free probe.
bool Q4CudaCutlassLinearFP8E4M3Block128FromSwigluAvailable() {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;
    return Q4CutlassUseFusedSwigluQuant() &&
           Q4CutlassUseWarpQuant() &&
           Q4CutlassFp8CompiledForRuntimeArch(
               Q4CudaRuntimeArch());
#else
    return false;
#endif
}

static bool Q4CudaCutlassLinearFP8E4M3Block128FromSwigluImpl(
    const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k, bool exactResidual) {
#if defined(FASTQ4_ENABLE_CUTLASS_FP8) && \
    (defined(FASTQ4_CUTLASS_FP8_ENABLE_SM120) || defined(FASTQ4_CUTLASS_FP8_ENABLE_SM121))
    using namespace q4_cuda_cutlass_fp8;

    if (!Q4CutlassUseFusedSwigluQuant() || !Q4CutlassUseWarpQuant()) {
        return false;
    }
    int minBatch = std::max(
        Q4CutlassEnvInt("FASTQ4_CUDA_CUTLASS_LINEAR_FP8_MIN_BATCH", 8),
        q4core::Q4CudaGetLinearExactBatchThreshold());
    if (n < minBatch) {
        return false;
    }
    if (n <= 0 || m <= 0 || k <= 0 || (m % 128) != 0 || (k % 128) != 0 ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        input.dims.empty() || input.dims.back() != m * 2 ||
        weight.dims.size() != 2 || weight.dims[0] != k || weight.dims[1] != m ||
        weight.dataType != q4core::DataType::FP8_E4M3 ||
        weight.blockM != 128 || weight.blockK != 128 || weight.scales.empty() ||
        output.dataType != input.dataType ||
        (input.dataType != q4core::DataType::FLOAT16 &&
         input.dataType != q4core::DataType::BFLOAT16) ||
        (exactResidual && (input.dataType != q4core::DataType::FLOAT16 || !bias.dims.empty() ||
                           output.dataDevice != q4core::DataDevice::CUDA || output.cudaData == nullptr ||
                           output.Count(0) != (uint64_t)n * k)) ||
        (bias.dims.size() > 0 && bias.dataType != q4core::DataType::FLOAT32)) {
        return false;
    }
    int arch = Q4CudaRuntimeArch();
    if (!Q4CutlassFp8CompiledForRuntimeArch(arch)) {
        return false;
    }

    Q4CutlassFp8Scratch *scratch = nullptr;
    Q4CutlassFp8WeightCache *cache = nullptr;
    cudaStream_t stream = 0;
    if (!Q4CutlassEnsureScratch(n, m, stream, scratch) ||
        !Q4CutlassEnsureWeightCache(weight, m, k, stream, cache)) {
        return false;
    }

    void *inputData = Q4CudaPrepareInput(input);
    void *outputData = Q4CudaPrepareOutput(output);
    if (inputData == nullptr || outputData == nullptr) {
        Q4CudaFinishInput(input, inputData);
        Q4CudaFinishOutput(output, outputData);
        return false;
    }

    constexpr int warpQuantWarps = 8;
    int scaleCols = (m + 127) / 128;
    int tasks = n * scaleCols;
    dim3 grid((tasks + warpQuantWarps - 1) / warpQuantWarps);
    if (input.dataType == q4core::DataType::FLOAT16) {
        Q4CutlassSwigluQuantInputFp8PackedWarpKernel<half, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
            (const half*)inputData, scratch->input, scratch->inputScales, n, m, m * 2, scaleCols);
    } else {
        Q4CutlassSwigluQuantInputFp8PackedWarpKernel<__nv_bfloat16, warpQuantWarps><<<grid, warpQuantWarps * 32, 0, stream>>>(
            (const __nv_bfloat16*)inputData, scratch->input, scratch->inputScales, n, m, m * 2, scaleCols);
    }
    if (cudaGetLastError() != cudaSuccess) {
        Q4CudaFinishInput(input, inputData);
        Q4CudaFinishOutput(output, outputData);
        return false;
    }

    bool ok = false;
    if (input.dataType == q4core::DataType::FLOAT16) {
        if (exactResidual) {
            ok = Q4DispatchCutlassFp8Blockwise<true>(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        } else {
            ok = Q4DispatchCutlassFp8Blockwise(
                scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
                (cutlass::half_t*)outputData, n, k, m, stream);
        }
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            Q4CutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (half*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    } else {
        ok = Q4DispatchCutlassFp8Blockwise(
            scratch->input, cache->weightTN, scratch->inputScales, cache->weightScales,
            (cutlass::bfloat16_t*)outputData, n, k, m, stream);
        if (ok && bias.dims.size() > 0) {
            int threads = 256;
            int blocks = (int)std::min<size_t>(4096, ((size_t)n * k + threads - 1) / threads);
            Q4CutlassAddFloatBiasKernel<<<blocks, threads, 0, stream>>>(
                (__nv_bfloat16*)outputData, (const float*)bias.cudaData, n, k);
            ok = cudaGetLastError() == cudaSuccess;
        }
    }

    Q4CudaFinishInput(input, inputData);
    Q4CudaFinishOutput(output, outputData);
    return ok;
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)output;
    (void)n;
    (void)m;
    (void)k;
    (void)exactResidual;
    return false;
#endif
}

bool Q4CudaCutlassLinearFP8E4M3Block128FromSwiglu(
    const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    if (Q4CudaCutlassLinearFP8E4M3Block128FromSwigluImpl(
            input, weight, bias, output, n, m, k, false)) {
        return true;
    }
    return q4core::TryQ4CudaBlockFp8SwigluLinear(
        input, weight, bias, output, n, m, k, false);
}

bool Q4CudaCutlassLinearFP8E4M3Block128FromSwigluAdd(
    const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias,
    q4core::Data &output, int n, int m, int k) {
    if (Q4CudaCutlassLinearFP8E4M3Block128FromSwigluImpl(
            input, weight, bias, output, n, m, k, true)) {
        return true;
    }
    return q4core::TryQ4CudaBlockFp8SwigluLinear(
        input, weight, bias, output, n, m, k, true);
}
