#include "devices/cuda/linear_policy.cuh"
#include "core/environment.h"
#include "utils/qwen4_forward_scope.h"
#include "cuda-gguf-projections.h"
#include "cuda-gguf-planar.h"
#include "cuda-gguf-linear-add.h"
#include "devices/cuda/cuda-native-prefill.h"
#include "gguf-store.cuh"
//
// Created by huangyuyang on 8/6/25.
//
// This is the code compatible with GGUF in fastq4
// Most code copy from
// https://github.com/ggml-org/llama.cpp
// https://github.com/ikawrakow/ik_llama.cpp

#include <cassert>
#include <set>
#include <cstdlib>
#include <string>
#include <map>
#include <memory>
#include <mutex>

#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/cuda-graph-workspace.h"
#include "linear/linear-bias.cuh"
#include "core/tensor.h"
#include <cuda_bf16.h>

#include "gguf-mmvq-common.cuh"
#include "gguf-mmvq-dispatch.cuh"
#include "gguf-dequant.cuh"
#include "gguf-iq3-gemv.cuh"
#include "gguf-soa-sm75.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "sm75-weight-layout.cuh"
#include "sm75-weight-transfer.cuh"
#include "models/qwen4-kernel-image.cuh"
#include "moe/moe-gguf-q8.cuh"

#define CUDA_QUANTIZE_BLOCK_SIZE     256

template <typename T, bool Permuted = false, bool Grouped = false, bool Planar = false>
static __global__ void quantize_q8_1(const T * __restrict__ x, void * __restrict__ vy, const int64_t kx, const int64_t kx0_padded, int keyHeads = 0, int groups = 0, int headDim = 0, int groupRows = 1, void *planar = nullptr) {
    const int64_t ix0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (ix0 >= kx0_padded) {
        return;
    }

    const int64_t ix1 = blockIdx.y;

    const int64_t i_padded = ix1*kx0_padded + ix0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib = i_padded / QK8_1; // block index
    const int64_t iqs = i_padded % QK8_1; // quant index

    int64_t source = ix0;
    if constexpr (Permuted) {
        const int head = ix0 / headDim;
        source = ((head % keyHeads) * groups + head / keyHeads) * headDim + ix0 % headDim;
    }
    // Grouped WoA reads token-major input and writes group-major Q8 rows.
    // This removes the separate activation transpose before batched GEMV.
    const int64_t sourceRow = Grouped ? (ix1 % groupRows)*groups + ix1/groupRows : ix1;
    const float xi = ix0 < kx ? (float)x[sourceRow*kx + source] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max(amax);
    sum = warp_reduce_sum(sum);

    const float d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

    // One read/reduction prepares both layouts when parallel projections use
    // different MMVQ families. The packed Q8 representation stays unchanged.
    if constexpr (Planar) {
        auto *qs = static_cast<int8_t *>(planar);
        auto *ds = reinterpret_cast<half2 *>(qs + int64_t(gridDim.y) * kx0_padded);
        auto *sums = reinterpret_cast<short2 *>(ds + int64_t(gridDim.y) * kx0_padded / QK8_1);
        qs[i_padded] = q;
        int partial = q;
#pragma unroll
        for (int mask = 8; mask; mask >>= 1)
            partial += __shfl_xor_sync(0xffffffff, partial, mask);
        const int hi = __shfl_sync(0xffffffff, partial, 16);
        if (iqs == 0) {
            ds[ib] = __floats2half2_rn(d, sum);
            sums[ib] = make_short2(partial, hi);
        }
    }

    if (iqs > 0) {
        return;
    }

    reinterpret_cast<half&>(y[ib].ds.x) = d;
    reinterpret_cast<half&>(y[ib].ds.y) = sum;
}

template <typename T>
void quantize_row_q8_1_cuda(
    const T * x, void * vy, const int64_t kx0, const int64_t kx1, const int64_t channels,
    const int64_t kx0_padded, const ggml_type type_x, cudaStream_t stream) {

    assert(kx0_padded % QK8_1 == 0);

    const int64_t block_num_x = (kx0_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, kx1*channels, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(x, vy, kx0, kx0_padded);
}

bool Q4CudaGGUFGroupedGemv(const q4core::Data &input, q4core::Data &weight,
        int groups, int rows, q4core::Data &output) {
    using namespace q4core;
    if (input.dims.size() != 4 || input.dims[0] <= 0 || input.dims[1] <= 0 ||
        int64_t(input.dims[0])*input.dims[1] > 2 * MMVQ_MAX_BATCH_SIZE ||
        int64_t(input.dims[0])*input.dims[1]*groups > 65535 ||
        groups <= 0 || rows <= 0 || input.dims[2] % groups ||
        weight.dataType != DATA_GGUF_FORMAT || weight.ggmlType != GGML_TYPE_Q5_K ||
        !input.cudaData || !weight.cudaData ||
        (input.dataType != FLOAT32 && input.dataType != FLOAT16 && input.dataType != BFLOAT16)) return false;
    const int columns = input.dims[2] / groups * input.dims[3];
    const int tokens = input.dims[0] * input.dims[1];
    if (columns <= 0 || columns % 256 ||
        weight.Count(0) != size_t(groups) * rows * ggml_row_size(GGML_TYPE_Q5_K, columns)) return false;
    // Keep specialized single-GEMV shapes on their existing path.
    if (columns == 2560 && rows >= 2048) return false;
    const int padded = (columns + 511) / 512 * 512;
    auto *q8 = static_cast<block_q8_1 *>(Q4CudaMalloc(
        size_t(groups) * tokens * padded / QK8_1 * sizeof(block_q8_1)));
    output.dataType = input.dataType; output.UpdateUnitSize();
    output.Resize({input.dims[0], input.dims[1], groups * rows});
    output.dataDevice = CUDA; output.dataDeviceIds = input.dataDeviceIds;
    output.Allocate(false);
    const auto stream = cudaStreamPerThread;
    const dim3 blocks((padded+CUDA_QUANTIZE_BLOCK_SIZE-1)/CUDA_QUANTIZE_BLOCK_SIZE, groups*tokens);
#define GROUP_QUANT(T) quantize_q8_1<T, false, true><<<blocks, CUDA_QUANTIZE_BLOCK_SIZE, 0, stream>>>( \
    static_cast<const T *>(input.cudaData), q8, columns, padded, 0, groups, 0, tokens)
    if (input.dataType == FLOAT32) { GROUP_QUANT(float); }
    else if (input.dataType == FLOAT16) { GROUP_QUANT(half); }
    else { GROUP_QUANT(__nv_bfloat16); }
#undef GROUP_QUANT
    Q4GgufQ5KGroupedGemv(weight.cudaData, q8, output.cudaData, input.dataType,
        groups, columns, rows, padded, tokens, stream);
    checkCudaErrors("GGUF grouped WoA", cudaGetLastError());
    if (!Q4CudaFreeAfterCurrentThreadStream(q8)) Q4CudaFree(q8);
    return true;
}

bool get_has_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K   : return true;
        case GGML_TYPE_Q3_K   : return true;
        case GGML_TYPE_IQ3_XXS: return true;
        case GGML_TYPE_IQ3_S  : return true;
        case GGML_TYPE_Q4_K   : return true;
        case GGML_TYPE_IQ4_NL : return true;
        case GGML_TYPE_IQ4_XS : return true;
        case GGML_TYPE_Q5_0   : return true;
        case GGML_TYPE_Q5_1   : return true;
        case GGML_TYPE_Q5_K   : return true;
        case GGML_TYPE_Q6_K   : return true;
        case GGML_TYPE_Q8_0   : return true;
        default               : return false;
    }
}

// Only ordinary, block-aligned 2..8-row verification may bypass the model's
// dequant safety flag. Extended MMVQ must still succeed before fallback is
// skipped; unsupported types/layouts and larger prefill retain that fallback.
static bool Q4GGUFSmallMmvqShape(ggml_type type, int n, int m, int k) {
    const int blockSize = ggml_blck_size(type);
    return n >= 2 && n <= MMVQ_MAX_BATCH_SIZE && m > 0 && k > 0 &&
           blockSize > 0 && m % blockSize == 0 && m % QK8_1 == 0;
}

struct ggml_backend_cuda_context {

};

template <typename OType>
static void ggml_cuda_op_mul_mat_vec_q_impl(ggml_backend_cuda_context & ctx, ggml_type type,
        const int64_t ne00, const int64_t ne0, const int64_t ne2,
        const int64_t nb02, const int64_t nb12, const int64_t nb2, const int64_t ids_nb0,
        const char * src0_dd_i, const char * src1_ddq_i, OType * dst_dd_i, const char * ids_data,
        const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
        const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t row_diff = row_high - row_low;

    /*
    int id = ggml_cuda_get_device();
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;
    */
    const int64_t nrows_dst = true ? ne0 : row_diff;

    switch (type) {
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q2_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q3_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ3_XXS, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ3_S, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q4_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ4_NL, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_cuda<GGML_TYPE_IQ4_XS, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_cuda<GGML_TYPE_Q5_0, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_cuda<GGML_TYPE_Q5_1, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q5_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_cuda<GGML_TYPE_Q6_K, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_cuda<GGML_TYPE_Q8_0, OType>(src0_dd_i, src1_ddq_i, dst_dd_i, ids_data, ne00, row_diff, src1_padded_row_size, src1_ncols, nrows_dst, ne2, nb02, nb12, nb2, ids_nb0, stream);
            break;
        default:
            printf("Error: unsupport cuda linear type %s\n", ggml_type_name(type));
            exit(0);
            break;
    }
}

/*
void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    assert(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    ggml_cuda_op_mul_mat_vec_q_impl(ctx, src0->type,
        ne00, ne0, 1, 0, 0, 0, 0,
        src0_dd_i, src1_ddq_i, dst_dd_i, nullptr,
        row_low, row_high, src1_ncols,
        src1_padded_row_size, stream);

    GGML_UNUSED(src1_ddf_i);
}
*/

namespace {
// Eager dequantization and its GEMM consume the same buffer in stream order.
// Returning each shape to the event-aware general pool can leave many pending
// buffers behind a long prefill. Keep one bounded arena per device instead.
// Captures retain their existing private allocations: replay bypasses this
// host lease, so sharing an arena with a captured node would be unsafe.
struct GgufPrefillArena {
    std::mutex mutex;
    int device = -1;
    void *data = nullptr;
    cudaEvent_t ready = nullptr;
    bool recorded = false;
    cudaStream_t unpack = nullptr;
    bool triedUnpack = false;

    // Only an exclusive eager lease may use the stream and handoff event.
    cudaStream_t UnpackStream() {
        if (!triedUnpack) {
            triedUnpack = true;
            const auto status = cudaStreamCreateWithFlags(&unpack, cudaStreamNonBlocking);
            if (status != cudaSuccess) {
                unpack = nullptr;
                if (status == cudaErrorMemoryAllocation) cudaGetLastError();
                else checkCudaErrors("GGUF unpack stream", status);
            }
        }
        return unpack;
    }
    ~GgufPrefillArena() {
        if (!data) return;
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        if (recorded) cudaEventSynchronize(ready);
        if (unpack) cudaStreamDestroy(unpack);
        cudaFree(data);
        if (ready) cudaEventDestroy(ready);
        if (previous >= 0) cudaSetDevice(previous);
    }
};

struct GgufPrefillArenaLease {
    GgufPrefillArena &arena;
    std::unique_lock<std::mutex> lock;
    bool active = false;
    explicit GgufPrefillArenaLease(GgufPrefillArena &arena)
        : arena(arena), lock(arena.mutex) {}
    ~GgufPrefillArenaLease() {
        if (!active) return;
        checkCudaErrors("GGUF prefill arena completion",
            cudaEventRecord(arena.ready, cudaStreamPerThread));
        arena.recorded = true;
    }
};

constexpr size_t kGgufPrefillArenaBytes = size_t(64) * 1024 * 1024;

static std::unique_ptr<GgufPrefillArenaLease> AcquireGgufPrefillArena() {
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return nullptr;
    int device = -1;
    checkCudaErrors("GGUF prefill arena device", cudaGetDevice(&device));
    static std::mutex registryMutex;
    static std::map<int, std::unique_ptr<GgufPrefillArena>> registry;
    GgufPrefillArena *arena;
    {
        std::lock_guard<std::mutex> guard(registryMutex);
        auto &entry = registry[device];
        if (!entry) entry = std::make_unique<GgufPrefillArena>();
        arena = entry.get();
    }
    auto lease = std::make_unique<GgufPrefillArenaLease>(*arena);
    if (!arena->data) {
        const auto status = cudaMalloc(&arena->data, kGgufPrefillArenaBytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;  // The existing pool may still have reusable space.
        }
        checkCudaErrors("GGUF prefill arena allocation", status);
        arena->device = device;
        checkCudaErrors("GGUF prefill arena event",
            cudaEventCreateWithFlags(&arena->ready, cudaEventDisableTiming));
    }
    if (arena->recorded) checkCudaErrors("GGUF prefill arena handoff",
        cudaStreamWaitEvent(cudaStreamPerThread, arena->ready, 0));
    lease->active = true;
    return lease;
}
} // namespace

void *FastQ4GgufGraphWorkspace(size_t &capacity);

// Reuse an existing arena or borrow the required bytes from the pool,
// preserving the original 256 MiB chunk policy and workspace override.
struct Q4GGUFDequantWorkspace {
    void *data = nullptr;
    size_t bytes = 0;
    bool owned = false;
    std::unique_ptr<GgufPrefillArenaLease> prefillLease;

    Q4GGUFDequantWorkspace(const q4core::Data &weight,
            const char *context, int m, int k,
            size_t elementBytes, size_t extraElementBytes = 0,
            size_t limitBytes = 0, bool soaPrefill = false) {
        if (!soaPrefill && limitBytes == kGgufPrefillArenaBytes) {
            const char *enabled = ::q4core::Environment("FASTQ4_QWEN38_PREFILL_ARENA");
            if (enabled && !std::strcmp(enabled, "1")) prefillLease = AcquireGgufPrefillArena();
        }
        if (!prefillLease) {
            data = Q4CudaTryGetFlashInferFloatWorkspace(&bytes);
            if (!data && (Q4CudaGraphPreparationActive() || Q4CudaGraphIsCapturingFast()))
                data = FastQ4GgufGraphWorkspace(bytes);
            if (!data && ::q4core::Environment("FT_FLOAT_WORKSPACE_SIZE") != nullptr)
                data = Q4CudaGetFlashInferFloatWorkspace(&bytes);
            // SoA prefill dequantizes successive projections on the same stream.
            // Reuse one bounded buffer when attention has no workspace to lend.
            if (!data && soaPrefill) prefillLease = AcquireGgufPrefillArena();
        }
        if (prefillLease) {
            data = prefillLease->arena.data;
            bytes = kGgufPrefillArenaBytes;
        }
        if (data && !prefillLease) Q4CudaGraphRecordSharedResource(data);
        if (data == nullptr) {
            const int rows = Q4GGUFCalcChunkRows(
                limitBytes ? limitBytes : size_t(256) * 1024 * 1024, m, k,
                elementBytes, extraElementBytes,
                Q4GGUFDequantRowGroup(static_cast<ggml_type>(weight.ggmlType)),
                weight, context);
            bytes = Q4GGUFAlignBytes(size_t(rows) * m * elementBytes) +
                    size_t(rows) * m * extraElementBytes;
            data = Q4CudaMalloc(bytes);
            owned = true;
        }
        if (limitBytes) bytes = std::min(bytes, limitBytes);
        if (data == nullptr || bytes == 0) {
            q4core::Q4Error(
                "fastq4 GGUF CUDA " + std::string(context) +
                " failed to get dequant workspace, weight = " +
                Q4GGUFWeightDisplayName(weight) + ".\n");
        }
    }
    ~Q4GGUFDequantWorkspace() {
        if (owned && !Q4CudaFreeAfterCurrentThreadStream(data)) {
            Q4CudaFree(data);
        }
    }
    Q4GGUFDequantWorkspace(const Q4GGUFDequantWorkspace &) = delete;
    Q4GGUFDequantWorkspace &operator=(const Q4GGUFDequantWorkspace &) = delete;
};

// Gate/up fusion reads GGUF rows directly. After a standard Linear has
// repacked either input, leave the pair to the layout-aware Linear path.
static bool HasDenseSoaLayout(const q4core::Data &weight) {
    return weight.IsRepacked && weight.dataType == q4core::DATA_GGUF_FORMAT &&
           q4core::sm75::WeightLayout(weight.cudaData) == q4core::sm75::Layout::Dense;
}

namespace {
static bool IsDenseSoa32Weight(const q4core::Data &weight, int m, int k) {
    return weight.dims.size() == 2 && weight.dims[0] == k && weight.dims[1] == m &&
           HasDenseSoaLayout(weight);
}

static bool TryEnsureDenseSoa32Weight(q4core::Data &weight, int n, int m, int k, cudaStream_t stream) {
    if (Q4CudaRuntimeArch() != 75) return false;
    if (IsDenseSoa32Weight(weight, m, k)) return true;
    if (!weight.isModelWeight || weight.isFake || weight.cudaDataBorrowed ||
        weight.IsRepacked || weight.disableGGUFRepack ||
        weight.dataType != q4core::DataType::DATA_GGUF_FORMAT ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        !weight.cudaData || weight.multiDeviceData ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15) != 0 ||
        !q4_gguf_soa_sm75::IsSupportedShape(weight.ggmlType, m, k) ||
        weight.dims.size() != 2 || weight.dims[0] != k || weight.dims[1] != m) {
        return false;
    }
    if (weight.name.find("embed_tokens") != std::string::npos) return false;
    // Keep HC, embeddings and other specialized readers in their native layout.
    // Only ordinary dense layers use the reversible Q8 projection tiles.
    const bool vocabulary = weight.name == "lm_head.weight" ||
        weight.name == "lm_head.weight.mtp_draft_subset";
    if (weight.ggmlType == GGML_TYPE_Q8_0 &&
        (m < 1024 || m > 4096 || k < 1024 || (k > 16384 && !vocabulary) ||
         weight.forceGGUFFp32Dequant || q4core::Q4CudaGetLinearExactBatchThreshold() != 0))
        return false;
    // Single-row target warmup precedes the MTP vocabulary gather. Let the
    // first verification batch repack this head, independently for each model.
    if (n == 1 && weight.name == "lm_head.weight") {
        const char *vocab = ::q4core::Environment("FASTQ4_MTP_DRAFT_VOCAB");
        if (vocab && *vocab) return false;
    }
    if (!Qwen4HasKernelImage<q4_gguf_soa_sm75::RepackQ6KToSoa32Kernel, 75>()) return false;
    const size_t expectedBytes = size_t(k) * ggml_row_size(static_cast<ggml_type>(weight.ggmlType), m);
    if (weight.GetBytes() != expectedBytes) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    auto &registry = q4core::sm75::Layouts();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto it = registry.packed.find(weight.cudaData);
    if (it == registry.packed.end()) {
        if (!q4_gguf_soa_sm75::RepackInplace(weight.ggmlType, weight.cudaData, m, k, stream))
            return false;
        registry.packed.emplace(weight.cudaData, q4core::sm75::Layout::Dense);
    } else if (it->second != q4core::sm75::Layout::Dense) {
        return false;
    }
    weight.IsRepacked = true;
    return true;
}

template <typename T>
static void DenseSoa32DequantGemm(
    const T *input, const q4core::Data &weight, T *output,
    int n, int m, int k, cudaStream_t stream, bool prefillFp32Accum = false) {
    const ggml_type type = static_cast<ggml_type>(weight.ggmlType);
    const size_t srcRowBytes = ggml_row_size(type, m);
    if constexpr (std::is_same_v<T, float>) {
        if (type == GGML_TYPE_Q6_K && n > 16 && n <= 32 && k >= 4096 && k % 128 == 0 &&
            q4core::GgufVerifyScope::Active() && !q4core::qwen4::Sm75ReductionScope::Ordered()) {
            using namespace q4_gguf_soa_sm75;
            const auto *tiles = static_cast<const Q6KSoATile32 *>(weight.cudaData);
            if (n <= 24) FloatQ6Projection<24, 4><<<k / 128, 128, 0, stream>>>(tiles, input, output, k, m / 32, n);
            else FloatQ6Projection<32, 4><<<k / 128, 128, 0, stream>>>(tiles, input, output, k, m / 32, n);
            return;
        }
    }
    if constexpr (std::is_same_v<T, half>) {
        if (n > 16 && n <= 32 && q4core::GgufVerifyScope::Active() && !q4core::qwen4::Sm75ReductionScope::Ordered()) {
            using namespace q4_gguf_soa_sm75;
            auto run = [&](auto kind) {
                HalfKProject<decltype(kind)::value><<<k / 16, 128, 0, stream>>>(
                    weight.cudaData, input, output, k, m / 32, n);
            };
            switch (type) {
                case GGML_TYPE_Q4_K: return run(std::integral_constant<int, kTypeQ4K>{});
                case GGML_TYPE_Q5_K: return run(std::integral_constant<int, kTypeQ5K>{});
                case GGML_TYPE_Q6_K: return run(std::integral_constant<int, kTypeQ6K>{});
                case GGML_TYPE_IQ4_XS: return run(std::integral_constant<int, kTypeIQ4XS>{});
                case GGML_TYPE_Q8_0: return run(std::integral_constant<int, kTypeQ8>{});
                default: break;
            }
        }
    }
    if (type == GGML_TYPE_Q8_0) prefillFp32Accum = true;
    auto dequant = q4_gguf_soa_sm75::GetDequantFn<T>(weight.ggmlType);
    const size_t limitBytes = (std::is_same<T, half>::value && prefillFp32Accum) ? kGgufPrefillArenaBytes : 0;
    const char *ctx = std::is_same<T, float>::value ? "SoA32 FP32 SGEMM" :
                      (std::is_same<T, half>::value ? "SoA32 FP16 GEMM" : "SoA32 BF16 GEMM");
    Q4GGUFDequantWorkspace scratch(weight, ctx, m, k, sizeof(T), 0, limitBytes, n > 32);
    const int chunkRows = Q4GGUFCalcChunkRows(scratch.bytes, m, k, sizeof(T), 0, 32, weight, ctx);
    T *const base = static_cast<T *>(scratch.data);
    cublasHandle_t handle = (std::is_same<T, half>::value && prefillFp32Accum)
                                ? getQ4CublasFp32ReductionHandle()
                                : getQ4CublasHandle();
    // Split only the output axis. The two panels share the original arena
    // without changing the FP32 reduction or borrowing capture-owned storage.
    cudaStream_t unpack = nullptr;
    int firstRows = chunkRows;
    if constexpr (std::is_same_v<T, half>) {
        if (type == GGML_TYPE_Q8_0 && scratch.prefillLease && chunkRows == k &&
            m == 2048 && (n == 512 || n == 1024 || n == 2048) &&
            !Q4CudaGraphPreparationActive()) {
            // Keep at least 64 thread blocks in the first GEMM.
            const int panel = n == 512 ? 4096 : 2048;
            if (k >= 2 * panel && k <= 4 * panel && k % panel == 0) {
                unpack = scratch.prefillLease->arena.UnpackStream();
                if (unpack) {
                    firstRows = panel;
                    dequant = q4_gguf_soa_sm75::DequantQ8Fn<half, 128>;
                }
            }
        }
    }
    for (int offset = 0; offset < k; ) {
        const int rows = std::min(offset ? chunkRows : firstRows, k - offset);
        const auto *src = static_cast<const char *>(weight.cudaData) + size_t(offset) * srcRowBytes;
        T *dequantized = unpack ? base + size_t(offset) * m : base;
        const auto producer = (unpack && offset) ? unpack : stream;
        dequant(src, dequantized, rows, m, producer);
        if (unpack) {
            // Each wait observes the preceding record. The lease re-records
            // the event on the main stream after both GEMMs are enqueued.
            const auto ready = scratch.prefillLease->arena.ready;
            checkCudaErrors("GGUF panel ready", cudaEventRecord(ready, producer));
            checkCudaErrors("GGUF panel wait", cudaStreamWaitEvent(offset ? stream : unpack, ready, 0));
        }
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        if constexpr (std::is_same<T, float>::value) {
            const float alpha = 1.0f, beta = 0.0f;
            status = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                                 &alpha, dequantized, m, input, m, &beta, output + offset, k);
        } else {
            constexpr bool fp16 = std::is_same<T, half>::value;
            using Scalar = typename std::conditional<fp16, half, float>::type;
            const Scalar alpha = static_cast<Scalar>(1.0f);
            const Scalar beta = static_cast<Scalar>(0.0f);
            const float alpha32 = 1.0f, beta32 = 0.0f;
            constexpr cudaDataType_t dataType = fp16 ? CUDA_R_16F : CUDA_R_16BF;
            const cudaDataType_t computeType = (fp16 && !prefillFp32Accum) ? CUDA_R_16F : CUDA_R_32F;
            status = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                (fp16 && prefillFp32Accum) ? static_cast<const void *>(&alpha32) : &alpha,
                dequantized, dataType, m, input, dataType, m,
                (fp16 && prefillFp32Accum) ? static_cast<const void *>(&beta32) : &beta,
                output + offset, dataType, k, computeType, CUBLAS_GEMM_DEFAULT);
        }
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("fastq4 GGUF CUDA ") + ctx + " failed");
        }
        offset += rows;
    }
}

// Use the fixed DP4A reduction tree for deterministic decoding. The IMMA
// path consumes the same Q8 activation bytes, with a different split-K order.
static bool UseKPanels(int rows, int type, int columns, int width) {
    // Small grids need additional parallelism even with two verification
    // rows. Long reductions retain the DP4A path until more rows are live.
    const int minimum = columns <= 1024 || (columns <= 2048 && width <= 1024) ? 2 :
                        columns <= 2048 ? 4 : 6;
    return type != GGML_TYPE_Q8_0 && rows >= minimum && rows <= 16 &&
           !q4core::qwen4::Sm75ReductionScope::Ordered();
}

static bool SoaDecodeRows(int rows) {
    return rows > 0 && (rows <= MMVQ_MAX_BATCH_SIZE ||
           (rows <= 2 * MMVQ_MAX_BATCH_SIZE && q4core::GgufVerifyScope::Active()));
}

template <typename InT, typename OutT, int StoreMode = 0, bool Permuted = false>
static bool TryDenseSoa32Project(
    const InT *input, q4core::Data &weight, OutT *output,
    int n, int m, int k, cudaStream_t stream,
    int keyHeads = 0, int groups = 0, int headDim = 0) {
    if (!SoaDecodeRows(n)) return false;
    if (!TryEnsureDenseSoa32Weight(weight, n, m, k, stream)) return false;
    const bool panels = UseKPanels(n, weight.ggmlType, m, k);
    void *qBuf = nullptr;
    if (Q4CudaTryMalloc(&qBuf, q4_gguf_soa_sm75::ProjectionBytes(n, m, weight.ggmlType, panels)) != FASTQ4_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }
    auto *soaQ8 = static_cast<q4_gguf_soa_sm75::SoaQ8Block *>(qBuf);
    q4_gguf_soa_sm75::QuantizeToSoaQ8<InT, Permuted>(input, soaQ8, m, n, stream, keyHeads, groups, headDim,
        weight.ggmlType == GGML_TYPE_Q8_0, panels);
    bool ok = true;
    if (panels) q4_gguf_soa_sm75::LaunchKProject<OutT, StoreMode>(
        weight.ggmlType, weight.cudaData, soaQ8, output, m, k, n, stream);
    else ok = q4_gguf_soa_sm75::LaunchSingleQ8<OutT, StoreMode>(
        weight.ggmlType, weight.cudaData, soaQ8, output, m, k, n, stream);
    Q4CudaFree(qBuf);
    return ok;
}
} // namespace

bool Q4CudaGGUFPrefillSupported(q4core::DataType inputType, int weightType) {
    const auto type = static_cast<ggml_type>(weightType);
    if (inputType == q4core::BFLOAT16) return ggml_get_to_bf16_cuda(type) != nullptr;
    if (inputType == q4core::FLOAT16 || inputType == q4core::FLOAT32)
        return ggml_get_to_fp16_cuda(type) != nullptr;
    return false;
}

std::size_t Q4CudaQ8ProjectionScratchBytes(int rows, int columns) {
    return size_t(rows) * (columns / QK8_1) * sizeof(block_q8_1);
}

namespace {
template <ggml_type Type>
__global__ void indexedExpertGemv(const uint8_t *weights, const float *outer, const int *indices,
                                  const block_q8_1 *input, float *output, int cols, int width, size_t rowBytes, int topk) {
    constexpr int lanes = 16;
    extern __shared__ uint64_t grid[];
    if constexpr (Type != GGML_TYPE_Q3_K) {
        gguf_cache_q8::StageGrid<Type>(grid);
        __syncthreads();
    }
    const int row = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (row >= width) return;
    const int expert = indices[blockIdx.y], lane = threadIdx.x % lanes;
    if (expert < 0) {
        if (lane == 0) output[size_t(blockIdx.y) * width + row] = 0.f;
        return;
    }
    input += size_t(blockIdx.y / topk) * (cols / QK8_1);
    const auto *w = weights + (size_t(expert) * width + row) * rowBytes;
    float sum = 0;
    if constexpr (Type == GGML_TYPE_Q3_K) {
        for (int i = lane; i < (cols / QK_K) * QI3_K; i += lanes)
            sum += vec_dot_q3_K_q8_1(w, input + 8 * (i / QI3_K), i / QI3_K, i % QI3_K);
        for (int delta = lanes / 2; delta; delta /= 2)
            sum += __shfl_xor_sync(__activemask(), sum, delta, lanes);
    } else {
        sum = gguf_cache_q8::RowDot<Type, lanes, false, true>(w, input, cols, grid);
    }
    if (lane == 0) output[size_t(blockIdx.y) * width + row] = sum * (outer ? outer[expert] : 1.f);
}
}
bool Q4CudaGGUFSingleExpertProjection(int type, const uint8_t *weights, const float *outer, const int *ids,
        const float *input, float *output, void *scratch, int topk, int cols, int width, size_t rowBytes) {
    return Q4CudaGGUFSingleExpertProjection(type, weights, outer, ids, input, output, scratch, topk, cols, width, rowBytes, 1);
}
bool Q4CudaGGUFSingleExpertProjection(int type, const uint8_t *weights, const float *outer, const int *ids,
        const float *input, float *output, void *scratch, int topk, int cols, int width, size_t rowBytes, int rows) {
    using Kernel = decltype(&indexedExpertGemv<GGML_TYPE_Q3_K>);
    Kernel kernel;
    size_t smem;
    switch (type) {
#define INDEXED_CASE(T) case GGML_TYPE_##T: kernel = indexedExpertGemv<GGML_TYPE_##T>; \
        smem = gguf_cache_q8::Format<GGML_TYPE_##T>::gridSize * sizeof(uint64_t); break;
        INDEXED_CASE(IQ2_XS) INDEXED_CASE(IQ2_S) INDEXED_CASE(IQ3_XXS)
#undef INDEXED_CASE
        case GGML_TYPE_Q3_K: kernel = indexedExpertGemv<GGML_TYPE_Q3_K>; smem = 0; break;
        default: return false;
    }
    auto *q = static_cast<block_q8_1 *>(scratch);
    quantize_row_q8_1_cuda(input, q, cols, rows, 1, cols, GGML_TYPE_Q8_1, cudaStreamPerThread);
    kernel<<<dim3((width + 15) / 16, rows * topk), 256, smem, cudaStreamPerThread>>>(
        weights, outer, ids, q, output, cols, width, rowBytes, topk);
    return true;
}

void Q4CudaProjectQ8_0(const float *input, const void *weight, float *output, void *scratch,
                            int rows, int columns, int outputs) {
    auto q = static_cast<block_q8_1 *>(scratch);
    const size_t blocksPerRow = columns / QK8_1;
    // The quantizer maps rows to grid.y, which is limited to 65535.
    for (int first = 0; first < rows; ) {
        const int count = std::min(rows - first, 65535);
        quantize_row_q8_1_cuda(input + size_t(first) * columns, q + first * blocksPerRow,
                               columns, count, 1, columns, GGML_TYPE_Q8_1, cudaStreamPerThread);
        first += count;
    }
    for (int row = 0; row < rows; ) {
        const int n = std::min(rows - row, int(MMVQ_MAX_BATCH_SIZE));
        mul_mat_vec_q_cuda<GGML_TYPE_Q8_0>(weight, q + row * blocksPerRow,
            output + size_t(row) * outputs, nullptr, columns, outputs, columns, n, outputs,
            1, 0, 0, 0, 0, cudaStreamPerThread);
        row += n;
    }
}

bool Q4CudaMatMulFloatGGUF(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k) {
    if ((ggml_type)weight.ggmlType == GGML_TYPE_BF16) {
        return Q4CudaMatMulBFloat16(
            input, weight, bias, output, n, m, k);
    }
    q4core::CudaLinearBias linearBias;
    auto *cudaBiasData = linearBias.Get<float>(weight, bias, k);

    float *cudaInput = (float*)Q4CudaPrepareInput(input);
    float *cudaOutput = (float*)Q4CudaPrepareOutput(output);
    block_q8_1 * q8Input = nullptr;

    ggml_backend_cuda_context ctx;

    ggml_type ggufType = (ggml_type)weight.ggmlType;
    cudaStream_t stream = cudaStreamPerThread;
    if (TryDenseSoa32Project<float, float, 0, false>(cudaInput, weight, cudaOutput, n, m, k, stream)) {
        if (cudaBiasData) {
            Q4CudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) {
        DenseSoa32DequantGemm<float>(cudaInput, weight, cudaOutput, n, m, k, stream, false);
        if (cudaBiasData) {
            Q4CudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }
    const bool allowSmallMmvq = weight.forceGGUFFp32Dequant &&
        Q4GGUFSmallMmvqShape(ggufType, n, m, k);
    const bool forceFp32Dequant = n != 1 && weight.forceGGUFFp32Dequant &&
        !(allowSmallMmvq && get_has_vec_dot_q_cuda(ggufType));
    auto dequantFp32 = weight.forceGGUFFp32Dequant ? ggml_get_to_fp32_cuda(ggufType) : nullptr;
    auto dequantFp16 = ggml_get_to_fp16_cuda(ggufType);
    auto has_vec_dot = get_has_vec_dot_q_cuda((ggml_type)weight.ggmlType);
    const bool usedMmq = !forceFp32Dequant && !allowSmallMmvq &&
        Q4CudaFloatMatMulGGUFMMQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    // has_vec_dot covers only the legacy dispatcher. Try extended MMVQ
    // before the direct fallback so IQ2/IQ1 and Q4_0/Q4_1 are not shadowed.
    const bool usedExtendedMmvq = !usedMmq && (!forceFp32Dequant || allowSmallMmvq) &&
        Q4CudaFloatMatMulGGUFMMVQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    const bool usedDirectGemv = n == 1 && !usedMmq && !usedExtendedMmvq && !has_vec_dot &&
        Q4GgufDirectGemv(cudaInput, weight.cudaData, cudaOutput,
                             ggufType, m, k, stream);

    if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq &&
        (forceFp32Dequant || n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
        dequantFp32 != nullptr) {
        auto q4CublasHandle = getQ4CublasHandle();

        Q4GGUFDequantWorkspace scratch(weight, "FP32 SGEMM", m, k, sizeof(float));
        float *cudaFp32Weight = static_cast<float *>(scratch.data);
        int rowGroup = Q4GGUFDequantRowGroup(ggufType);
        int maxRowsPerChunk = Q4GGUFCalcChunkRows(
                scratch.bytes, m, k, sizeof(float), 0, rowGroup, weight, "FP32 SGEMM");
        size_t srcRowBytes = ggml_row_size(ggufType, m);

        cublasStatus_t status;

        float h_alpha = 1.0f, h_beta = 0.0f;
        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            dequantFp32((const char *)weight.cudaData + (size_t)kOff * srcRowBytes,
                        cudaFp32Weight, kc, m, stream);

            status = cublasSgemm(
                    q4CublasHandle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    kc, n, m,
                    &h_alpha, cudaFp32Weight,
                    m, cudaInput,
                    m, &h_beta,
                    cudaOutput + kOff,
                    k);
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error.\n");
                throw("cublas error");
            }
        }
    } else if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq &&
               (n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
               dequantFp16 != nullptr) {
        auto q4CublasHandle = getQ4CublasHandle();

        Q4GGUFDequantWorkspace scratch(
                weight, "FP16-to-FP32 SGEMM", m, k, sizeof(half), sizeof(float));
        uint8_t *workspace = static_cast<uint8_t *>(scratch.data);
        int rowGroup = Q4GGUFDequantRowGroup(ggufType);
        int maxRowsPerChunk = Q4GGUFCalcChunkRows(
                scratch.bytes, m, k, sizeof(half), sizeof(float), rowGroup,
                weight, "FP16-to-FP32 SGEMM");
        size_t srcRowBytes = ggml_row_size(ggufType, m);

        cublasStatus_t status;

        float h_alpha = 1.0f, h_beta = 0.0f;
        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            size_t fp16Bytes = (size_t)kc * m * sizeof(half);
            half *cudaFp16Weight = (half *)workspace;
            float *cudaFp32Weight = (float *)(workspace + Q4GGUFAlignBytes(fp16Bytes));

            int len = kc * m;
            int threadPerBlock = std::min(256, len);
            dequantFp16((const char *)weight.cudaData + (size_t)kOff * srcRowBytes,
                        cudaFp16Weight, kc, m, stream);
            Q4CudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock, 0, stream >>>(
                    cudaFp16Weight, cudaFp32Weight, len);

            status = cublasSgemm(
                    q4CublasHandle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    kc, n, m,
                    &h_alpha, cudaFp32Weight,
                    m, cudaInput,
                    m, &h_beta,
                    cudaOutput + kOff,
                    k);
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error.\n");
                throw("cublas error");
            }
        }
    } else if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq) {
        q8Input = (block_q8_1*)Q4CudaMalloc(n * m * sizeof(half));
        quantize_row_q8_1_cuda (
            cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream
        );
    }

    if (q8Input != nullptr && n > 1) {
        int i = 0;
        for (; i + MMVQ_MAX_BATCH_SIZE - 1 < n; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, MMVQ_MAX_BATCH_SIZE, m, stream
            );
        }

        if (n - i > 0) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, n - i, m, stream
            );
        }
    } else if (q8Input != nullptr) {
        ggml_cuda_op_mul_mat_vec_q_impl (
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char*)weight.cudaData, (char*)q8Input, cudaOutput, nullptr,
                0, k, n, m, stream
        );
    }
    if (cudaBiasData) {
        Q4CudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
    }

    if (q8Input != nullptr) {
        Q4CudaFree(q8Input);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

namespace {
static bool GgufDenseLocal(const q4core::Data &data) {
    using namespace q4core;
    const int device = Q4CudaGetDevice();
    if (data.dataDevice != DataDevice::CUDA || !data.cudaData || data.multiDeviceData ||
        data.dims.empty() || data.strides.size() != data.dims.size() ||
        (!data.dataDeviceIds.empty() &&
         (data.dataDeviceIds.size() != 1 || data.dataDeviceIds[0] != device))) return false;
    uint64_t stride = 1;
    for (int i = int(data.dims.size())-1; i >= 0; --i) {
        if (data.dims[i] <= 0 || data.strides[i] != stride) return false;
        stride *= data.dims[i];
    }
    return true;
}
static bool GgufOverlap(const q4core::Data &a, const q4core::Data &b) {
    const auto x = reinterpret_cast<uintptr_t>(a.cudaData);
    const auto y = reinterpret_cast<uintptr_t>(b.cudaData);
    return x < y+b.GetBytes() && y < x+a.GetBytes();
}
static bool GgufSharedProjectionCanRun(const q4core::Data &input,
        const q4core::Data &weight, const q4core::Data &output, bool sharedLinear = false) {
    using namespace q4core;
    const bool bfloat16 = sharedLinear && input.dataType == BFLOAT16;
    if ((!bfloat16 && input.dataType != FLOAT16) || output.dataType != input.dataType ||
        weight.dataType != DATA_GGUF_FORMAT || weight.dims.size() != 2 ||
        !GgufDenseLocal(input) || !GgufDenseLocal(output) ||
        weight.dataDevice != DataDevice::CUDA || !weight.cudaData || weight.multiDeviceData ||
        (!weight.dataDeviceIds.empty() && (weight.dataDeviceIds.size() != 1 ||
            weight.dataDeviceIds[0] != Q4CudaGetDevice()))) return false;
    const int columns = input.dims.back(), outputs = weight.dims[0];
    if (input.Count(0) / columns > INT_MAX) return false;
    const int rows = input.Count(0) / columns;
    if (columns % 256 || rows < 1 || (!sharedLinear && rows > MMVQ_MAX_BATCH_SIZE) || outputs < 1 || weight.dims[1] != columns ||
        output.dims.back() != outputs || output.Count(0) != size_t(rows)*outputs ||
        GgufOverlap(input, output) || GgufOverlap(weight, output)) return false;
    const auto type = static_cast<ggml_type>(weight.ggmlType);
    if (bfloat16) {
        // Match the ordinary BF16 MMVQ dispatch, including its reduction
        // order. Extended IQ kernels and large-batch MMQ keep their fallback.
        if (rows <= MMVQ_MAX_BATCH_SIZE && !get_has_vec_dot_q_cuda(type)) return false;
    } else {
        switch (type) {
            case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q2_K:
            case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ1_M: break;
            case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_NL:
                if (!sharedLinear) return false; // Plain shared projections only.
                break;
            default: return false;
        }
    }
    const auto *tensor = static_cast<const ggml_tensor *>(weight.ggmlTensor);
    if (!tensor || tensor->type != type || tensor->ne[0] != columns || tensor->ne[1] != outputs ||
        tensor->nb[0] != ggml_type_size(type) || tensor->nb[1] != ggml_row_size(type, columns)) return false;
    if (rows == MMVQ_MAX_BATCH_SIZE && !weight.forceGGUFFp32Dequant) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, Q4CudaGetDevice()) != cudaSuccess)
            return false;
        if (major >= 10) {
            const bool q8DirectShared = sharedLinear && type == GGML_TYPE_Q8_0 &&
                !bfloat16 && columns >= 128 && (columns % 128) == 0 && outputs >= 16 && (outputs % 16) == 0;
            const bool q5DirectShared = sharedLinear && type == GGML_TYPE_Q5_K &&
                !bfloat16 && columns >= 256 && (columns % 256) == 0 && outputs >= 16 && (outputs % 16) == 0;
            if (!q8DirectShared && !q5DirectShared) return false;
        }
    }
    return true;
}

} // namespace

static bool GgufPlanarProjectionShape(int type, int tokens, int columns, int outputs) {
    // Use one arithmetic path for plain and fused projections at 1..8 rows.
    // Larger batches keep the established MMQ selection.
    return tokens >= 1 && tokens <= 8 &&
        Q4GgufPlanarSupported(type, tokens, columns, outputs);
}

static bool GgufTryPlanarProjection(const void *input, const void *weight, void *output,
        int type, int tokens, int columns, int outputs, int mode,
        int keyHeads = 0, int groups = 0, int headDim = 0) {
    if (!GgufPlanarProjectionShape(type, tokens, columns, outputs)) return false;
    void *workspace = nullptr;
    if (Q4CudaTryMalloc(&workspace, Q4GgufPlanarBytes(tokens, columns)) !=
            FASTQ4_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    const bool quantized = Q4GgufQuantizePlanar(input, 1, workspace, tokens, columns,
        stream, keyHeads, groups, headDim);
    const bool projected = quantized && Q4GgufProjectPlanar(type, mode, weight, nullptr,
        workspace, output, tokens, columns, outputs, outputs, stream);
    Q4CudaFree(workspace);
    return projected;
}

static bool Q4GGUFLinearAddImpl(const q4core::Data &input, q4core::Data &weight,
        const q4core::Data &bias, q4core::Data &output, int keyHeads, int valueHeads, int headDim) {
    using namespace q4core;
    if (weight.dataType == NVFP4_BLOCK_16_E4M3_PACKED)
        return Q4CudaTryCompactNvfp4LinearAdd(input, weight, bias, output, keyHeads, valueHeads, headDim);
    if (!bias.dims.empty() || !GgufSharedProjectionCanRun(input, weight, output)) return false;
    const int m = input.dims.back(), k = weight.dims[0], n = input.Count(0) / m;
    const bool permuted = keyHeads != 0;
    if (permuted && (keyHeads < 1 || valueHeads < keyHeads || valueHeads % keyHeads ||
        headDim < 32 || headDim % 32 || int64_t(valueHeads) * headDim != m)) return false;
    const ggml_type type = static_cast<ggml_type>(weight.ggmlType);
    cudaStream_t stream = cudaStreamPerThread;
    if (permuted) {
        if (TryDenseSoa32Project<half, half, 1, true>(
                static_cast<const half *>(input.cudaData), weight, static_cast<half *>(output.cudaData),
                n, m, k, stream, keyHeads, valueHeads / keyHeads, headDim)) return true;
    } else {
        if (TryDenseSoa32Project<half, half, 1, false>(
                static_cast<const half *>(input.cudaData), weight, static_cast<half *>(output.cudaData),
                n, m, k, stream)) return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) return false;
    switch (type) {
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS: break;
        default: return false;
    }
    if (GgufTryPlanarProjection(input.cudaData, weight.cudaData, output.cudaData,
            type, n, m, k, 1, keyHeads, permuted ? valueHeads/keyHeads : 0, headDim)) return true;
    if (!permuted && (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS)) {
        return Q4CudaHalfMatMulGGUFMMVQAddTo(input.cudaData, weight.cudaData,
            output.cudaData, weight.ggmlType, n, m, k, stream);
    }
    block_q8_1 *quantized = nullptr;
    if (Q4CudaTryMalloc(reinterpret_cast<void **>(&quantized),
                            size_t(n)*(m/QK8_1)*sizeof(block_q8_1)) !=
        FASTQ4_CUDA_TRY_MALLOC_SUCCESS) return false;
    if (permuted) {
        quantize_q8_1<half, true><<<dim3((m+255)/256, n), 256, 0, stream>>>(
            static_cast<const half *>(input.cudaData), quantized, m, m,
            keyHeads, valueHeads/keyHeads, headDim);
    } else {
        quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), quantized,
                              m, n, 1, m, GGML_TYPE_Q8_1, stream);
    }
#define FASTQ4_GGUF_ADD_CASE(TYPE) \
    case TYPE: mul_mat_vec_q_cuda<TYPE, half, true>(weight.cudaData, quantized, \
        static_cast<half *>(output.cudaData), nullptr, m, k, m, n, k, \
        1, 0, 0, 0, 0, stream); break
    switch (type) {
        FASTQ4_GGUF_ADD_CASE(GGML_TYPE_IQ3_S);
        FASTQ4_GGUF_ADD_CASE(GGML_TYPE_IQ3_XXS);
        FASTQ4_GGUF_ADD_CASE(GGML_TYPE_IQ4_XS);
        FASTQ4_GGUF_ADD_CASE(GGML_TYPE_Q4_K);
        FASTQ4_GGUF_ADD_CASE(GGML_TYPE_Q2_K);
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS:
            Q4CudaGGUFExtendedFromQ8(quantized, weight.cudaData, output.cudaData,
                type, n, m, k, 1, stream); break;
        default: break; // checked before allocating or writing
    }
#undef FASTQ4_GGUF_ADD_CASE
    Q4CudaFree(quantized);
    return true;
}

bool Q4CudaGGUFLinearAdd(const q4core::Data &input, q4core::Data &weight,
        const q4core::Data &bias, q4core::Data &output) {
    return Q4GGUFLinearAddImpl(input, weight, bias, output, 0, 0, 0);
}

bool Q4CudaGGUFLinearAddPermuted(const q4core::Data &input,
        q4core::Data &weight, const q4core::Data &bias, q4core::Data &output,
        int keyHeads, int valueHeads, int headDim) {
    if (keyHeads <= 0) return false;
    return Q4GGUFLinearAddImpl(input, weight, bias, output, keyHeads, valueHeads, headDim);
}

static bool Q4GGUFPrefillDequant(int rows) {
    const char *flag = ::q4core::Environment("FASTQ4_QWEN38_PREFILL_DEQUANT");
    return q4core::qwen4ForwardActive && rows >= 128 && flag && std::strcmp(flag, "1") == 0;
}

#ifdef FASTQ4_ENABLE_BASALT_I8_SM120
#include "basalt-i8.h"
#endif

bool Q4CudaHalfMatMulGGUF(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k) {
#ifdef FASTQ4_ENABLE_BASALT_I8_SM120
    if (n >= 256 && bias.dims.empty()) {
        q4core::Data *weights[] = {&weight}, *outputs[] = {&output};
        if (q4core::TryBasaltI8Prefill(input, weights, outputs, 1)) return true;
    }
#endif
    if ((ggml_type)weight.ggmlType == GGML_TYPE_BF16) {
        return Q4CudaHalfMatMulBFloat16(
            input, weight, bias, output, n, m, k);
    }
    q4core::CudaLinearBias linearBias;
    auto *cudaBiasData = linearBias.Get<half>(weight, bias, k);
    cudaStream_t stream = cudaStreamPerThread;
    half *cudaInput = (half*)Q4CudaPrepareInput(input);
    half *cudaOutput = (half*)Q4CudaPrepareOutput(output);
    block_q8_1 * q8Input = nullptr;

    ggml_backend_cuda_context ctx;

    const ggml_type ggufType = (ggml_type)weight.ggmlType;
    const bool prefillDequant = Q4GGUFPrefillDequant(n) && ggml_get_to_fp16_cuda(ggufType);
    if (TryDenseSoa32Project<half, half, 0, false>(cudaInput, weight, cudaOutput, n, m, k, stream)) {
        if (cudaBiasData) {
            Q4CudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) {
        DenseSoa32DequantGemm<half>(cudaInput, weight, cudaOutput, n, m, k, stream, prefillDequant);
        if (cudaBiasData) {
            Q4CudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
        }
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }
    const bool allowSmallMmvq = weight.forceGGUFFp32Dequant &&
        Q4GGUFSmallMmvqShape(ggufType, n, m, k);
    const bool forceDequant = n != 1 && (weight.forceGGUFFp32Dequant || prefillDequant) &&
        !(allowSmallMmvq && get_has_vec_dot_q_cuda(ggufType));
    auto dequant = ggml_get_to_fp16_cuda(ggufType);
    auto has_vec_dot = get_has_vec_dot_q_cuda(ggufType);
    bool usedMmq = false;
    if (!forceDequant && !allowSmallMmvq) {
        usedMmq = Q4CudaHalfMatMulGGUFMMQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    }
    const bool usedPlanar = (!forceDequant || allowSmallMmvq) && !usedMmq &&
        GgufTryPlanarProjection(cudaInput, weight.cudaData, cudaOutput,
            weight.ggmlType, n, m, k, 0);
    const bool usedExtendedMmvq = (!forceDequant || allowSmallMmvq) && !usedMmq && !usedPlanar &&
        Q4CudaHalfMatMulGGUFMMVQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);

    const bool usedDirectGemv = n == 1 && !usedMmq && !usedPlanar && !usedExtendedMmvq && !has_vec_dot &&
        Q4GgufDirectGemv(cudaInput, weight.cudaData, cudaOutput,
                             ggufType, m, k, stream);

    if (!usedDirectGemv && !usedMmq && !usedPlanar && !usedExtendedMmvq &&
        (forceDequant || n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
        dequant != nullptr) {
        auto handle = prefillDequant ? getQ4CublasFp32ReductionHandle() : getQ4CublasHandle();
        if (!handle) throw std::runtime_error("GGUF prefill requires a warmed FP32-reduction cuBLAS handle");
        Q4GGUFDequantWorkspace scratch(weight, "FP16 GEMM", m, k, sizeof(half), 0,
            prefillDequant ? size_t(64) * 1024 * 1024 : 0);
        Q4GGUFDequantGemm(
                cudaInput, weight, cudaOutput, n, m, k,
                scratch.data, scratch.bytes, dequant, handle, stream, prefillDequant);
    } else if (!usedDirectGemv && !usedMmq && !usedPlanar && !usedExtendedMmvq) {
        q8Input = (block_q8_1*)Q4CudaMalloc(n * m * sizeof(half));
        quantize_row_q8_1_cuda (
            cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream
        );
    }

    if (q8Input != nullptr && n > 1) {
        int i = 0;
        for (; i + MMVQ_MAX_BATCH_SIZE - 1 < n; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, MMVQ_MAX_BATCH_SIZE, m, stream
            );
        }

        if (n - i > 0) {
            ggml_cuda_op_mul_mat_vec_q_impl (
                    ctx, (ggml_type)weight.ggmlType, m, k, 1,
                    0, 0, 0, 0,
                    (char*)weight.cudaData,
                    (char*)(q8Input + i * (m / QK8_1)),
                    cudaOutput + i * k,
                    nullptr,
                    0, k, n - i, m, stream
            );
        }
    } else if (q8Input != nullptr) {
        ggml_cuda_op_mul_mat_vec_q_impl (
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char*)weight.cudaData, (char*)q8Input, cudaOutput, nullptr,
                0, k, n, m, stream
        );
    }
    if (cudaBiasData) {
        Q4CudaBiasKernel <<< n, 256, 0, stream >>> (cudaOutput, cudaBiasData, k);
    }

    if (q8Input != nullptr) {
        Q4CudaFree(q8Input);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);

    return true;
}

static __global__ void Q4GgufHalfSiluMulKernel(
        half *gate, const half *up, int len) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= len) {
        return;
    }
    gate[index] = Q4GgufHalfSiluMulValue(gate[index], up[index]);
}

template <ggml_type type, int nwarps>
__launch_bounds__(nwarps * WARP_SIZE, 1)
static __global__ void Q4GgufFusedGateUpMmvqKernel(
        const void * __restrict__ gateWeight,
        const void * __restrict__ upWeight,
        const block_q8_1 * __restrict__ input,
        half * __restrict__ output,
        int inputColumns, int outputRows) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vecDot = get_vec_dot_q_cuda(type);
    constexpr int blocksPerIteration =
        vdr * nwarps * WARP_SIZE / qi;

    const int row = blockIdx.x;
    const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int weightBlocksPerRow = inputColumns / qk;
    float gateSum = 0.0f;
    float upSum = 0.0f;

    for (int weightBlock = tid / (qi / vdr);
         weightBlock < weightBlocksPerRow;
         weightBlock += blocksPerIteration) {
        const int inputBlock = weightBlock * (qk / QK8_1);
        const int quantIndex = vdr * (tid % (qi / vdr));
        gateSum += vecDot(
            gateWeight, &input[inputBlock],
            row * weightBlocksPerRow + weightBlock, quantIndex);
        upSum += vecDot(
            upWeight, &input[inputBlock],
            row * weightBlocksPerRow + weightBlock, quantIndex);
    }

    __shared__ float gateShared[
        nwarps - 1 > 0 ? nwarps - 1 : 1][WARP_SIZE];
    __shared__ float upShared[
        nwarps - 1 > 0 ? nwarps - 1 : 1][WARP_SIZE];
    if (threadIdx.y > 0) {
        gateShared[threadIdx.y - 1][threadIdx.x] = gateSum;
        upShared[threadIdx.y - 1][threadIdx.x] = upSum;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int warp = 0; warp < nwarps - 1; ++warp) {
        gateSum += gateShared[warp][threadIdx.x];
        upSum += upShared[warp][threadIdx.x];
    }
    gateSum = warp_reduce_sum(gateSum);
    upSum = warp_reduce_sum(upSum);
    if (threadIdx.x == 0 && row < outputRows) {
        output[row] = Q4GgufHalfSiluMulValue(
            (half)gateSum, (half)upSum);
    }
}

template <ggml_type type>
static void Q4LaunchGgufFusedGateUpMmvq(
        const void *gateWeight, const void *upWeight,
        const block_q8_1 *input, half *output,
        int inputColumns, int outputRows, cudaStream_t stream) {
    if constexpr (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS) {
        if (q4_gguf_iq3::Supports(input, inputColumns, outputRows)) {
            q4_gguf_iq3::Launch<type, true>(
                gateWeight, upWeight, input, output, inputColumns, outputRows, stream);
            return;
        }
    }
    constexpr int nwarps = 4;
    Q4GgufFusedGateUpMmvqKernel<type, nwarps><<<
        outputRows, dim3(WARP_SIZE, nwarps, 1), 0, stream>>>(
            gateWeight, upWeight, input, output,
            inputColumns, outputRows);
}

static bool Q4DispatchGgufFusedGateUpMmvq(
        ggml_type type,
        const void *gateWeight, const void *upWeight,
        const block_q8_1 *input, half *output,
        int inputColumns, int outputRows, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_K:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q2_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q3_K:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q3_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ3_XXS>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ3_S>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q4_K:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q4_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ4_NL:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ4_NL>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_IQ4_XS>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q5_0:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q5_0>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q5_1:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q5_1>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q5_K:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q5_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q6_K:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q6_K>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        case GGML_TYPE_Q8_0:
            Q4LaunchGgufFusedGateUpMmvq<GGML_TYPE_Q8_0>(
                gateWeight, upWeight, input, output,
                inputColumns, outputRows, stream);
            return true;
        default:
            return false;
    }
}

namespace {
template<int StoreMode>
static void GgufProjectFromQ8(const block_q8_1 *input, const q4core::Data &weight,
        half *output, int rows, int columns, cudaStream_t stream) {
    const int outputs = weight.dims[0];
#define PROJECT_CASE(TYPE) \
    case TYPE: mul_mat_vec_q_cuda<TYPE, half, StoreMode>(weight.cudaData, input, \
        output, nullptr, columns, outputs, columns, rows, outputs, \
        1, 0, 0, 0, 0, stream); break
    switch (static_cast<ggml_type>(weight.ggmlType)) {
        PROJECT_CASE(GGML_TYPE_IQ3_S); PROJECT_CASE(GGML_TYPE_IQ3_XXS);
        PROJECT_CASE(GGML_TYPE_IQ4_XS); PROJECT_CASE(GGML_TYPE_Q4_K); PROJECT_CASE(GGML_TYPE_Q2_K);
#define SHARED_PROJECT_CASE(TYPE) \
        case TYPE: if constexpr (StoreMode == 0) \
            mul_mat_vec_q_cuda<TYPE, half, 0>(weight.cudaData, input, output, nullptr, \
                columns, outputs, columns, rows, outputs, 1, 0, 0, 0, 0, stream); break
        SHARED_PROJECT_CASE(GGML_TYPE_Q5_0); SHARED_PROJECT_CASE(GGML_TYPE_Q5_1); SHARED_PROJECT_CASE(GGML_TYPE_Q5_K);
        SHARED_PROJECT_CASE(GGML_TYPE_Q6_K); SHARED_PROJECT_CASE(GGML_TYPE_Q8_0); SHARED_PROJECT_CASE(GGML_TYPE_IQ4_NL);
#undef SHARED_PROJECT_CASE
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ1_M:
            Q4CudaGGUFExtendedFromQ8(input, weight.cudaData, output,
                weight.ggmlType, rows, columns, outputs, StoreMode, stream); break;
        default: break; // validated before allocating or launching
    }
#undef PROJECT_CASE
}

template <typename Output>
static bool GgufLaunchSharedMmvq(int type, const Q4GgufSharedMmvqBatch &batch,
        const void *input, int columns, int rows, cudaStream_t stream) {
#define SHARED_FORMAT(T) case T: return Q4GgufSharedMmvq<T, Output>(batch, input, columns, rows, stream)
    switch (type) {
        SHARED_FORMAT(GGML_TYPE_Q8_0); SHARED_FORMAT(GGML_TYPE_Q5_0); SHARED_FORMAT(GGML_TYPE_Q5_1);
        SHARED_FORMAT(GGML_TYPE_Q5_K); SHARED_FORMAT(GGML_TYPE_Q6_K); SHARED_FORMAT(GGML_TYPE_IQ4_NL);
        default: return false; // Retain the specialized IQ/planar dispatch.
    }
#undef SHARED_FORMAT
}

template <typename Output>
static void GgufProjectSharedQ8(const block_q8_1 *input, q4core::Data *const *weights,
        q4core::Data *const *outputs, int count, int rows, int columns, cudaStream_t stream) {
    std::vector<bool> done(count, false);
    ggml_backend_cuda_context ctx;
    for (int i = 0; i < count; ++i) {
        if (done[i]) continue;
        Q4GgufSharedMmvqBatch batch{};
        int indices[Q4GgufMaxSharedJobs];
        for (int j = i; j < count && batch.count < Q4GgufMaxSharedJobs; ++j) {
            if (done[j] || weights[j]->ggmlType != weights[i]->ggmlType) continue;
            indices[batch.count] = j;
            batch.jobs[batch.count++] = {weights[j]->cudaData, outputs[j]->cudaData, weights[j]->dims[0], 0};
        }
        if (GgufLaunchSharedMmvq<Output>(weights[i]->ggmlType, batch, input, columns, rows, stream)) {
            for (int j = 0; j < batch.count; ++j) done[indices[j]] = true;
            continue;
        }
        const int n = weights[i]->dims[0];
        if constexpr (std::is_same<Output, __nv_bfloat16>::value)
            ggml_cuda_op_mul_mat_vec_q_impl(ctx, (ggml_type)weights[i]->ggmlType,
                columns, n, 1, 0, 0, 0, 0, (const char *)weights[i]->cudaData, (const char *)input,
                static_cast<Output *>(outputs[i]->cudaData), nullptr, 0, n, rows, columns, stream);
        else
            GgufProjectFromQ8<0>(input, *weights[i], static_cast<half *>(outputs[i]->cudaData), rows, columns, stream);
        done[i] = true;
    }
}
}

static bool GgufSharedInputsValid(const q4core::Data &input,
        q4core::Data *const *weights, q4core::Data *const *outputs, int count) {
    if (count < 2 || !weights || !outputs) return false;
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i] || !GgufSharedProjectionCanRun(input, *weights[i], *outputs[i], true)) return false;
        for (int j = 0; j < count; ++j) {
            if (!weights[j] || GgufOverlap(*weights[j], *outputs[i])) return false;
            if (j < i && GgufOverlap(*outputs[i], *outputs[j])) return false;
        }
    }
    return true;
}

static bool Q4GgufQ6KDirectSharedEligible(int rows, int columns, q4core::Data *const *weights, int count) {
    constexpr int minRows = 4;
    constexpr int maxRows = 32;
    if (rows < minRows || rows > maxRows ||
        columns < 256 || (columns % 256) != 0 || Q4CudaRuntimeArch() < 120) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || weights[i]->ggmlType != GGML_TYPE_Q6_K || (weights[i]->dims[0] % 16) != 0) {
            return false;
        }
    }
    return true;
}

static bool Q4GgufQ8DirectSharedEligible(const q4core::Data &input, int rows, int columns,
                                              q4core::Data *const *weights, int count) {
    if (input.dataType != q4core::FLOAT16 || rows < 8 || rows > 32 ||
        columns < 128 || (columns % 128) != 0 || Q4CudaRuntimeArch() < 120) {
        return false;
    }
    if (count <= 0 || !weights[0]) return false;
    const int t0 = weights[0]->ggmlType;
    if (t0 != GGML_TYPE_Q8_0 && !(t0 == GGML_TYPE_Q5_K && columns >= 256 && (columns % 256) == 0)) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || weights[i]->ggmlType != t0 ||
            weights[i]->forceGGUFFp32Dequant || weights[i]->dims[0] < 16 || (weights[i]->dims[0] % 16) != 0) {
            return false;
        }
    }
    return true;
}

// QKV and Z can share a grid without changing their storage. Only announce
// readiness to dependent graph branches once both projections have launched.
static bool GgufTryProjectionPair(const q4core::Data &input,
        q4core::Data *const *weights, q4core::Data *const *outputs, int count,
        int rows, int columns, const void *planes, const void *packed, cudaStream_t stream) {
    if (count != 2 || rows < 2 || rows > 8 || columns != 2048 || input.dataType != q4core::FLOAT16 ||
        weights[0]->ggmlType != weights[1]->ggmlType || Q4CudaRuntimeArch() != 75) return false;
    const int type = weights[0]->ggmlType;
    const int n0 = weights[0]->dims[0], n1 = weights[1]->dims[0];
    if (n0 < 2048 || n1 < 2048) return false;
    const void *w0 = weights[0]->cudaData, *w1 = weights[1]->cudaData;
    void *y0 = outputs[0]->cudaData, *y1 = outputs[1]->cudaData;
    if (planes && !packed)
        return Q4GgufPlanarPair(type, w0, w1, planes, y0, y1, rows, n0, n1, stream);
    if (packed && !planes && type == GGML_TYPE_Q5_K)
        return Q4GgufQ5KPair(w0, w1, packed, y0, y1, rows, n0, n1, stream);
    return false;
}

template<typename T>
static void ProjectDenseSoaGroup(const q4core::Data &input,
        q4core::Data *const *weights, q4core::Data *const *outputs, int count,
        int rows, int columns, q4_gguf_soa_sm75::SoaQ8Block *q8, bool panels,
        const Q4CudaGGUFProjectionHooks &hooks) {
    using namespace q4_gguf_soa_sm75;
    const auto stream = cudaStreamPerThread;
    if (hooks.preparing) hooks.preparing();
    QuantizeToSoaQ8<T, false>(static_cast<const T *>(input.cudaData), q8, columns, rows, stream,
        0, 0, 0, weights[0]->ggmlType == GGML_TYPE_Q8_0, panels);
    if (hooks.prepared) hooks.prepared();
    if (!panels && count == 2 && weights[0]->ggmlType == weights[1]->ggmlType &&
        LaunchPairQ8<T>(weights[0]->ggmlType, weights[0]->cudaData, weights[1]->cudaData, q8,
                        static_cast<T *>(outputs[0]->cudaData), static_cast<T *>(outputs[1]->cudaData),
                        columns, weights[0]->dims[0], weights[1]->dims[0], rows, stream)) {
        if (hooks.projected) { hooks.projected(0); hooks.projected(1); }
        return;
    }
    for (int i = 0; i < count; ++i) {
        if (panels) LaunchKProject<T, 0>(weights[i]->ggmlType, weights[i]->cudaData, q8,
            static_cast<T *>(outputs[i]->cudaData), columns, weights[i]->dims[0], rows, stream);
        else if (!LaunchSingleQ8<T>(weights[i]->ggmlType, weights[i]->cudaData, q8,
                               static_cast<T *>(outputs[i]->cudaData), columns, weights[i]->dims[0], rows, stream))
            throw std::runtime_error("Unsupported packed GGUF projection shape");
        if (hooks.projected) hooks.projected(i);
    }
}

static bool TrySharedMmvq(const q4core::Data &input, q4core::Data *const *weights,
                          q4core::Data *const *outputs, int count, int rows, int columns) {
    block_q8_1 *q8 = nullptr;
    if (Q4CudaTryMalloc(reinterpret_cast<void **>(&q8),
            size_t(rows)*(columns/QK8_1)*sizeof(block_q8_1)) != FASTQ4_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    if (input.dataType == q4core::BFLOAT16) {
        quantize_row_q8_1_cuda(static_cast<const __nv_bfloat16 *>(input.cudaData), q8,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
        GgufProjectSharedQ8<__nv_bfloat16>(q8, weights, outputs, count, rows, columns, stream);
    } else {
        quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), q8,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
        if (!GgufTryProjectionPair(input, weights, outputs, count, rows, columns, nullptr, q8, stream))
            GgufProjectSharedQ8<half>(q8, weights, outputs, count, rows, columns, stream);
    }
    Q4CudaFree(q8);
    return true;
}

static bool TryDenseSoaGroup(const q4core::Data &input, q4core::Data *const *weights,
        q4core::Data *const *outputs, int count, int rows, int columns,
        const Q4CudaGGUFProjectionHooks &hooks = {}) {
    if (Q4CudaRuntimeArch() != 75) return false;
    const bool decode = SoaDecodeRows(rows);
    bool anyPacked = false, allPacked = true;
    for (int i = 0; i < count; ++i) {
        auto &w = *weights[i];
        const bool packed = decode ? TryEnsureDenseSoa32Weight(w, rows, columns, w.dims[0], cudaStreamPerThread)
                                   : IsDenseSoa32Weight(w, columns, w.dims[0]);
        anyPacked |= packed;
        // Q8 retains MMVQ rounding. Mixed quantizers cannot share an activation buffer.
        allPacked &= packed && ((w.ggmlType == GGML_TYPE_Q8_0) == (weights[0]->ggmlType == GGML_TYPE_Q8_0));
    }
    if (!anyPacked) return false;
    if (decode && allPacked) {
        void *buffer = nullptr;
        const bool panels = UseKPanels(rows, weights[0]->ggmlType, columns, weights[0]->dims[0]);
        const auto bytes = q4_gguf_soa_sm75::ProjectionBytes(rows, columns, weights[0]->ggmlType, panels);
        if (Q4CudaTryMalloc(&buffer, bytes) == FASTQ4_CUDA_TRY_MALLOC_SUCCESS) {
            std::unique_ptr<void, decltype(&Q4CudaFree)> scratch(buffer, &Q4CudaFree);
            auto *q8 = static_cast<q4_gguf_soa_sm75::SoaQ8Block *>(buffer);
            if (input.dataType == q4core::BFLOAT16)
                ProjectDenseSoaGroup<__nv_bfloat16>(input, weights, outputs, count, rows, columns, q8, panels, hooks);
            else
                ProjectDenseSoaGroup<half>(input, weights, outputs, count, rows, columns, q8, panels, hooks);
            return true;
        }
    }
    // A partially packed group cannot fall through to a canonical MMQ reader.
    // The ordinary linear dispatcher knows each matrix's current layout.
    q4core::Data emptyBias;
    if (hooks.preparing) hooks.preparing();
    if (hooks.prepared) hooks.prepared();
    const auto project = input.dataType == q4core::BFLOAT16
        ? Q4CudaBFloat16MatMulGGUF : Q4CudaHalfMatMulGGUF;
    for (int i = 0; i < count; ++i) {
        // TP can leave two narrow, canonical Q8 KV matrices after a packed
        // query. Share their input quantization without re-reading packed rows.
        if (i == 1 && count == 3 && rows <= MMVQ_MAX_BATCH_SIZE && input.dataType == q4core::FLOAT16 &&
            !hooks.preparing && !hooks.prepared && !hooks.projected &&
            weights[1]->ggmlType == GGML_TYPE_Q8_0 && weights[2]->ggmlType == GGML_TYPE_Q8_0 &&
            !weights[1]->IsRepacked && !weights[2]->IsRepacked &&
            TrySharedMmvq(input, weights + 1, outputs + 1, 2, rows, columns)) return true;
        if (!project(input, *weights[i], emptyBias, *outputs[i], rows, columns, weights[i]->dims[0]))
            throw std::runtime_error("Failed to project packed GGUF group");
        if (hooks.projected) hooks.projected(i);
    }
    return true;
}

bool Q4CudaGGUFLinearShared(const q4core::Data &input,
        q4core::Data *const *weights, q4core::Data *const *outputs, int count) {
    if (!GgufSharedInputsValid(input, weights, outputs, count)) return false;
#ifdef FASTQ4_ENABLE_BASALT_I8_SM120
    if (q4core::TryBasaltI8Prefill(input, weights, outputs, count)) return true;
#endif
    const int columns = input.dims.back(), rows = input.Count(0)/columns;
    if (TryDenseSoaGroup(input, weights, outputs, count, rows, columns)) return true;
    if (rows > MMVQ_MAX_BATCH_SIZE ||
        Q4GgufQ6KDirectSharedEligible(rows, columns, weights, count) ||
        Q4GgufQ8DirectSharedEligible(input, rows, columns, weights, count))
        return Q4CudaGGUFMMQShared(input, weights, outputs, count);
    bool planar = input.dataType == q4core::FLOAT16;
    for (int i = 0; i < count; ++i)
        planar = planar && GgufPlanarProjectionShape(weights[i]->ggmlType, rows, columns, weights[i]->dims[0]);
    if (planar) {
        void *workspace = nullptr;
        if (Q4CudaTryMalloc(&workspace, Q4GgufPlanarBytes(rows, columns)) ==
                FASTQ4_CUDA_TRY_MALLOC_SUCCESS) {
            const auto stream = cudaStreamPerThread;
            Q4GgufQuantizePlanar(input.cudaData, 1, workspace, rows, columns, stream);
            if (!GgufTryProjectionPair(input, weights, outputs, count, rows, columns, workspace, nullptr, stream)) {
                for (int i = 0; i < count; ++i)
                    Q4GgufProjectPlanar(weights[i]->ggmlType, 0, weights[i]->cudaData, nullptr,
                        workspace, outputs[i]->cudaData, rows, columns, weights[i]->dims[0], weights[i]->dims[0], stream);
            }
            Q4CudaFree(workspace);
            return true;
        }
    }
    return TrySharedMmvq(input, weights, outputs, count, rows, columns);
}

bool Q4CudaGGUFLinearShared(const q4core::Data &input,
        q4core::Data *const *weights, q4core::Data *const *outputs, int count,
        const Q4CudaGGUFProjectionHooks &hooks) {
    if (!GgufSharedInputsValid(input, weights, outputs, count)) return false;
#ifdef FASTQ4_ENABLE_BASALT_I8_SM120
    if (q4core::TryBasaltI8Prefill(input, weights, outputs, count)) {
        if (hooks.preparing) hooks.preparing();
        if (hooks.prepared) hooks.prepared();
        if (hooks.projected) for (int i = 0; i < count; ++i) hooks.projected(i);
        return true;
    }
#endif
    const int columns = input.dims.back(), rows = input.Count(0) / columns;
    if (TryDenseSoaGroup(input, weights, outputs, count, rows, columns, hooks)) return true;
    if (Q4GgufQ6KDirectSharedEligible(rows, columns, weights, count)) {
        if (Q4CudaGGUFMMQShared(input, weights, outputs, count, hooks)) return true;
        if (rows <= MMVQ_MAX_BATCH_SIZE && (hooks.prepared || hooks.projected)) return false;
    }
    if (rows > MMVQ_MAX_BATCH_SIZE ||
        (rows == MMVQ_MAX_BATCH_SIZE && Q4GgufQ8DirectSharedEligible(input, rows, columns, weights, count))) {
        // MMQ bounds scratch by chunking rows and may reorder jobs by layout.
        // Keep that scheduler and notify consumers once all outputs are ready.
        if (!Q4CudaGGUFMMQShared(input, weights, outputs, count)) return false;
        if (hooks.preparing) hooks.preparing();
        if (hooks.prepared) hooks.prepared();
        if (hooks.projected) for (int i = 0; i < count; ++i) hooks.projected(i);
        return true;
    }
    std::vector<bool> planar(count, false);
    bool needPlanar = false, needPacked = false;
    for (int i = 0; i < count; ++i) {
        planar[i] = input.dataType == q4core::FLOAT16 &&
            GgufPlanarProjectionShape(weights[i]->ggmlType, rows, columns, weights[i]->dims[0]);
        needPlanar |= planar[i]; needPacked |= !planar[i];
    }
    block_q8_1 *packed = nullptr;
    void *planes = nullptr;
    if (needPacked && Q4CudaTryMalloc(reinterpret_cast<void **>(&packed),
            size_t(rows) * (columns / QK8_1) * sizeof(block_q8_1)) !=
            FASTQ4_CUDA_TRY_MALLOC_SUCCESS) return false;
    if (needPlanar && Q4CudaTryMalloc(&planes, Q4GgufPlanarBytes(rows, columns)) !=
            FASTQ4_CUDA_TRY_MALLOC_SUCCESS) {
        if (packed) Q4CudaFree(packed);
        return false;
    }
    if (hooks.preparing) hooks.preparing();
    const auto stream = cudaStreamPerThread;
    if (needPlanar && needPacked) {
        quantize_q8_1<half, false, false, true><<<dim3((columns+255)/256, rows), 256, 0, stream>>>(
            static_cast<const half *>(input.cudaData), packed, columns, columns, 0, 0, 0, 1, planes);
    } else if (needPlanar) {
        Q4GgufQuantizePlanar(input.cudaData, 1, planes, rows, columns, stream);
    } else if (input.dataType == q4core::BFLOAT16) {
        quantize_row_q8_1_cuda(static_cast<const __nv_bfloat16 *>(input.cudaData), packed,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
    } else {
        quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), packed,
            columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
    }
    if (hooks.prepared) hooks.prepared();
    const bool paired = GgufTryProjectionPair(input, weights, outputs, count, rows, columns, planes, packed, stream);
    if (paired && hooks.projected) {
        for (int i = 0; i < count; ++i) hooks.projected(i);
    }
    ggml_backend_cuda_context ctx;
    for (int i = 0; !paired && i < count; ++i) {
        if (planar[i]) {
            Q4GgufProjectPlanar(weights[i]->ggmlType, 0, weights[i]->cudaData, nullptr,
                planes, outputs[i]->cudaData, rows, columns, weights[i]->dims[0], weights[i]->dims[0], stream);
        } else if (input.dataType == q4core::BFLOAT16) {
            ggml_cuda_op_mul_mat_vec_q_impl(ctx, (ggml_type)weights[i]->ggmlType,
                columns, weights[i]->dims[0], 1, 0, 0, 0, 0,
                (const char *)weights[i]->cudaData, (const char *)packed,
                static_cast<__nv_bfloat16 *>(outputs[i]->cudaData), nullptr,
                0, weights[i]->dims[0], rows, columns, stream);
        } else {
            GgufProjectFromQ8<0>(packed, *weights[i], static_cast<half *>(outputs[i]->cudaData), rows, columns, stream);
        }
        if (hooks.projected) hooks.projected(i);
    }
    // The caller has joined every consumer before shared scratch is recycled.
    if (packed) Q4CudaFree(packed);
    if (planes) Q4CudaFree(planes);
    return true;
}

// Share one quantization and one projection launch, including mixed formats.
static bool GgufTryPlanarGateUp(const void *input, const void *gate, const void *up,
        void *output, int gateType, int upType, int rows, int columns, int outputs) {
    if (!GgufPlanarProjectionShape(gateType, rows, columns, outputs) ||
        !GgufPlanarProjectionShape(upType, rows, columns, outputs)) return false;
    void *workspace = nullptr;
    if (Q4CudaTryMalloc(&workspace, Q4GgufPlanarBytes(rows, columns)) !=
        FASTQ4_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    const bool quantized = Q4GgufQuantizePlanar(input, 1, workspace, rows, columns, stream);
    const bool projected = quantized && Q4GgufGateUpPlanar(gateType, upType, gate, up, workspace,
        output, rows, columns, outputs, outputs, stream);
    Q4CudaFree(workspace);
    return projected;
}

bool Q4CudaGGUFMixedGateUp(const q4core::Data &input,
        q4core::Data &gate, q4core::Data &up, q4core::Data &output) {
    if (HasDenseSoaLayout(gate) || HasDenseSoaLayout(up)) return false;
    if (gate.dims != up.dims ||
        !GgufSharedProjectionCanRun(input, gate, output) ||
        !GgufSharedProjectionCanRun(input, up, output)) return false;
    const int columns = input.dims.back(), rows = input.Count(0)/columns;
    if (GgufTryPlanarGateUp(input.cudaData, gate.cudaData, up.cudaData,
            output.cudaData, gate.ggmlType, up.ggmlType, rows, columns, gate.dims[0])) return true;
    block_q8_1 *q8 = nullptr;
    if (Q4CudaTryMalloc(reinterpret_cast<void **>(&q8),
            size_t(rows)*(columns/QK8_1)*sizeof(block_q8_1)) != FASTQ4_CUDA_TRY_MALLOC_SUCCESS) return false;
    const auto stream = cudaStreamPerThread;
    quantize_row_q8_1_cuda(static_cast<const half *>(input.cudaData), q8,
        columns, rows, 1, columns, GGML_TYPE_Q8_1, stream);
    GgufProjectFromQ8<0>(q8, gate, static_cast<half *>(output.cudaData), rows, columns, stream);
    // The up projection reads the rounded FP16 gate already stored here.
    // Its epilogue preserves both the SiLU and projection rounding boundaries.
    GgufProjectFromQ8<2>(q8, up, static_cast<half *>(output.cudaData), rows, columns, stream);
    Q4CudaFree(q8);
    return true;
}

bool Q4CudaHalfGgufGateUpSiluMul(
        const q4core::Data &input,
        q4core::Data &gateWeight,
        q4core::Data &upWeight,
        q4core::Data &output,
        int n, int m, int k) {
    if (HasDenseSoaLayout(gateWeight) || HasDenseSoaLayout(upWeight)) return false;
    if (n <= 0 || n > MMVQ_MAX_BATCH_SIZE || m <= 0 || k <= 0 ||
        m % QK8_1 != 0 || input.dataType != q4core::DataType::FLOAT16 ||
        gateWeight.dataType != q4core::DataType::DATA_GGUF_FORMAT ||
        upWeight.dataType != q4core::DataType::DATA_GGUF_FORMAT ||
        gateWeight.cudaData == nullptr || upWeight.cudaData == nullptr) {
        return false;
    }

    half *cudaInput = (half*)Q4CudaPrepareInput(input);
    half *cudaOutput = (half*)Q4CudaPrepareOutput(output);
    if (cudaInput == nullptr || cudaOutput == nullptr) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return false;
    }

    cudaStream_t stream = cudaStreamPerThread;

    // The batch-8 verifier is faster through the tensor-core MMQ path.  Keep
    // this at the fused gate/up boundary so both projections avoid falling
    // back to the high-register-pressure multi-row MMVQ kernel.
    if (n == 8) {
        half *upOutput = (half*)Q4CudaMalloc(
            (size_t)n * k * sizeof(half));
        if (upOutput != nullptr) {
            const bool gateMmq = Q4CudaHalfMatMulGGUFMMQ(
                cudaInput, gateWeight.cudaData, cudaOutput,
                gateWeight.ggmlType, n, m, k, stream);
            const bool upMmq = gateMmq && Q4CudaHalfMatMulGGUFMMQ(
                cudaInput, upWeight.cudaData, upOutput,
                upWeight.ggmlType, n, m, k, stream);
            if (gateMmq && upMmq) {
                const int elements = n * k;
                constexpr int threads = 256;
                Q4GgufHalfSiluMulKernel<<<
                    (elements + threads - 1) / threads,
                    threads, 0, stream>>>(cudaOutput, upOutput, elements);
                Q4CudaFree(upOutput);
                Q4CudaFinishInput(input, cudaInput);
                Q4CudaFinishOutput(output, cudaOutput);
                return true;
            }
            Q4CudaFree(upOutput);
        }
    }

    if (gateWeight.ggmlType != upWeight.ggmlType &&
        Q4CudaGGUFMixedGateUp(input, gateWeight, upWeight, output)) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (gateWeight.ggmlType == upWeight.ggmlType &&
        Q4CudaHalfGgufGateUpSiluMulMMVQ(
            cudaInput, gateWeight.cudaData, upWeight.cudaData, cudaOutput,
            gateWeight.ggmlType, n, m, k, stream)) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }

    if (!get_has_vec_dot_q_cuda((ggml_type)gateWeight.ggmlType) ||
        !get_has_vec_dot_q_cuda((ggml_type)upWeight.ggmlType)) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return false;
    }

    block_q8_1 *q8Input = (block_q8_1*)Q4CudaMalloc(
        (size_t)n * (m / QK8_1) * sizeof(block_q8_1));
    if (q8Input == nullptr) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return false;
    }

    quantize_row_q8_1_cuda(
        cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream);

    const bool fusedMmvq = n == 1 &&
        gateWeight.ggmlType == upWeight.ggmlType &&
        Q4DispatchGgufFusedGateUpMmvq(
            (ggml_type)gateWeight.ggmlType,
            gateWeight.cudaData, upWeight.cudaData,
            q8Input, cudaOutput, m, k, stream);

    if (!fusedMmvq) {
        half *upOutput = (half*)Q4CudaMalloc(
            (size_t)n * k * sizeof(half));
        if (upOutput == nullptr) {
            Q4CudaFree(q8Input);
            Q4CudaFinishInput(input, cudaInput);
            Q4CudaFinishOutput(output, cudaOutput);
            return false;
        }

        ggml_backend_cuda_context ctx;
        ggml_cuda_op_mul_mat_vec_q_impl(
            ctx, (ggml_type)gateWeight.ggmlType, m, k, 1,
            0, 0, 0, 0,
            (char*)gateWeight.cudaData, (char*)q8Input, cudaOutput, nullptr,
            0, k, n, m, stream);
        ggml_cuda_op_mul_mat_vec_q_impl(
            ctx, (ggml_type)upWeight.ggmlType, m, k, 1,
            0, 0, 0, 0,
            (char*)upWeight.cudaData, (char*)q8Input, upOutput, nullptr,
            0, k, n, m, stream);

        const int elements = n * k;
        constexpr int threads = 256;
        Q4GgufHalfSiluMulKernel<<<
            (elements + threads - 1) / threads,
            threads, 0, stream>>>(cudaOutput, upOutput, elements);
        Q4CudaFree(upOutput);
    }

    Q4CudaFree(q8Input);
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return true;
}

bool Q4CudaHalfGgufMergedGateUpSiluMul(
        const q4core::Data &input,
        q4core::Data &weight,
        q4core::Data &output,
        int n, int m, int k) {
    if (HasDenseSoaLayout(weight)) return false;
    const ggml_type type = (ggml_type)weight.ggmlType;
    if (GgufPlanarProjectionShape(type, n, m, k) &&
        input.dataType == q4core::FLOAT16 && output.dataType == q4core::FLOAT16 &&
        weight.dataType == q4core::DATA_GGUF_FORMAT &&
        GgufDenseLocal(input) && GgufDenseLocal(output) &&
        input.dims.back() == m && input.Count(0) == size_t(n)*m &&
        output.dims.back() == k && output.Count(0) == size_t(n)*k &&
        weight.dims == std::vector<int>({2*k,m}) &&
        weight.dataDevice == q4core::DataDevice::CUDA && weight.cudaData && !weight.multiDeviceData &&
        (weight.dataDeviceIds.empty() || (weight.dataDeviceIds.size() == 1 &&
            weight.dataDeviceIds[0] == Q4CudaGetDevice())) &&
        !GgufOverlap(input,output) && !GgufOverlap(weight,output)) {
        const auto *tensor = static_cast<const ggml_tensor *>(weight.ggmlTensor);
        int major = 0;
        if (tensor && tensor->type == type &&
            tensor->ne[0] == m && tensor->ne[1] == 2*k &&
            tensor->nb[0] == ggml_type_size(type) && tensor->nb[1] == ggml_row_size(type,m) &&
            (n != 8 || weight.forceGGUFFp32Dequant ||
                (cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,Q4CudaGetDevice()) == cudaSuccess && major < 10))) {
            const char *up = static_cast<const char *>(weight.cudaData)+size_t(k)*ggml_row_size(type,m);
            if (GgufTryPlanarGateUp(input.cudaData,weight.cudaData,up,output.cudaData,
                    type,type,n,m,k)) return true;
        }
    }
    if (n != 1 || m <= 0 || k <= 0 || m % QK8_1 != 0 ||
        input.dataType != q4core::DataType::FLOAT16 ||
        weight.dataType != q4core::DataType::DATA_GGUF_FORMAT ||
        weight.cudaData == nullptr) {
        return false;
    }

    half *cudaInput = (half*)Q4CudaPrepareInput(input);
    half *cudaOutput = (half*)Q4CudaPrepareOutput(output);
    if (cudaInput == nullptr || cudaOutput == nullptr) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return false;
    }

    cudaStream_t stream = cudaStreamPerThread;
    const size_t rowBytes = ggml_row_size(type, m);
    const char *gateWeight = (const char*)weight.cudaData;
    const char *upWeight = gateWeight + (size_t)k * rowBytes;
    if (Q4CudaHalfGgufGateUpSiluMulMMVQ(
            cudaInput, gateWeight, upWeight, cudaOutput,
            weight.ggmlType, n, m, k, stream)) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (!get_has_vec_dot_q_cuda(type)) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return false;
    }

    block_q8_1 *q8Input = (block_q8_1*)Q4CudaMalloc(
        (size_t)(m / QK8_1) * sizeof(block_q8_1));
    if (q8Input == nullptr) {
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return false;
    }
    quantize_row_q8_1_cuda(
        cudaInput, q8Input, m, 1, 1, m, GGML_TYPE_Q8_1, stream);
    const bool launched = Q4DispatchGgufFusedGateUpMmvq(
        type, gateWeight, upWeight, q8Input, cudaOutput,
        m, k, stream);

    Q4CudaFree(q8Input);
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);
    return launched;
}

bool Q4CudaBFloat16MatMulGGUF(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k) {
    if ((ggml_type)weight.ggmlType == GGML_TYPE_BF16) {
        return Q4CudaBFloat16MatMulBFloat16(
            input, weight, bias, output, n, m, k);
    }
    q4core::CudaLinearBias linearBias;
    auto *cudaBiasData = linearBias.Get<__nv_bfloat16>(weight, bias, k);
    cudaStream_t stream = cudaStreamPerThread;
    __nv_bfloat16 *cudaInput = (__nv_bfloat16 *)Q4CudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16 *)Q4CudaPrepareOutput(output);
    block_q8_1 *q8Input = nullptr;

    ggml_backend_cuda_context ctx;

    const ggml_type ggufType = (ggml_type)weight.ggmlType;
    if (TryDenseSoa32Project<__nv_bfloat16, __nv_bfloat16, 0, false>(cudaInput, weight, cudaOutput, n, m, k, stream)) {
        if (cudaBiasData) {
            Q4CudaBiasKernel <<<n, 256, 0, stream>>>(cudaOutput, cudaBiasData, k);
        }
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }
    if (IsDenseSoa32Weight(weight, m, k)) {
        DenseSoa32DequantGemm<__nv_bfloat16>(cudaInput, weight, cudaOutput, n, m, k, stream, false);
        if (cudaBiasData) {
            Q4CudaBiasKernel <<<n, 256, 0, stream>>>(cudaOutput, cudaBiasData, k);
        }
        Q4CudaFinishInput(input, cudaInput);
        Q4CudaFinishOutput(output, cudaOutput);
        return true;
    }
    const bool allowSmallMmvq = weight.forceGGUFFp32Dequant &&
        Q4GGUFSmallMmvqShape(ggufType, n, m, k);
    const bool forceDequant = n != 1 && weight.forceGGUFFp32Dequant &&
        !(allowSmallMmvq && get_has_vec_dot_q_cuda(ggufType));
    auto dequant = ggml_get_to_bf16_cuda(ggufType);
    auto has_vec_dot = get_has_vec_dot_q_cuda(ggufType);
    const bool usedMmq = !forceDequant && !allowSmallMmvq &&
        Q4CudaBFloat16MatMulGGUFMMQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);
    const bool usedExtendedMmvq = (!forceDequant || allowSmallMmvq) && !usedMmq &&
        Q4CudaBFloat16MatMulGGUFMMVQ(
            cudaInput, weight.cudaData, cudaOutput, weight.ggmlType,
            n, m, k, stream);

    const bool usedDirectGemv = n == 1 && !usedMmq && !usedExtendedMmvq && !has_vec_dot &&
        Q4GgufDirectGemv(cudaInput, weight.cudaData, cudaOutput,
                             ggufType, m, k, stream);

    if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq &&
        (forceDequant || n > MMVQ_MAX_BATCH_SIZE || !has_vec_dot) &&
        dequant != nullptr) {
        auto handle = getQ4CublasHandle();
        Q4GGUFDequantWorkspace scratch(weight, "BF16 GEMM", m, k, sizeof(__nv_bfloat16));
        Q4GGUFDequantGemm(
                cudaInput, weight, cudaOutput, n, m, k,
                scratch.data, scratch.bytes, dequant, handle, stream);
    } else if (!usedDirectGemv && !usedMmq && !usedExtendedMmvq) {
        q8Input = (block_q8_1 *)Q4CudaMalloc(n * m * sizeof(__nv_bfloat16));
        quantize_row_q8_1_cuda(
            cudaInput, q8Input, m, n, 1, m, GGML_TYPE_Q8_1, stream
        );
    }

    if (q8Input != nullptr && n > 1) {
        int i = 0;
        for (; i + MMVQ_MAX_BATCH_SIZE - 1 < n; i += MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_op_mul_mat_vec_q_impl(
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char *)weight.cudaData,
                (char *)(q8Input + i * (m / QK8_1)),
                cudaOutput + i * k,
                nullptr,
                0, k, MMVQ_MAX_BATCH_SIZE, m, stream
            );
        }

        if (n - i > 0) {
            ggml_cuda_op_mul_mat_vec_q_impl(
                ctx, (ggml_type)weight.ggmlType, m, k, 1,
                0, 0, 0, 0,
                (char *)weight.cudaData,
                (char *)(q8Input + i * (m / QK8_1)),
                cudaOutput + i * k,
                nullptr,
                0, k, n - i, m, stream
            );
        }
    } else if (q8Input != nullptr) {
        ggml_cuda_op_mul_mat_vec_q_impl(
            ctx, (ggml_type)weight.ggmlType, m, k, 1,
            0, 0, 0, 0,
            (char *)weight.cudaData, (char *)q8Input, cudaOutput, nullptr,
            0, k, n, m, stream
        );
    }

    if (cudaBiasData) {
        Q4CudaBiasKernel <<<n, 256, 0, stream>>>(cudaOutput, cudaBiasData, k);
    }

    if (q8Input != nullptr) {
        Q4CudaFree(q8Input);
    }
    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);

    return true;
}

template <typename T>
struct Q4MoeGGUFTraits;

template <>
struct Q4MoeGGUFTraits<half> {
    static constexpr q4core::DataType dataType = q4core::DataType::FLOAT16;
    __device__ __forceinline__ static float toFloat(half value) {
        return __half2float(value);
    }
    __device__ __forceinline__ static half fromFloat(float value) {
        return __float2half_rn(value);
    }
};

template <>
struct Q4MoeGGUFTraits<__nv_bfloat16> {
    static constexpr q4core::DataType dataType = q4core::DataType::BFLOAT16;
    __device__ __forceinline__ static float toFloat(__nv_bfloat16 value) {
        return __bfloat162float(value);
    }
    __device__ __forceinline__ static __nv_bfloat16 fromFloat(float value) {
        return __float2bfloat16_rn(value);
    }
};

template <>
struct Q4MoeGGUFTraits<float> {
    static constexpr q4core::DataType dataType = q4core::DataType::FLOAT32;
    __device__ __forceinline__ static float toFloat(float value) {
        return value;
    }
    __device__ __forceinline__ static float fromFloat(float value) {
        return value;
    }
};

template <typename T>
static __global__ void Q4MoeGGUFReduceKernel(const T *partOutput, T *output, const float *scores,
                                                  int topk, int hidden) {
    int st = blockIdx.x * blockDim.x + threadIdx.x;
    if (st >= hidden) {
        return;
    }

    float value = 0.0f;
    for (int j = 0; j < topk; j++) {
        value += Q4MoeGGUFTraits<T>::toFloat(partOutput[(size_t)j * hidden + st]) * scores[j];
    }
    output[st] = Q4MoeGGUFTraits<T>::fromFloat(value);
}

static size_t Q4MoeGGUFQ8Bytes(int rows, int cols) {
    return (size_t)rows * (cols / QK8_1) * sizeof(block_q8_1);
}

template <typename T>
static void Q4MoeGGUFMatMulQ8(ggml_type type, const void *weight, const block_q8_1 *q8Input,
                                   T *output, int m, int k) {
    ggml_backend_cuda_context ctx;
    ggml_cuda_op_mul_mat_vec_q_impl(
        ctx, type, m, k, 1,
        0, 0, 0, 0,
        (const char*)weight, (const char*)q8Input, output, nullptr,
        0, k, 1, m, nullptr
    );
}

static bool Q4MoeGGUFCanRunWeight(const q4core::Data *weight, int m, int k) {
    if (weight == nullptr || weight->dataType != q4core::DataType::DATA_GGUF_FORMAT ||
        weight->ggmlType < 0 || weight->cudaData == nullptr ||
        weight->dims.size() != 2 || weight->dims[0] != k || weight->dims[1] != m) {
        return false;
    }
    ggml_type type = (ggml_type)weight->ggmlType;
    return get_has_vec_dot_q_cuda(type) && m % ggml_blck_size(type) == 0;
}

template <typename T>
static bool Q4CudaTypedMergeMOEGGUFBatch1(const q4core::Data &input, q4core::Data &w1,
                                               q4core::Data &output, q4core::Data **gateups,
                                               q4core::Data **downs, const float *scores,
                                               bool scoresOnCuda, int topk, int hidden, int inter) {
    if (topk <= 0 || hidden <= 0 || inter <= 0 || scores == nullptr ||
        gateups == nullptr || downs == nullptr ||
        input.dataType != Q4MoeGGUFTraits<T>::dataType ||
        input.dataDevice != q4core::DataDevice::CUDA ||
        hidden % QK8_1 != 0 || inter % QK8_1 != 0) {
        return false;
    }

    for (int j = 0; j < topk; j++) {
        if (!Q4MoeGGUFCanRunWeight(gateups[j], hidden, inter * 2) ||
            !Q4MoeGGUFCanRunWeight(downs[j], inter, hidden)) {
            return false;
        }
    }

    q4core::Data gateOutput;
    gateOutput.dataDevice = input.dataDevice;
    gateOutput.dataDeviceIds = input.dataDeviceIds;
    gateOutput.dataType = Q4MoeGGUFTraits<T>::dataType;
    gateOutput.Resize({topk, inter * 2});
    gateOutput.Allocate(false);

    w1.dataDevice = input.dataDevice;
    w1.dataDeviceIds = input.dataDeviceIds;
    w1.dataType = Q4MoeGGUFTraits<T>::dataType;
    w1.Resize({topk, inter});
    w1.Allocate(false);

    q4core::Data downOutput;
    downOutput.dataDevice = input.dataDevice;
    downOutput.dataDeviceIds = input.dataDeviceIds;
    downOutput.dataType = Q4MoeGGUFTraits<T>::dataType;
    downOutput.Resize({topk, hidden});
    downOutput.Allocate(false);

    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    output.dataType = Q4MoeGGUFTraits<T>::dataType;
    output.Resize({1, hidden});
    output.Allocate(false);

    T *cudaInput = (T*)Q4CudaPrepareInput(input);
    T *cudaGate = (T*)Q4CudaPrepareOutput(gateOutput);
    T *cudaW1 = (T*)Q4CudaPrepareOutput(w1);
    T *cudaDown = (T*)Q4CudaPrepareOutput(downOutput);
    T *cudaOutput = (T*)Q4CudaPrepareOutput(output);

    block_q8_1 *q8Input = (block_q8_1*)Q4CudaMalloc(Q4MoeGGUFQ8Bytes(1, hidden));
    quantize_row_q8_1_cuda(cudaInput, q8Input, hidden, 1, 1, hidden, GGML_TYPE_Q8_1, nullptr);

    for (int j = 0; j < topk; j++) {
        Q4MoeGGUFMatMulQ8((ggml_type)gateups[j]->ggmlType, gateups[j]->cudaData, q8Input,
                               cudaGate + (size_t)j * inter * 2, hidden, inter * 2);
    }

    Q4CudaSwiglu(gateOutput, w1);

    block_q8_1 *q8W1 = (block_q8_1*)Q4CudaMalloc(Q4MoeGGUFQ8Bytes(topk, inter));
    quantize_row_q8_1_cuda(cudaW1, q8W1, inter, topk, 1, inter, GGML_TYPE_Q8_1, nullptr);
    for (int j = 0; j < topk; j++) {
        Q4MoeGGUFMatMulQ8((ggml_type)downs[j]->ggmlType, downs[j]->cudaData,
                               q8W1 + (size_t)j * (inter / QK8_1),
                               cudaDown + (size_t)j * hidden, inter, hidden);
    }

    const float *cudaScores = scores;
    float *ownedCudaScores = nullptr;
    if (!scoresOnCuda) {
        ownedCudaScores = (float*)Q4CudaMalloc((size_t)topk * sizeof(float));
        Q4CudaCopyFromHostToDevice(ownedCudaScores, (void*)scores, (size_t)topk * sizeof(float));
        cudaScores = ownedCudaScores;
    }

    int threadPerBlock = 256;
    Q4MoeGGUFReduceKernel<T><<<(hidden - 1) / threadPerBlock + 1, threadPerBlock>>>(
        cudaDown, cudaOutput, cudaScores, topk, hidden);

    Q4CudaFinishInput(input, cudaInput);
    Q4CudaFinishOutput(output, cudaOutput);

    if (ownedCudaScores != nullptr) {
        Q4CudaFree(ownedCudaScores);
    }
    Q4CudaFree(q8W1);
    Q4CudaFree(q8Input);
    return true;
}

bool Q4CudaFloatMergeMOEGGUFBatch1(const q4core::Data &input, q4core::Data &w1,
                                        q4core::Data &output, q4core::Data **gateups,
                                        q4core::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter) {
    return Q4CudaTypedMergeMOEGGUFBatch1<float>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

bool Q4CudaHalfMergeMOEGGUFBatch1(const q4core::Data &input, q4core::Data &w1,
                                       q4core::Data &output, q4core::Data **gateups,
                                       q4core::Data **downs, const float *scores,
                                       bool scoresOnCuda, int topk, int hidden, int inter) {
    return Q4CudaTypedMergeMOEGGUFBatch1<half>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}

bool Q4CudaBFloat16MergeMOEGGUFBatch1(const q4core::Data &input, q4core::Data &w1,
                                           q4core::Data &output, q4core::Data **gateups,
                                           q4core::Data **downs, const float *scores,
                                           bool scoresOnCuda, int topk, int hidden, int inter) {
    return Q4CudaTypedMergeMOEGGUFBatch1<__nv_bfloat16>(
        input, w1, output, gateups, downs, scores, scoresOnCuda, topk, hidden, inter);
}
