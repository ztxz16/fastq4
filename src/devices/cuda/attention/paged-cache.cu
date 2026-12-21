#include "devices/cuda/tensor_ops.cuh"
#include "attention-common.cuh"
#include "packed-page-table.cuh"

template <typename Launch>
static bool Q4DispatchPagedCacheCopyTypes(
        q4core::DataType srcType, q4core::DataType dstType, Launch launch) {
    auto dispatchDst = [&](auto *src) {
        switch (dstType) {
            case q4core::DataType::FLOAT32: launch(src, (float*)nullptr); break;
            case q4core::DataType::FLOAT16: launch(src, (half*)nullptr); break;
            case q4core::DataType::BFLOAT16: launch(src, (__nv_bfloat16*)nullptr); break;
            case q4core::DataType::FP8_E4M3: launch(src, (__nv_fp8_e4m3*)nullptr); break;
            case q4core::DataType::FP4_E2M1: launch(src, (uint8_t*)nullptr); break;
            default: return false;
        }
        return true;
    };
    switch (srcType) {
        case q4core::DataType::FLOAT32: return dispatchDst((float*)nullptr);
        case q4core::DataType::FLOAT16: return dispatchDst((half*)nullptr);
        case q4core::DataType::BFLOAT16: return dispatchDst((__nv_bfloat16*)nullptr);
        default: return false;
    }
}

// input: [numHeads, seqLen, headDim], pagedData: [maxPages, pageLen, numHeads, headDim]
template <typename SrcT, typename DstT, int THREAD_PER_BLOCK>
__global__ void Q4PagedCacheCopyKernel(
    uint8_t *pagedData,      // dst: [maxPages, pageLen, numHeads, headDim]
    int pageIdx,             // target page index
    int pageLen,             // page length
    int numHeads,            // number of heads
    int headDim,             // head dimension
    uint8_t *inputData,      // src: [numHeads, seqLen, headDim]
    int seqLen,              // input sequence length
    int inputOffset,         // offset in input sequence
    int copyLen,             // number of tokens to copy
    int pageOffset           // offset in target page (where to start writing)
) {
    // Calculate the linear index for this thread
    // Each thread handles one element: (head, token, dim)
    int totalElements = numHeads * copyLen * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= totalElements) {
        return;
    }

    // Decompose linear index into (head, token, dim)
    int head = idx / (copyLen * headDim);
    int remainder = idx % (copyLen * headDim);
    int token = remainder / headDim;
    int dim = remainder % headDim;

    // Calculate source address: input[head, inputOffset + token, dim]
    // input layout: [numHeads, seqLen, headDim]
    // For input[head, token_idx, dim] where token_idx = inputOffset + token:
    // srcOffset = head * (seqLen * headDim * unitSize) + token_idx * (headDim * unitSize) + dim * unitSize
    const SrcT *src = (const SrcT*)inputData;
    DstT *dst = (DstT*)pagedData;
    int srcOffset = head * seqLen * headDim + (inputOffset + token) * headDim + dim;

    // Calculate destination address: pagedData[pageIdx, pageOffset + token, head, dim]
    // pagedData layout: [maxPages, pageLen, numHeads, headDim]
    int pageStride = pageLen * numHeads * headDim;
    int tokenStride = numHeads * headDim;
    int headStride = headDim;
    int dstOffset = pageIdx * pageStride + (pageOffset + token) * tokenStride + head * headStride + dim;
    Q4WritePagedKV(dst, src + srcOffset, dstOffset, pageStride);
}

template <typename SrcT, typename DstT>
static void Q4CudaPagedCacheCopyTyped(
    uint8_t *pagedData,
    int pageIdx,
    int pageLen,
    int numHeads,
    int headDim,
    uint8_t *inputData,
    int seqLen,
    int inputOffset,
    int copyLen,
    int pageOffset) {
    int totalElements = numHeads * copyLen * headDim;
    if (totalElements == 0) {
        return;
    }

    const int THREAD_PER_BLOCK = 256;
    int numBlocks = (totalElements + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;

    Q4PagedCacheCopyKernel<SrcT, DstT, THREAD_PER_BLOCK><<<numBlocks, THREAD_PER_BLOCK>>>(
        pagedData, pageIdx, pageLen, numHeads, headDim,
        inputData, seqLen, inputOffset, copyLen, pageOffset
    );

    DeviceSync();
}

// Host function to launch the kernel
void Q4CudaPagedCacheCopy(
    uint8_t *pagedData,
    int pageIdx,
    int pageLen,
    int numHeads,
    int headDim,
    q4core::DataType dstType,
    uint8_t *inputData,
    q4core::DataType srcType,
    int seqLen,
    int inputOffset,
    int copyLen,
    int pageOffset) {
    bool supported = Q4DispatchPagedCacheCopyTypes(srcType, dstType, [&](auto *src, auto *dst) {
        using SrcT = std::remove_pointer_t<decltype(src)>;
        using DstT = std::remove_pointer_t<decltype(dst)>;
        Q4CudaPagedCacheCopyTyped<SrcT, DstT>(
            pagedData, pageIdx, pageLen, numHeads, headDim,
            inputData, seqLen, inputOffset, copyLen, pageOffset);
    });
    q4core::Q4Check(supported, "Q4CudaPagedCacheCopy: unsupported src/dst type.\n");
}

static constexpr int FASTQ4_PAGED_CACHE_COPY_MULTI_MAX_PAGES = 256;

struct Q4PagedCacheCopyPageList {
    int pageIdx[FASTQ4_PAGED_CACHE_COPY_MULTI_MAX_PAGES];
};

// Copy a head-major sequence into multiple (possibly non-contiguous) cache
// pages in one launch.  The compact page list is passed as a kernel argument,
// avoiding a temporary H2D metadata copy for the common chunked-prefill path.
template <typename SrcT, typename DstT>
__global__ void Q4PagedCacheCopyMultiPageKernel(
    uint8_t *pagedData,
    Q4PagedCacheCopyPageList pageList,
    int pageCount,
    int firstPageOffset,
    int pageLen,
    int numHeads,
    int headDim,
    uint8_t *inputData,
    int seqLen) {
    int totalElements = numHeads * seqLen * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalElements) {
        return;
    }

    int head = idx / (seqLen * headDim);
    int remainder = idx % (seqLen * headDim);
    int token = remainder / headDim;
    int dim = remainder % headDim;

    int firstPageCapacity = pageLen - firstPageOffset;
    int pageSlot;
    int pageOffset;
    if (token < firstPageCapacity) {
        pageSlot = 0;
        pageOffset = firstPageOffset + token;
    } else {
        int tailToken = token - firstPageCapacity;
        pageSlot = 1 + tailToken / pageLen;
        pageOffset = tailToken % pageLen;
    }
    if (pageSlot >= pageCount) {
        return;
    }

    const SrcT *src = (const SrcT*)inputData;
    DstT *dst = (DstT*)pagedData;
    int srcOffset = head * seqLen * headDim + token * headDim + dim;
    int pageStride = pageLen * numHeads * headDim;
    int tokenStride = numHeads * headDim;
    int dstOffset = pageList.pageIdx[pageSlot] * pageStride +
                    pageOffset * tokenStride + head * headDim + dim;
    Q4WritePagedKV(dst, src + srcOffset, dstOffset, pageStride);
}

template <typename SrcT, typename DstT>
static void Q4CudaPagedCacheCopyMultiPageTyped(
    uint8_t *pagedData,
    const Q4PagedCacheCopyPageList &pageList,
    int pageCount,
    int firstPageOffset,
    int pageLen,
    int numHeads,
    int headDim,
    uint8_t *inputData,
    int seqLen) {
    int totalElements = numHeads * seqLen * headDim;
    if (totalElements == 0) {
        return;
    }

    const int THREAD_PER_BLOCK = 256;
    int numBlocks = (totalElements + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;
    Q4PagedCacheCopyMultiPageKernel<SrcT, DstT>
        <<<numBlocks, THREAD_PER_BLOCK>>>(
            pagedData, pageList, pageCount, firstPageOffset, pageLen,
            numHeads, headDim, inputData, seqLen);
    DeviceSync();
}

bool Q4CudaPagedCacheCopyMultiPage(
    uint8_t *pagedData,
    const int *pageIdxHost,
    int pageCount,
    int firstPageOffset,
    int pageLen,
    int numHeads,
    int headDim,
    q4core::DataType dstType,
    uint8_t *inputData,
    q4core::DataType srcType,
    int seqLen) {
    if (pageIdxHost == nullptr || pageCount <= 0 ||
        pageCount > FASTQ4_PAGED_CACHE_COPY_MULTI_MAX_PAGES ||
        firstPageOffset < 0 || firstPageOffset >= pageLen) {
        return false;
    }

    Q4PagedCacheCopyPageList pageList = {};
    for (int i = 0; i < pageCount; i++) {
        pageList.pageIdx[i] = pageIdxHost[i];
    }

    bool supported = Q4DispatchPagedCacheCopyTypes(srcType, dstType, [&](auto *src, auto *dst) {
        using SrcT = std::remove_pointer_t<decltype(src)>;
        using DstT = std::remove_pointer_t<decltype(dst)>;
        Q4CudaPagedCacheCopyMultiPageTyped<SrcT, DstT>(
            pagedData, pageList, pageCount, firstPageOffset, pageLen,
            numHeads, headDim, inputData, seqLen);
    });
    q4core::Q4Check(supported, "Q4CudaPagedCacheCopyMultiPage: unsupported src/dst type.\n");
    return true;
}

namespace {
    template <typename SrcT, typename DstT>
    __global__ void Q4PagedCacheAppendPackedBatchKernel(
            DstT *pagedData,
            const int32_t *qSizes, const int32_t *pageSizes,
            const int32_t *pageIndexs, const int32_t *baseTokenLens,
            int batch, int totalTokens, int pageLen,
            int numHeads, int headDim, const SrcT *inputData) {
        int64_t totalElements =
            (int64_t)numHeads * totalTokens * headDim;
        int64_t index =
            (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= totalElements) {
            return;
        }

        int dim = index % headDim;
        int64_t headToken = index / headDim;
        int token = headToken % totalTokens;
        int head = headToken / totalTokens;

        const int64_t slot = Q4PackedPageSlot(
            {qSizes, pageSizes, pageIndexs, baseTokenLens, batch, pageLen}, token);
        const int64_t pageStride = int64_t(pageLen) * numHeads * headDim;
        const int64_t dstIndex = (slot * numHeads + head) * headDim + dim;
        Q4WritePagedKV(pagedData, inputData + index, dstIndex, pageStride);
    }

    template <typename SrcT, typename DstT>
    static bool Q4CudaPagedCacheAppendPackedBatchTyped(
            uint8_t *pagedData,
            const int32_t *qSizes, const int32_t *pageSizes,
            const int32_t *pageIndexs, const int32_t *baseTokenLens,
            int batch, int totalTokens, int pageLen,
            int numHeads, int headDim, const uint8_t *inputData) {
        int64_t totalElements =
            (int64_t)numHeads * totalTokens * headDim;
        if (totalElements <= 0) {
            return true;
        }
        constexpr int threads = 256;
        int blocks = (int)((totalElements + threads - 1) / threads);
        cudaError_t pendingState = cudaGetLastError();
        if (pendingState != cudaSuccess) {
            std::fprintf(stderr,
                         "[fastq4] packed paged-cache append got a stale "
                         "CUDA error before launch: cuda=%d (%s), batch=%d "
                         "tokens=%d heads=%d dim=%d.\n",
                         (int)pendingState, cudaGetErrorString(pendingState),
                         batch, totalTokens, numHeads, headDim);
            std::fflush(stderr);
            Q4CudaSetThreadError();
            return false;
        }
        Q4PagedCacheAppendPackedBatchKernel<SrcT, DstT>
            <<<blocks, threads, 0, cudaStreamPerThread>>>(
                (DstT*)pagedData, qSizes, pageSizes, pageIndexs,
                baseTokenLens, batch, totalTokens, pageLen,
                numHeads, headDim, (const SrcT*)inputData);
        cudaError_t state = cudaGetLastError();
        if (state != cudaSuccess) {
            std::fprintf(stderr,
                         "[fastq4] packed paged-cache append launch failed: "
                         "cuda=%d (%s), batch=%d tokens=%d heads=%d dim=%d.\n",
                         (int)state, cudaGetErrorString(state), batch,
                         totalTokens, numHeads, headDim);
            std::fflush(stderr);
            Q4CudaSetThreadError();
            return false;
        }
        DeviceSync();
        return true;
    }
}

bool Q4CudaPagedCacheAppendPackedBatch(
        uint8_t *pagedData,
        const int32_t *qSizes, const int32_t *pageSizes,
        const int32_t *pageIndexs, const int32_t *baseTokenLens,
        int batch, int totalTokens, int pageLen, int numHeads, int headDim,
        q4core::DataType dstType, const uint8_t *inputData,
        q4core::DataType srcType) {
    if (pagedData == nullptr || qSizes == nullptr || pageSizes == nullptr ||
        pageIndexs == nullptr || baseTokenLens == nullptr ||
        inputData == nullptr || batch <= 0 || totalTokens <= 0 ||
        pageLen <= 0 || numHeads <= 0 || headDim <= 0) {
        return false;
    }

    bool success = false;
    bool supported = Q4DispatchPagedCacheCopyTypes(srcType, dstType, [&](auto *src, auto *dst) {
        using SrcT = std::remove_pointer_t<decltype(src)>;
        using DstT = std::remove_pointer_t<decltype(dst)>;
        success = Q4CudaPagedCacheAppendPackedBatchTyped<SrcT, DstT>(
            pagedData, qSizes, pageSizes, pageIndexs, baseTokenLens,
            batch, totalTokens, pageLen, numHeads, headDim, inputData);
    });
    if (!supported) {
        std::fprintf(stderr,
                     "[fastq4] packed paged-cache append unsupported dtype: src=%d dst=%d.\n",
                     (int)srcType, (int)dstType);
        std::fflush(stderr);
    }
    return success;
}

__global__ void Q4PreparePagedBatchParamsSingleKernel(
    int32_t *qSizes,
    int32_t *pageSizes,
    int32_t *pageIndexs,
    int32_t *lastPageLens,
    Q4PagedCacheCopyPageList pageList,
    int pageIndexCount,
    int totalPages,
    int qSize,
    int lastPageLen) {
    int idx = threadIdx.x;
    if (idx < pageIndexCount) {
        pageIndexs[idx] = pageList.pageIdx[idx];
    }
    if (idx == 0) {
        qSizes[0] = 0;
        qSizes[1] = qSize;
        pageSizes[0] = 0;
        pageSizes[1] = totalPages;
        lastPageLens[0] = lastPageLen;
    }
}

bool Q4CudaPreparePagedBatchParamsSingle(
    int32_t *qSizes,
    int32_t *pageSizes,
    int32_t *pageIndexs,
    int32_t *lastPageLens,
    const int *pageIdxHost,
    int pageIndexCount,
    int totalPages,
    int qSize,
    int lastPageLen) {
    if (qSizes == nullptr || pageSizes == nullptr || pageIndexs == nullptr ||
        lastPageLens == nullptr || pageIdxHost == nullptr ||
        pageIndexCount <= 0 ||
        pageIndexCount > FASTQ4_PAGED_CACHE_COPY_MULTI_MAX_PAGES) {
        return false;
    }

    Q4PagedCacheCopyPageList pageList = {};
    for (int i = 0; i < pageIndexCount; i++) {
        pageList.pageIdx[i] = pageIdxHost[i];
    }
    Q4PreparePagedBatchParamsSingleKernel<<<1, 256>>>(
        qSizes, pageSizes, pageIndexs, lastPageLens, pageList,
        pageIndexCount, totalPages, qSize, lastPageLen);
    DeviceSync();
    return true;
}

// Upstream #722: the pageable H2D copies of the paged batch parameters hold
// the CUDA driver lock while the DMA completes; past the 256-page boundary
// that window overlaps the peer rank's allocation/collective submission and
// can deadlock a long-context prefill.  Carry the values in kernel parameters
// instead: no blocking copy, and the launch is capturable by a CUDA Graph.
constexpr int kQ4PagedIntParamsMaxSmall = 64;
constexpr int kQ4PagedIntParamsChunkPages = 512;
constexpr int kQ4PagedIntParamsMaxPages = 4096;

template <int MaxPages>
struct Q4PagedIntParamsList {
    int32_t qSizes[kQ4PagedIntParamsMaxSmall];
    int32_t pageSizes[kQ4PagedIntParamsMaxSmall];
    int32_t lastPageLens[kQ4PagedIntParamsMaxSmall];
    int32_t pageIdx[MaxPages];
};

// Leave space for pointer/count arguments on pre-Volta and older toolchains.
// Bounded launches also work in fat binaries containing both sm_60 and sm_75.
static_assert(sizeof(Q4PagedIntParamsList<kQ4PagedIntParamsChunkPages>)
                  + 128 <= 4096, "Paged upload kernel exceeds legacy parameter space");

template <int MaxPages>
__global__ void Q4UploadPagedIntParamsKernel(
        int32_t *qSizes, int qSizesCount,
        int32_t *pageSizes, int pageSizesCount,
        int32_t *pageIndexs, int pageIndexsCount,
        int32_t *lastPageLens, int lastPageLensCount,
        Q4PagedIntParamsList<MaxPages> values) {
    const int total = qSizesCount + pageSizesCount + pageIndexsCount +
                      lastPageLensCount;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        if (i < qSizesCount) {
            qSizes[i] = values.qSizes[i];
        } else if (i < qSizesCount + pageSizesCount) {
            const int j = i - qSizesCount;
            pageSizes[j] = values.pageSizes[j];
        } else if (i < qSizesCount + pageSizesCount + pageIndexsCount) {
            const int j = i - qSizesCount - pageSizesCount;
            pageIndexs[j] = values.pageIdx[j];
        } else {
            const int j = i - qSizesCount - pageSizesCount - pageIndexsCount;
            lastPageLens[j] = values.lastPageLens[j];
        }
    }
}

template <int MaxPages>
static bool UploadPagedIntParamsKernel(
        int32_t *qSizes, int qSizesCount,
        int32_t *pageSizes, int pageSizesCount,
        int32_t *pageIndexs, int pageIndexsCount,
        int32_t *lastPageLens, int lastPageLensCount,
        const int *qSizesHost, const int *pageSizesHost,
        const int *pageIndexsHost, const int *lastPageLensHost) {
    Q4PagedIntParamsList<MaxPages> values = {};
    for (int i = 0; i < qSizesCount; i++) {
        values.qSizes[i] = qSizesHost[i];
    }
    for (int i = 0; i < pageSizesCount; i++) {
        values.pageSizes[i] = pageSizesHost[i];
    }
    for (int i = 0; i < pageIndexsCount; i++) {
        values.pageIdx[i] = pageIndexsHost[i];
    }
    for (int i = 0; i < lastPageLensCount; i++) {
        values.lastPageLens[i] = lastPageLensHost[i];
    }
    Q4UploadPagedIntParamsKernel<MaxPages><<<1, 256>>>(
        qSizes, qSizesCount, pageSizes, pageSizesCount,
        pageIndexs, pageIndexsCount, lastPageLens, lastPageLensCount,
        values);
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaUploadPagedIntParams(
        int32_t *qSizes, int qSizesCount,
        int32_t *pageSizes, int pageSizesCount,
        int32_t *pageIndexs, int pageIndexsCount,
        int32_t *lastPageLens, int lastPageLensCount,
        const int *qSizesHost, const int *pageSizesHost,
        const int *pageIndexsHost, const int *lastPageLensHost) {
    if (qSizes == nullptr || pageSizes == nullptr || pageIndexs == nullptr ||
        qSizesCount <= 0 ||
        qSizesCount > kQ4PagedIntParamsMaxSmall ||
        pageSizesCount <= 0 ||
        pageSizesCount > kQ4PagedIntParamsMaxSmall ||
        lastPageLensCount < 0 ||
        lastPageLensCount > kQ4PagedIntParamsMaxSmall ||
        pageIndexsCount < 0 ||
        pageIndexsCount > kQ4PagedIntParamsMaxPages ||
        (qSizesCount > 0 && qSizesHost == nullptr) ||
        (pageSizesCount > 0 && pageSizesHost == nullptr) ||
        (pageIndexsCount > 0 && pageIndexsHost == nullptr) ||
        (lastPageLensCount > 0 &&
         (lastPageLens == nullptr || lastPageLensHost == nullptr))) {
        return false;
    }
    // Launch only small by-value parameter lists. This preserves capture and
    // avoids pageable H2D copies without requiring large kernel-argument support.
    // Metadata is written once; following launches upload disjoint page chunks.
    bool uploaded = true;
    if (pageIndexsCount <= 256) {
        uploaded = UploadPagedIntParamsKernel<256>(
            qSizes, qSizesCount, pageSizes, pageSizesCount, pageIndexs,
            pageIndexsCount, lastPageLens, lastPageLensCount, qSizesHost,
            pageSizesHost, pageIndexsHost, lastPageLensHost);
    } else {
        for (int offset = 0; offset < pageIndexsCount;
             offset += kQ4PagedIntParamsChunkPages) {
            const bool first = offset == 0;
            const int count = std::min(kQ4PagedIntParamsChunkPages,
                                       pageIndexsCount - offset);
            uploaded = UploadPagedIntParamsKernel<kQ4PagedIntParamsChunkPages>(
                qSizes, first ? qSizesCount : 0,
                pageSizes, first ? pageSizesCount : 0,
                pageIndexs + offset, count,
                lastPageLens, first ? lastPageLensCount : 0,
                qSizesHost, pageSizesHost, pageIndexsHost + offset,
                lastPageLensHost);
            if (!uploaded) {
                break;
            }
        }
    }
    if (!uploaded) {
        return false;
    }
    // Honor debug synchronization once after all launches, outside capture.
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess) {
        return false;
    }
    if (capture == cudaStreamCaptureStatusNone) {
        DeviceSync();
    }
    return true;
}

// CUDA kernel for batch copying data from input to paged KV cache
// input: [batch, numHeads, headDim], pagedData: [maxPages, pageLen, numHeads, headDim]
// Each batch has 1 token, so we copy [numHeads, headDim] for each batch
template <typename SrcT, typename DstT, int THREAD_PER_BLOCK>
__global__ void Q4PagedCacheCopyBatchKernel(
    uint8_t *pagedData,         // dst: [maxPages, pageLen, numHeads, headDim]
    int32_t *pageIdxArray,      // page index for each batch [batch]
    int32_t *pageOffsetArray,   // page offset for each batch [batch]
    int pageLen,                // page length
    int batch,                  // number of batches
    int numHeads,               // number of heads
    int headDim,                // head dimension
    uint8_t *inputData          // src: [batch, numHeads, headDim]
) {
    // Calculate the linear index for this thread
    // Each thread handles one element: (batch, head, dim)
    int totalElements = batch * numHeads * headDim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= totalElements) {
        return;
    }

    // Decompose linear index into (batch, head, dim)
    int b = idx / (numHeads * headDim);
    int remainder = idx % (numHeads * headDim);
    int h = remainder / headDim;
    int d = remainder % headDim;

    // Get page index and offset for this batch
    int pageIdx = pageIdxArray[b];
    int pageOffset = pageOffsetArray[b];

    // Calculate source address: input[b, h, d]
    // input layout: [batch, numHeads, headDim]
    const SrcT *src = (const SrcT*)inputData;
    DstT *dst = (DstT*)pagedData;
    int srcOffset = b * numHeads * headDim + h * headDim + d;

    // Calculate destination address: pagedData[pageIdx, pageOffset, h, d]
    // pagedData layout: [maxPages, pageLen, numHeads, headDim]
    int pageStride = pageLen * numHeads * headDim;
    int tokenStride = numHeads * headDim;
    int headStride = headDim;
    int dstOffset = pageIdx * pageStride + pageOffset * tokenStride + h * headStride + d;
    Q4WritePagedKV(dst, src + srcOffset, dstOffset, pageStride);
}

template <typename SrcT, typename DstT>
static void Q4CudaPagedCacheCopyBatchTyped(
    uint8_t *pagedData,
    int32_t *pageIdxArray,
    int32_t *pageOffsetArray,
    int pageLen,
    int batch,
    int numHeads,
    int headDim,
    uint8_t *inputData,
    bool sync) {
    int totalElements = batch * numHeads * headDim;
    if (totalElements == 0) {
        return;
    }

    const int THREAD_PER_BLOCK = 256;
    int numBlocks = (totalElements + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;

    Q4PagedCacheCopyBatchKernel<SrcT, DstT, THREAD_PER_BLOCK><<<numBlocks, THREAD_PER_BLOCK>>>(
        pagedData, pageIdxArray, pageOffsetArray, pageLen, batch, numHeads, headDim, inputData
    );

    if (sync) {
        DeviceSync();
    }
}

// Host function to launch the batch kernel
void Q4CudaPagedCacheCopyBatch(
    uint8_t *pagedData,
    int32_t *pageIdxArray,
    int32_t *pageOffsetArray,
    int pageLen,
    int batch,
    int numHeads,
    int headDim,
    q4core::DataType dstType,
    uint8_t *inputData,
    q4core::DataType srcType,
    bool sync) {
    bool supported = Q4DispatchPagedCacheCopyTypes(srcType, dstType, [&](auto *src, auto *dst) {
        using SrcT = std::remove_pointer_t<decltype(src)>;
        using DstT = std::remove_pointer_t<decltype(dst)>;
        Q4CudaPagedCacheCopyBatchTyped<SrcT, DstT>(
            pagedData, pageIdxArray, pageOffsetArray, pageLen,
            batch, numHeads, headDim, inputData, sync);
    });
    q4core::Q4Check(supported, "Q4CudaPagedCacheCopyBatch: unsupported src/dst type.\n");
}
