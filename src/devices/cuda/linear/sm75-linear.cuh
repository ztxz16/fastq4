#pragma once

#include "cuda_common.cuh"
#include <cuda_fp16.h>

namespace q4_sm75 {

// Contiguous small batches, FP16 input and output with FP32 accumulation.
struct DraftGroup {
    const half *weight[5];
    half *output[5];
};
bool TryDraftGroup(const half *input, DraftGroup group, int count, int rows, int columns, int inner);
bool TryDraftLinear(const half *input, const half *weight, half *output, int rows, int columns, int inner);
bool TryNvfp4DraftHead(const half *input, const uint32_t *weight, const uint8_t *scales,
                       const float *globalScale, half *output, int rows, int columns, int inner);

// The draft only needs packed values, block scales and the tensor scale.
// No Marlin locks or FP16 backing allocation survive preparation.
inline size_t DraftBytes(int columns, int inner) {
    return size_t(columns) * inner / 16 * 9 + 16;
}
bool CanPackDraft();
void DraftGroupGemm(const half *input, DraftGroup group, float *partials,
                    int groups, int rows, int columns, int inner);
bool PackDraft(const half *source, void *packed, int columns, int inner);
void DraftGemm(const half *input, const void *packed, half *output, float *partials,
               int rows, int columns, int inner, bool shardedHead = false);

// Every split writes its own FP32 plane. Reducing in split order makes replay
// independent of CTA scheduling. The capture pool owns captured addresses.
class SplitPartials {
    void *data = nullptr;
public:
    SplitPartials() = default;
    SplitPartials(const SplitPartials &) = delete;
    SplitPartials &operator=(const SplitPartials &) = delete;
    bool Allocate(size_t values) {
        if (!Q4CudaGraphMemoryPoolActive() && Q4CudaGraphIsCapturing()) return false;
        return Q4CudaTryMalloc(&data, values * sizeof(float)) == FASTQ4_CUDA_TRY_MALLOC_SUCCESS;
    }
    float *Get() const { return static_cast<float *>(data); }
    ~SplitPartials() {
        if (data && !Q4CudaFreeAfterStream(data, cudaStreamPerThread)) Q4CudaFree(data);
    }
};

template <int Splits>
__device__ __forceinline__ float SumSplits(const float *partials, int stride, int index) {
    float sum = partials[index];
#pragma unroll
    for (int s = 1; s < Splits; ++s) sum += partials[s * stride + index];
    return sum;
}

__device__ __forceinline__ void Mma(float &d0, float &d1, float &d2, float &d3,
                                    uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(b));
#endif
}

} // namespace q4_sm75
