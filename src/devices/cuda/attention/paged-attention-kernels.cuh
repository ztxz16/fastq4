#pragma once
#include "paged-attention-params.cuh"

#ifdef FASTQ4_ENABLE_FLASHINFER
template <uint32_t CTA_TILE_Q, uint32_t HEAD_DIM, typename DType, typename Params>
static cudaError_t Q4DispatchPagedPrefillKernel(Params &prefill_params, DType *tmp_v, float *tmp_s,
                                                     bool enable_pdl, cudaStream_t stream) {
    return flashinfer::BatchPrefillWithPagedKVCacheDispatched<
        CTA_TILE_Q, HEAD_DIM, HEAD_DIM,
        flashinfer::PosEncodingMode::kNone, /*USE_FP16_QK_REDUCTION=*/false,
        flashinfer::MaskMode::kCausal, flashinfer::DefaultAttention<false, false, false, false>,
        Params>(prefill_params, tmp_v, tmp_s, enable_pdl, stream);
}

template <uint32_t HEAD_DIM, typename DType, typename Params>
static cudaError_t Q4DispatchPagedPrefillByCtaTile(long cta_tile_q, Params &prefill_params, DType *tmp_v,
                                                        float *tmp_s, bool enable_pdl, cudaStream_t stream,
                                                        const char *op_name) {
    switch (cta_tile_q) {
        case 16:
            return Q4DispatchPagedPrefillKernel<16, HEAD_DIM>(prefill_params, tmp_v, tmp_s, enable_pdl, stream);
        case 64:
            return Q4DispatchPagedPrefillKernel<64, HEAD_DIM>(prefill_params, tmp_v, tmp_s, enable_pdl, stream);
        case 128:
            return Q4DispatchPagedPrefillKernel<128, HEAD_DIM>(prefill_params, tmp_v, tmp_s, enable_pdl, stream);
        default:
            printf("%s: Unsupported cta_tile_q: %ld\n", op_name, cta_tile_q);
            return cudaErrorNotSupported;
    }
}

template <typename DType, typename Params>
cudaError_t Q4DispatchPagedPrefillByHeadDim(uint32_t head_dim, long cta_tile_q, Params &prefill_params,
                                                        DType *tmp_v, float *tmp_s, bool enable_pdl,
                                                        cudaStream_t stream, const char *op_name) {
    switch (head_dim) {
        case 128:
            return Q4DispatchPagedPrefillByCtaTile<128>(cta_tile_q, prefill_params, tmp_v, tmp_s, enable_pdl, stream, op_name);
        case 256:
            return Q4DispatchPagedPrefillByCtaTile<256>(cta_tile_q, prefill_params, tmp_v, tmp_s, enable_pdl, stream, op_name);
        default:
            printf("%s: Unsupported head_dim %u\n", op_name, head_dim);
            return cudaErrorNotSupported;
    }
}

// One definition per query/KV pair, shared by single-request and batched paths.
#define FASTQ4_INSTANTIATE_PAGED_ATTENTION(Q, KV) \
    template cudaError_t Q4DispatchPagedPrefillByHeadDim<Q, Q4PagedPrefillParams<Q, KV>>( \
        uint32_t, long, Q4PagedPrefillParams<Q, KV> &, Q *, float *, bool, cudaStream_t, const char *);
#endif
