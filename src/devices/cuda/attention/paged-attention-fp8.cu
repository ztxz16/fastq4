#include "paged-attention-kernels.cuh"

#if defined(FASTQ4_ENABLE_FLASHINFER)
FASTQ4_INSTANTIATE_PAGED_ATTENTION(half, __nv_fp8_e4m3)
FASTQ4_INSTANTIATE_PAGED_ATTENTION(__nv_bfloat16, __nv_fp8_e4m3)
#endif
