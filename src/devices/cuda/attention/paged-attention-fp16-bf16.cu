#include "paged-attention-kernels.cuh"

#if defined(FASTQ4_ENABLE_FLASHINFER)
FASTQ4_INSTANTIATE_PAGED_ATTENTION(half, half)
FASTQ4_INSTANTIATE_PAGED_ATTENTION(__nv_bfloat16, __nv_bfloat16)
#endif
