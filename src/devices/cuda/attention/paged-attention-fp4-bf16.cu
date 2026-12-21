#include "paged-attention-kernels.cuh"

// FP4 KV storage; the query precision selects independent kernel instances.
#if defined(FASTQ4_ENABLE_FLASHINFER) && CUDA_VERSION >= 12080
FASTQ4_INSTANTIATE_PAGED_ATTENTION(__nv_bfloat16, __nv_fp4x2_e2m1)
#endif
