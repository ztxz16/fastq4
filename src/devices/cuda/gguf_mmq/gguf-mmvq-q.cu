#include "gguf-mmvq-kernels.cuh"

namespace q4_gguf_mmq {
FASTQ4_INSTANTIATE_EXTENDED_MMVQ(GGML_TYPE_Q4_0)
FASTQ4_INSTANTIATE_EXTENDED_MMVQ(GGML_TYPE_Q4_1)
} // namespace q4_gguf_mmq
