#include "gguf-mmq-kernels.cuh"

namespace q4_gguf_mmq {
#include "../moe/moe-gguf-q8.cuh"
#include "gguf-mmq-q2.cuh"
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_Q2_0)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_Q4_0)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_Q4_1)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_Q5_0)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_Q5_1)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_Q8_0)
} // namespace q4_gguf_mmq
