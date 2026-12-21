#include "gguf-mmq-kernels.cuh"

namespace q4_gguf_mmq {
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_IQ2_XXS)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_IQ2_XS)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_IQ2_S)
} // namespace q4_gguf_mmq
