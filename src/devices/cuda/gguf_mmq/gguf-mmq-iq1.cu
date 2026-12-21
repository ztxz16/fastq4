#include "gguf-mmq-kernels.cuh"

namespace q4_gguf_mmq {
#include "gguf-mmq-iq1.cuh"
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_IQ1_S)
FASTQ4_INSTANTIATE_MMQ(GGML_TYPE_IQ1_M)
} // namespace q4_gguf_mmq
