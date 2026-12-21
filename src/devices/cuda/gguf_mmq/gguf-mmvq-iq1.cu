#include "gguf-mmvq-kernels.cuh"

namespace q4_gguf_mmq {
#include "gguf-mmq-iq1.cuh"

void ensure_extended_iq1s_grid(cudaStream_t stream) {
    ensure_iq1s_grid(stream);
}

FASTQ4_INSTANTIATE_EXTENDED_MMVQ(GGML_TYPE_IQ1_S)
FASTQ4_INSTANTIATE_EXTENDED_MMVQ(GGML_TYPE_IQ1_M)
FASTQ4_INSTANTIATE_EXTENDED_MMVQ_STORES(GGML_TYPE_IQ1_M)
} // namespace q4_gguf_mmq
