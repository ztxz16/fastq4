#include "gguf-t8-extended-dispatch.cuh"

namespace q4_gguf_small_mmvq {

bool DispatchExtendedT8(ggml_type type, int outputKind, int storeMode, const void *weights,
                        const block_q8_1 *input, void *output, int columns, int rows, int inputStride,
                        int outputStride, cudaStream_t stream) {
    if (rows < 4096)
        return false;
#define FASTQ4_EXTENDED_TYPE(T)                                                                             \
    case T:                                                                                                  \
        return DispatchOutput<T>(outputKind, storeMode, weights, input, output, columns, rows, inputStride,  \
                                 outputStride, stream)
    switch (type) {
        FASTQ4_EXTENDED_TYPE(GGML_TYPE_IQ2_S);
        FASTQ4_EXTENDED_TYPE(GGML_TYPE_IQ2_XS);
        FASTQ4_EXTENDED_TYPE(GGML_TYPE_IQ2_XXS);
        FASTQ4_EXTENDED_TYPE(GGML_TYPE_IQ3_S);
        FASTQ4_EXTENDED_TYPE(GGML_TYPE_Q2_K);
    default:
        return false;
    }
#undef FASTQ4_EXTENDED_TYPE
}
} // namespace q4_gguf_small_mmvq

// The MMQ-backed MMVQ units include small-mmvq.cuh inside their own namespace.
// Forward that entry point to the same instantiations instead of duplicating
// all extended kernels in the legacy MMQ compilation unit.
namespace q4_gguf_mmq::q4_gguf_small_mmvq {
bool DispatchExtendedT8(ggml_type type, int outputKind, int storeMode, const void *weights,
                        const block_q8_1 *input, void *output, int columns, int rows, int inputStride,
                        int outputStride, cudaStream_t stream) {
    return ::q4_gguf_small_mmvq::DispatchExtendedT8(type, outputKind, storeMode, weights, input, output,
                                                         columns, rows, inputStride, outputStride, stream);
}
} // namespace q4_gguf_mmq::q4_gguf_small_mmvq
