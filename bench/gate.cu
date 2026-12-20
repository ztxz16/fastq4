#include "qwen4-gate.cuh"

// Only this module needs rebuilding while changing the routed gate kernel.
extern "C" cudaError_t fastq4GateV1(uint8_t **weights, void *metadata, void *output,
                                     size_t bytes, cudaStream_t stream) {
    using namespace fastllm::qwen4;
    if (bytes != sizeof(Sm70MoeRouteMeta)) return cudaErrorInvalidValue;
    launchSharedFp8Gate<4>(weights, static_cast<Sm70MoeRouteMeta *>(metadata),
                           static_cast<half *>(output), 1, stream);
    return cudaGetLastError();
}
