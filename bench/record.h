#pragma once
#include "qwen4-route.cuh"
#include <cuda_runtime.h>
#include <cstdlib>

namespace fastq4::bench {
using Meta = fastllm::qwen4::Sm70MoeRouteMeta;
constexpr int gateBytes = 1024 * 2048 / 16 * 9 + 128;
// One serial stream, one slot per request shape, allocated before warmup.
// Never serialize host or device pointers.
struct Record {
    Meta meta;
    half output[64 * 512];
    uint8_t *weights[256];
};
extern Record *slots;
inline void recordGate(int rows, Meta *meta, half *out, uint8_t **weights, cudaStream_t stream) {
    if (rows < 1 || rows > 8 || !slots) return;
    auto &dst = slots[rows-1];
    if (cudaMemcpyAsync(&dst.meta, meta, sizeof(Meta), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(dst.output, out, rows*8*512*sizeof(half), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(dst.weights, weights, sizeof(dst.weights), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        std::abort();
}
}
