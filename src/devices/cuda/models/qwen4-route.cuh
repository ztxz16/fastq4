#pragma once
#include <cstdint>
#include <cuda_fp16.h>

namespace fastllm::qwen4 {
struct alignas(16) Sm70MoeRouteMeta {
    float routerPartials[8][8 * 256]; // Split-K<=8 router logit partials (64 KB)
    alignas(16) half inputHalf[8][2048]; // L2-cached FP16 copy of input for W13 (32 KB)
    float sharedGateProb[8];          // sigmoid(input @ shared_gate_w^T)
    int32_t uniqueExperts[64];        // active unique expert IDs (<= 64)
    int32_t uniqueOffsets[65];        // CSR offsets into routeTokens / routeScores
    int32_t routeTokens[64];          // token index (0..rows-1) for grouped route pos
    float routeScores[64];            // normalized weight for grouped route pos
    int32_t rowTopIds[64];            // per-row top-8 expert IDs written by Last8 parallel CTAs
    float rowTopScores[64];           // per-row top-8 softmax weights written by Last8 parallel CTAs
    int32_t numUnique;                // number of unique active experts (<= 64)
    int32_t downCount;                // gate/up batches reused by FP8-shared down
    int32_t pad[2];
    // Local offsets for each expert. Adjacent tiles can share a W13 fetch
    // without changing W2 reduction order or the per-request slot layout.
    int spans[256];
};

// One item describes the eight-or-fewer routes that already shared a W13
// load. Preserve the original token and score for every route, including
// partial tiles. The producer and consumer run on the same CUDA stream.
struct Fp8DownJob {
    int expert, count;
    int slots[8];
};

__device__ __forceinline__ Fp8DownJob *DownJobs(Sm70MoeRouteMeta *head) {
    // Router partials have been consumed before the gate/up launch.
    static_assert(sizeof(Fp8DownJob) * 64 * 8 <= sizeof(head->routerPartials));
    return reinterpret_cast<Fp8DownJob *>(head->routerPartials);
}

} // namespace fastllm::qwen4
