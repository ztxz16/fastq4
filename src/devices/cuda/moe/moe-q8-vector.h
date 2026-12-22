#pragma once
#include <cstdint>
#include <cstddef>

struct Q4CudaMoeGGUFCacheView;
struct Q4CudaMoeStageEvents;

namespace q4_gguf_moe {
inline constexpr int MaxVectorRoutes = 64;

constexpr bool SupportsVector(int rows, int topk, int hidden, int inter) {
    return rows > 0 && topk > 0 && rows <= MaxVectorRoutes / topk &&
        hidden == 2048 && (inter == 256 || inter == 512);
}

// Canonical Q8_0, no extra weight storage. Group by local expert ID for
// resident tables, by physical slot for streaming/NUMA caches.
struct VectorBatch {
    const float *input;
    float *gate;
    void *out;
    float *partial;
    const int *indices;
    const float *scores;
    int rows, topk, hidden, inter;
    void *scratch;
    size_t bytes;
    const uint8_t *const *weights = nullptr;
    int experts = 0;
    const float *shared = nullptr;
    bool halfOutput = false;
    int region = -1;
};

size_t VectorScratch(int rows, int topk, int hidden);
bool VectorProject(const VectorBatch &batch, const Q4CudaMoeGGUFCacheView *cache = nullptr,
                   const Q4CudaMoeStageEvents *events = nullptr);
} // namespace q4_gguf_moe
