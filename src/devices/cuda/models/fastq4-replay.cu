#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
constexpr int lanes = 256;
struct Winner { float score; int token; };

__device__ Winner best(Winner a, Winner b) {
    return b.score > a.score || (a.score == b.score && b.token < a.token) ? b : a;
}

template<bool finish>
__global__ void reduce(const float *logits, int count, Winner *scratch, int *answer, const uint8_t *blocked, int mask) {
    __shared__ Winner tile[lanes];
    const int i = threadIdx.x;
    Winner w = {-CUDART_INF_F, 0x7fffffff};
    if (finish) w = scratch[i];
    else for (int j = blockIdx.x * lanes + i; j < count; j += lanes * lanes)
        if (!(blocked[j] & mask)) w = best(w, {logits[j], j});
    tile[i] = w;
    for (int n = lanes / 2; n; n /= 2) {
        __syncthreads();
        if (i < n) tile[i] = best(tile[i], tile[i+n]);
    }
    if (!i) {
        if (finish) *answer = tile[0].token;
        else scratch[blockIdx.x] = tile[0];
    }
}
}

cudaError_t fastq4Greedy(const float *logits, int count, void *scratch, int *answer, const uint8_t *blocked, int mask) {
    static_assert(sizeof(Winner) * lanes <= 2048);
    auto *w = static_cast<Winner *>(scratch);
    reduce<false><<<lanes, lanes, 0, cudaStreamPerThread>>>(logits, count, w, answer, blocked, mask);
    reduce<true><<<1, lanes, 0, cudaStreamPerThread>>>(logits, count, w, answer, blocked, mask);
    return cudaGetLastError();
}
