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

namespace {
__global__ void filterLogits(const float *in, float *out, int count, const uint8_t *blocked, int mask) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < count) out[j] = (blocked[j] & mask) || !isfinite(in[j]) ? -CUDART_INF_F : in[j];
}
}
cudaError_t fastq4Filter(const float *in, float *out, int count, const uint8_t *blocked, int mask) {
    filterLogits<<<(count+255)/256, 256, 0, cudaStreamPerThread>>>(in, out, count, blocked, mask);
    return cudaGetLastError();
}
namespace {
__global__ void confidencePart(const float *logits, int n, const int *answer, float *partial) {
    __shared__ float sums[lanes];
    const int t = threadIdx.x;
    float value = 0;
    const int winner = *answer;
    const float peak = winner >= 0 && winner < n ? logits[winner] : 0.f;
    for (int j = blockIdx.x * lanes + t; j < n; j += lanes*lanes) value += __expf(logits[j]-peak);
    sums[t] = value;
    for (int i = lanes/2; i; i >>= 1) {
        __syncthreads();
        if (t < i) sums[t] += sums[t+i];
    }
    if (!t) partial[blockIdx.x] = sums[0];
}
__global__ void confidenceFinal(float *sums) {
    for (int i = lanes/2; i; i >>= 1) {
        if (threadIdx.x < i) sums[threadIdx.x] += sums[threadIdx.x + i];
        __syncthreads();
    }
    if (!threadIdx.x) sums[0] = 1.f/sums[0];
}
}
cudaError_t fastq4Confidence(const float *logits, int count, int *answer, float *scratch) {
    confidencePart<<<lanes, lanes, 0, cudaStreamPerThread>>>(logits, count, answer, scratch);
    confidenceFinal<<<1, lanes, 0, cudaStreamPerThread>>>(scratch);
    return cudaGetLastError();
}
