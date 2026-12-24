#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include "devices/cuda/fastq4-state.h"

namespace fastq4 {
namespace {
__global__ void saveState(VerifyLayout layout) {
    const int layer = blockIdx.y;
    const auto &entry = layout.entries[layer];
    const bool conv = layer < layout.conv;
    const int n = conv ? layout.convFloats : layout.ratio * layout.keyDim;
    auto *dst = static_cast<float *>(entry.backup);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        dst[i] = static_cast<const float *>(entry.state)[i];
    if (!conv && blockIdx.x == 0)
        for (int i = threadIdx.x; i < layout.ratio; i += blockDim.x)
            dst[n+i] = static_cast<const float *>(entry.positions)[i];
}

__global__ void repairTail(VerifyLayout layout, int tail, int committed) {
    const auto &entry = layout.entries[layout.conv + blockIdx.x];
    const auto *backup = static_cast<const float *>(entry.backup);
    const auto *keys = static_cast<const float *>(entry.raw);
    for (int i = threadIdx.x; i < tail * layout.keyDim; i += blockDim.x) {
        const int src = i + (committed-tail) * layout.keyDim;
        static_cast<float *>(entry.state)[i] = src < 0 ? backup[i] : keys[src];
    }
    for (int i = threadIdx.x; i < tail; i += blockDim.x) {
        const int src = i + committed-tail;
        static_cast<float *>(entry.positions)[i] =
            src < 0 ? backup[layout.ratio * layout.keyDim+i] : layout.positions[src];
    }
}
}

bool prepareVerifyState() {
    // Resolve both kernel entry points before sealing, also under lazy module loading.
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, saveState) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, repairTail) == cudaSuccess;
}
bool saveVerifyState(VerifyLayout layout) {
    saveState<<<dim3(16, layout.conv + layout.tails), 256, 0, cudaStreamPerThread>>>(layout);
    return cudaGetLastError() == cudaSuccess;
}
bool repairVerifyTail(VerifyLayout layout, int position, int committed) {
    const int tail = (position + committed) % layout.ratio;
    if (!tail || !layout.tails) return true;
    repairTail<<<layout.tails, 256, 0, cudaStreamPerThread>>>(layout, tail, committed);
    return cudaGetLastError() == cudaSuccess;
}
}

namespace {
constexpr int lanes = 256;
struct Winner { float score; int token; };

__device__ Winner best(Winner a, Winner b) {
    return b.score > a.score || (a.score == b.score && b.token < a.token) ? b : a;
}

template<bool finish>
__global__ void reduce(const float *logits, int count, Winner *scratch, int *answer, const uint8_t *blocked, int mask,
                       const int *masks) {
    logits += size_t(blockIdx.y)*count;
    scratch += blockIdx.y*lanes;
    if (masks) mask = masks[blockIdx.y];
    __shared__ Winner tile[lanes];
    const int i = threadIdx.x;
    Winner w = {-CUDART_INF_F, 0x7fffffff};
    if (finish) w = scratch[i];
    else for (int j = blockIdx.x * lanes + i; j < count; j += lanes * lanes)
        if (!mask || !(blocked[j] & mask)) w = best(w, {logits[j], j});
    tile[i] = w;
    for (int n = lanes / 2; n; n /= 2) {
        __syncthreads();
        if (i < n) tile[i] = best(tile[i], tile[i+n]);
    }
    if (!i) {
        if (finish) answer[blockIdx.y] = tile[0].token;
        else scratch[blockIdx.x] = tile[0];
    }
}
}

cudaError_t fastq4::greedyRows(const float *logits, int count, void *scratch, int *answer, const uint8_t *blocked,
                         int mask, int rows, const int *masks) {
    static_assert(sizeof(Winner) * lanes <= 2048);
    auto *w = static_cast<Winner *>(scratch);
    reduce<false><<<dim3(lanes,rows), lanes, 0, cudaStreamPerThread>>>(logits, count, w, answer, blocked, mask, masks);
    reduce<true><<<dim3(1,rows), lanes, 0, cudaStreamPerThread>>>(logits, count, w, answer, blocked, mask, masks);
    return cudaGetLastError();
}

namespace {
__global__ void filterLogits(const float *in, float *out, int count, const uint8_t *blocked, int mask, const int *masks) {
    if (masks) mask = masks[blockIdx.y];
    in += size_t(blockIdx.y)*count;
    out += size_t(blockIdx.y)*count;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < count) out[j] = (blocked[j] & mask) || !isfinite(in[j]) ? -CUDART_INF_F : in[j];
}
}
cudaError_t fastq4::filterLogitsRows(const float *in, float *out, int count, const uint8_t *blocked,
                         int mask, int rows, const int *masks) {
    filterLogits<<<dim3((count+255)/256,rows), 256, 0, cudaStreamPerThread>>>(in, out, count, blocked, mask, masks);
    return cudaGetLastError();
}
namespace {
__global__ void confidencePart(const float *logits, int n, const int *answer, float *partial) {
    __shared__ float sums[lanes];
    const int t = threadIdx.x;
    float value = 0;
    logits += size_t(blockIdx.y)*n;
    partial += blockIdx.y*lanes;
    const int winner = answer[blockIdx.y];
    const float peak = winner >= 0 && winner < n ? logits[winner] : 0.f;
    for (int j = blockIdx.x * lanes + t; j < n; j += lanes*lanes) value += __expf(logits[j]-peak);
    sums[t] = value;
    for (int i = lanes/2; i; i >>= 1) {
        __syncthreads();
        if (t < i) sums[t] += sums[t+i];
    }
    if (!t) partial[blockIdx.x] = sums[0];
}
__global__ void confidenceFinal(float *sums, float *peaks) {
    sums += blockIdx.x*lanes;
    for (int i = lanes/2; i; i >>= 1) {
        if (threadIdx.x < i) sums[threadIdx.x] += sums[threadIdx.x + i];
        __syncthreads();
    }
    if (!threadIdx.x) peaks[blockIdx.x] = 1.f/sums[0];
}
}
cudaError_t fastq4::confidenceRows(const float *logits, int count, int *answer, float *scratch, int rows, float *peaks) {
    confidencePart<<<dim3(lanes,rows), lanes, 0, cudaStreamPerThread>>>(logits, count, answer, scratch);
    confidenceFinal<<<rows, lanes, 0, cudaStreamPerThread>>>(scratch, peaks ? peaks : scratch);
    return cudaGetLastError();
}
