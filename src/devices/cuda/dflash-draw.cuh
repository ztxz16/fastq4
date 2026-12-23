#pragma once
#include <cuda_runtime.h>

namespace q4core::dflash {
// A warp samples a conditional row. Return the selected lane to every thread
// and keep the exact FP32 probabilities for target rejection sampling.
// The caller owns a 32-float scratch row per warp.
__device__ __forceinline__ int SelectCandidate(float s, int topK, float temp, float draw,
                                               bool greedyConfidence, float *sProb,
                                               float &prob, bool &validScore) {
    const int lane = threadIdx.x & 31;
    const bool greedy = temp == 0.f;
    const bool unitTemp = temp == 1.f;
    int prev = 0;
    if (!greedy && !unitTemp) s = __fdiv_rn(s, temp);
    float best = s;
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, offset));
    if (greedy) {
        // The host selector breaks equal scores in candidate order.
        prev = __ffs(__ballot_sync(0xffffffffu, lane < topK && s == best)) - 1;
        validScore = prev >= 0 && isfinite(best);
        if (!validScore) prev = 0;
        prob = lane == prev ? 1.f : 0.f;
    } else {
        prob = lane < topK ? expf(s - best) : 0.f;
        sProb[lane] = prob;
        __syncwarp();
        float sum = 0.f;
        if (lane == 0) {
            if (topK == 16) {
#pragma unroll
                for (int c = 0; c < 16; ++c) sum = __fadd_rn(sum, sProb[c]);
            } else {
                for (int c = 0; c < topK; ++c) sum = __fadd_rn(sum, sProb[c]);
            }
        }
        sum = __shfl_sync(0xffffffffu, sum, 0);
        validScore = isfinite(sum) && sum > 0.f;
        prob = __fmul_rn(prob, __fdiv_rn(1.f, sum));
        sProb[lane] = prob;
        __syncwarp();
        if (greedyConfidence) {
            prev = __ffs(__ballot_sync(0xffffffffu, lane < topK && s == best)) - 1;
            if (prev < 0) { prev = 0; validScore = false; }
        } else if (lane == 0) {
            float cumulative = 0.f;
            int chosen = topK - 1;
            const float u = draw;
            if (topK == 16) {
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    cumulative = __fadd_rn(cumulative, sProb[c]);
                    if (u < cumulative) { chosen = c; break; }
                }
            } else {
                for (int c = 0; c < topK; ++c) {
                    cumulative = __fadd_rn(cumulative, sProb[c]);
                    if (u < cumulative) { chosen = c; break; }
                }
            }
            prev = chosen;
        }
        prev = __shfl_sync(0xffffffffu, prev, 0);
    }
    return prev;
}
} // namespace q4core::dflash
