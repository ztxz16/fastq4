#include "devices/cuda/cuda-mtp.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    // Two different one-point proposals. The last token is in a partial warp.
    constexpr int vocab = 129, batch = 2, rows = 2 * batch;
    constexpr int first = 7, last = vocab - 1;
    int map[vocab];
    std::fill_n(map, vocab, -1);
    map[first] = 0;
    map[last] = 1;
    const float compact[] = {0, -INFINITY, -INFINITY, 0};
    float *scores, *target, *q, *lse;
    int *tokens, *subset;
    assert(cudaMalloc(&subset, sizeof(map)) == cudaSuccess);
    assert(cudaMalloc(&tokens, batch * sizeof(int)) == cudaSuccess);
    assert(cudaMalloc(&scores, sizeof(compact)) == cudaSuccess);
    assert(cudaMalloc(&target, rows * vocab * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&q, batch * vocab * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&lse, batch * sizeof(float)) == cudaSuccess);
    assert(cudaMemcpy(subset, map, sizeof(map), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(scores, compact, sizeof(compact), cudaMemcpyHostToDevice) == cudaSuccess);
    const float temperatures[rows] = {1, .7f, 1, 1};
    Q4MtpDraftOutput draft[batch];
    Q4MtpProposalView views[batch];
    for (int i = 0; i < batch; ++i) {
        draft[i] = {q + i * vocab, lse + i, tokens + i, nullptr};
        views[i] = {draft[i].logits, draft[i].logsumexp, draft[i].token};
    }
    int sampled[batch];
    assert(Q4CudaMtpSampleDraftLogitsBatch(scores, draft, temperatures, sampled, batch, vocab, subset, 2));
    assert(sampled[0] == first && sampled[1] == last);
    float proposals[batch * vocab], normalizers[batch];
    assert(cudaMemcpy(proposals, q, sizeof(proposals), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(normalizers, lse, sizeof(normalizers), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < batch; ++i) {
        assert(normalizers[i] == 0);
        for (int j = 0; j < vocab; ++j)
            assert(proposals[i * vocab + j] == (j == sampled[i] ? 0 : -INFINITY));
    }

    // Keep the same graph inputs. One ambiguous top-k boundary must retry the
    // whole batch, then the next replay must see fresh targets and results.
    void *plan = Q4CudaMtpCreateVerifier(rows);
    assert(plan);
    const int topK[rows] = {1, 1, 1, 1};
    const float topP[rows] = {1, 1, 1, 1};
    for (int pass = 0; pass < 3; ++pass) {
        float logits[rows * vocab];
        std::fill_n(logits, rows * vocab, -40.f);
        logits[first] = logits[vocab + 9 + pass] = logits[2 * vocab + 13] = logits[3 * vocab + 17] = 0;
        if (pass == 1) logits[2 * vocab + 14] = 0;
        assert(cudaMemcpy(target, logits, sizeof(logits), cudaMemcpyHostToDevice) == cudaSuccess);
        assert(Q4CudaMtpVerifierEnqueue(plan, target, views, temperatures, topK, topP, batch, 1, vocab, true));
        int output[rows], accepted[batch];
        assert(Q4CudaMtpVerifierResolve(plan, output, accepted));
        assert(accepted[0] == 1 && output[0] == first && output[1] == 9 + pass);
        assert(accepted[1] == 0 && (output[2] == 13 || (pass == 1 && output[2] == 14)));
    }
    Q4CudaMtpDestroyVerifier(plan);
    cudaFree(lse);
    cudaFree(q);
    cudaFree(target);
    cudaFree(scores);
    cudaFree(tokens);
    cudaFree(subset);
}
