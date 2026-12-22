#include "devices/cuda/cuda-mtp.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>
#include "devices/cuda/cuda-sampling.h"

// Place uneven shards on one device to exercise the TP protocol even in
// single-GPU CI. A partial final tile contains the winning bonus token.
static void checkVerifyShards(int ranks) {
    constexpr int width = 4355, rows = 2;
    constexpr size_t scratchBytes = 4096;
    const int vocab = width * ranks + 1;
    std::vector<float> logits(rows * (width + 1));
    std::vector<float> proposal(vocab, -INFINITY);
    const int draft = 19;
    proposal[draft] = 0;
    float *scores, *q, *normalizer;
    int *token;
    Q4CudaTopKCandidate *top;
    unsigned char *scratch;
    assert(cudaMalloc(&top, ranks * rows * Q4CudaLogitsTopKCapacity * sizeof(*top)) == cudaSuccess);
    assert(cudaMalloc(&scratch, ranks * scratchBytes) == cudaSuccess);
    assert(cudaMalloc(&scores, logits.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&q, vocab * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&token, sizeof(int)) == cudaSuccess);
    assert(cudaMalloc(&normalizer, sizeof(float)) == cudaSuccess);
    assert(cudaMemcpy(q, proposal.data(), vocab * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(token, &draft, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemset(normalizer, 0, sizeof(float)) == cudaSuccess);

    Q4MtpVerifyShard shards[4]{};
    for (int pass = 0; pass < 5; ++pass) {
        for (int rank = 0; rank < ranks; ++rank) {
            const int n = width + (rank == ranks - 1);
            for (int i = 0; i < n; ++i) {
                logits[i] = logits[i + n] = -10.f - float((i * 491) % n) / 1024.f;
                // Mask one entire contiguous warp in each 1024-logit strip.
                if (pass == 4 && i % 1024 >= 896) logits[i] = logits[i + n] = -INFINITY;
            }
            logits[0] = -INFINITY;
            if (rank == 0) {
                logits[draft] = 0;
                if (pass == 1) std::fill_n(logits.data() + draft, 40, 0.f);
                if (pass == 2) logits[n + 5] = 0; // Bonus tie across shards.
            }
            if (rank == ranks - 1) {
                logits[2 * n - 1] = 0;
                if (pass == 3) logits[n - 1] = 10; // Reject the first proposal.
            }
            assert(cudaMemcpy(scores, logits.data(), rows * n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            auto prepare = [&](size_t bytes) {
                return Q4CudaMtpPrepareVerifyShard(shards[rank], scores, rank * width,
                    n, rows, top + rank * rows * Q4CudaLogitsTopKCapacity, scratch + rank * scratchBytes,
                    bytes, .5f);
            };
            assert(!prepare(1));
            assert(prepare(scratchBytes));
            float mass;
            assert(cudaMemcpy(&mass, shards[rank].mass, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            const float maximum = *std::max_element(logits.begin(), logits.begin() + n);
            double expected = 0;
            for (int i = 0; i < n; ++i) expected += std::exp(2. * (logits[i] - maximum));
            assert(std::abs(mass - expected) <= 2.e-6 * expected);
        }
        int output[rows], accepted;
        const bool ok = Q4CudaMtpVerifyShards(shards, ranks, {q, normalizer, token},
            vocab, rows, 1, .95f, output, accepted);
        if (pass == 1) assert(!ok); // More than one warp of tied logits.
        else if (pass == 3) assert(ok && accepted == 0 && output[0] == vocab - 1);
        else {
            assert(ok && accepted == 1 && output[0] == draft);
            assert(output[1] == vocab - 1 || (pass == 2 && output[1] == 5));
        }
    }
    cudaFree(normalizer);
    cudaFree(token);
    cudaFree(q);
    cudaFree(scores);
    cudaFree(scratch);
    cudaFree(top);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    checkVerifyShards(2);
    checkVerifyShards(4);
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
    // Two shards of different widths with opposite winners across lanes.
    // The sampler must stride within each shard, not the global vocabulary.
    float split[batch * vocab];
    std::fill_n(split, batch * vocab, -INFINITY);
    const int cut = 23;
    split[first] = split[batch * cut + (vocab - cut) + last - cut] = 0;
    assert(cudaMemcpy(target, split, sizeof(split), cudaMemcpyHostToDevice) == cudaSuccess);
    Q4MtpDraftShard shards[] = {{target, 0}, {target + batch * cut, cut}};
    assert(Q4CudaMtpSampleDraftShardsBatch(shards, 2, draft, temperatures, sampled, batch, vocab));
    assert(sampled[0] == first && sampled[1] == last);
    Q4MtpDraftShard compactShards[] = {{scores, 0}, {scores + batch, 1}};
    assert(Q4CudaMtpSampleDraftShardsBatch(compactShards, 2, draft, temperatures, sampled, batch, vocab, subset, 2));
    assert(sampled[0] == first && sampled[1] == last);
    float proposals[batch * vocab], normalizers[batch];
    assert(cudaMemcpy(proposals, q, sizeof(proposals), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(normalizers, lse, sizeof(normalizers), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < batch; ++i) {
        assert(normalizers[i] == 0);
        for (int j = 0; j < vocab; ++j)
            assert(proposals[i * vocab + j] == (j == sampled[i] ? 0 : -INFINITY));
    }

    // Retain the whole two-way tie. A tie wider than the candidate window
    // must retry the batch, then the next replay must see fresh targets.
    void *plan = Q4CudaMtpCreateVerifier(rows, true);
    assert(plan);
    const int topK[rows] = {1, 1, 1, 1};
    const float topP[rows] = {1, 1, 1, 1};
    for (int pass = 0; pass < 4; ++pass) {
        float logits[rows * vocab];
        std::fill_n(logits, rows * vocab, -40.f);
        logits[first] = logits[vocab + 9 + pass] = logits[2 * vocab + 13] = logits[3 * vocab + 17] = 0;
        if (pass == 1) logits[2 * vocab + 14] = 0;
        if (pass == 2) std::fill_n(logits + 2 * vocab + 13, 40, 0.f);
        assert(cudaMemcpy(target, logits, sizeof(logits), cudaMemcpyHostToDevice) == cudaSuccess);
        assert(Q4CudaMtpVerifierEnqueue(plan, target, views, temperatures, topK, topP, batch, 1, vocab, true));
        int output[rows], accepted[batch];
        assert(Q4CudaMtpVerifierResolve(plan, output, accepted));
        assert(accepted[0] == 1 && output[0] == first && output[1] == 9 + pass);
        const int choices = pass == 1 ? 2 : pass == 2 ? 40 : 1;
        assert(accepted[1] == 0 && output[2] >= 13 && output[2] < 13 + choices);
    }
    Q4CudaMtpDestroyVerifier(plan);
    cudaFree(lse);
    cudaFree(q);
    cudaFree(target);
    cudaFree(scores);
    cudaFree(tokens);
    cudaFree(subset);
}
