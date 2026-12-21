#pragma once

#include "cuda_common.cuh"

extern "C" {
bool Q4CudaRepeatPenalty (q4core::Data &input, q4core::Data &penalty, q4core::Data &penaltyScale);
bool Q4CudaTopKTopPSampling(float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize);
// Sequential top-k then top-p, with stable token-ID ties. The device API
// borrows startup-owned scratch and may consume logits in place; no allocation.
size_t Q4CudaTopKFirstSamplingWorkspaceBytes(int batch);
bool Q4CudaTopKFirstSampling(float *logits, float *temperatures,
    int *topKs, float *topPs, int *output, int batch, int vocab);
bool Q4CudaTopKFirstSamplingToDeviceWithRng(
    float *logits, float *probs, float *temperatures, int *topKs, float *topPs,
    int *penaltyIds, float *penaltyFactors, int penaltyTokens,
    int *output, float *floatOutput, int batch, int vocab,
    uint64_t *requestSeeds, uint64_t *requestOffsets, void *workspace, size_t workspaceBytes);
// Request-owned sampling workspace for CUDA Graph capture. Parameters are fixed
// at creation; SetSeed runs outside capture before every execution. Run only
// enqueues device work and writes both the actual q distribution and sampled ID.
void *Q4CudaMtpCreateDraftSampler(int vocab, float temperature, int topK, float topP);
void *Q4CudaMtpCreateDraftSamplerBatch(int rows, int vocab,
    const float *temperatures, const int *topKs, const float *topPs);
// Per-row persistent workspace; offset separates successive draws in one graph.
bool Q4CudaMtpDraftSamplerRunBatch(void *sampler, float *logits, float *proposalProbs,
    float *deviceTokens, uint64_t offset);
// Change the active rows/parameters within the creation-time capacity. No allocation.
// Call before capture/replay; graph owners must preserve their captured filtering branch.
bool Q4CudaMtpDraftSamplerSetParameters(void *sampler, int rows,
    const float *temperatures, const int *topKs, const float *topPs);
void Q4CudaMtpDestroyDraftSampler(void *sampler);
bool Q4CudaMtpDraftSamplerSetSeed(void *sampler);
bool Q4CudaMtpDraftSamplerRun(void *sampler, float *logits, float *proposalProbs,
                                 float *deviceToken);
// proposalProbs is a persistent CUDA buffer; other arrays except logits are host arrays.
// Draft sampling and verification intersect top-k/top-p on the original softmax.
bool Q4CudaMtpSampleDraft(float *logits, float *proposalProbs,
                              const float *temperatures, const int *topKs,
                              const float *topPs, int *output, int batch, int vocabSize);
// Graph-safe samplers. Device output/proposal buffers and workspace stay valid
// for the graph lifetime. Rows use independent RNG subsequences; q and tokens
// can use strided chain storage.
bool Q4CudaMtpSampleDraftBatchDevice(float *logits, float *proposalProbs,
        float temperature, int topK, float topP, int *output, int batch, int vocabSize,
        int probabilityStride, int tokenStride, q4core::Data &workspace);
bool Q4CudaMtpSampleDraftDevice(float *logits, float *proposalProbs,
    float temperature, int topK, float topP, int *output, int vocabSize,
    q4core::Data &workspace);
// Optional device consumer, invoked synchronously after sampling is queued on
// cudaStreamPerThread. Unsupported backends omit the callback and still return
// ordinary host results. Counts contain one accepted-prefix length per request;
// consumers must finish before this caller/device's next rejection sampling.
// Cross-stream consumers must establish their own producer/completion fences.
bool Q4CudaMtpRejectionSamplingWithConsumer(float *logits, float *proposalProbs,
    const float *temperatures, const int *topKs, const float *topPs,
    const int *draftTokenIds, int *output, int *acceptedDraftTokens,
    int batch, int draftTokens, int vocabSize,
    void (*enqueue)(const int *, void *), void *context);
bool Q4CudaMtpRejectionSampling(float *logits, float *proposalProbs,
                                    const float *temperatures, const int *topKs,
                                    const float *topPs, const int *draftTokenIds,
                                    int *output, int *acceptedDraftTokens,
                                    int batch, int draftTokens, int vocabSize);
// Target law used by Naive: truncate logits to k before applying nucleus sampling.
bool Q4CudaMtpRejectionSamplingTopKFirst(float *logits, float *proposalProbs,
                                    const float *temperatures, const int *topKs,
                                    const float *topPs, const int *draftTokenIds,
                                    int *output, int *acceptedDraftTokens,
                                    int batch, int draftTokens, int vocabSize);

bool Q4CudaTopKTopPSamplingWithTypicalAcceptance(
                                  float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize,
                                  const int *typicalCandidateIds,
                                  const int *typicalCandidateRows,
                                  unsigned char *typicalAccepted,
                                  int *typicalRecoveredIds,
                                  int typicalCount,
                                  float typicalPosteriorThreshold,
                                  float typicalPosteriorAlpha);
bool Q4CudaDFlashRejectionSampling(
                                  float *logits,
                                  const float *temperatures,
                                  const int *topKArr,
                                  const float *topPArr,
                                  const int *draftTokenIds,
                                  const int *draftCandidateIds,
                                  const float *draftCandidateProbs,
                                  int *outputTokenIds,
                                  int *acceptedDraftTokens,
                                  int batch, int draftTokens,
                                  int selectorTopK, int vocabSize);
bool Q4CudaDFlashRejectionSamplingWithProposal(
                                  float *logits,
                                  const float *temperatures,
                                  const int *topKArr,
                                  const float *topPArr,
                                  const int *draftTokenIds,
                                  const int *draftCandidateIds,
                                  const float *draftCandidateProbs,
                                  int *outputTokenIds,
                                  int *acceptedDraftTokens,
                                  int batch, int draftTokens,
                                  int selectorTopK, int vocabSize, bool deviceProposal);
bool Q4CudaDFlashDynamicConv(
                                  const q4core::Data &source,
                                  const q4core::Data &dynamicProjection,
                                  const q4core::Data &baseKernel,
                                  q4core::Data &output,
                                  int side, int blockSize,
                                  int hiddenSize, int groupSize,
                                  int kernelSize);
bool Q4CudaDFlashDynamicConvAdd(
                                  const q4core::Data &source,
                                  const q4core::Data &dynamicProjection,
                                  const q4core::Data &baseKernel,
                                  q4core::Data &output,
                                  int side, int blockSize,
                                  int hiddenSize, int groupSize,
                                  int kernelSize);
bool Q4CudaDFlashApplyRope(q4core::Data &input,
                                const q4core::Data &positionIds,
                                const q4core::Data &ropeInvFreq);
bool Q4CudaDFlashPrepareQKV(
                                  const q4core::Data &qkv,
                                  const q4core::Data &qNormWeight,
                                  const q4core::Data &kNormWeight,
                                  const q4core::Data &positionIds,
                                  const q4core::Data &ropeInvFreq,
                                  q4core::Data &query,
                                  q4core::Data &key,
                                  q4core::Data &value,
                                  int tokens, int queryHeads,
                                  int kvHeads, int headDim, float eps);
bool Q4CudaDFlashPrepareGateup(
                                  const q4core::Data &gateup,
                                  q4core::Data &output,
                                  int tokens, int intermediateSize);
bool Q4CudaDFlashMaterializeKV(
                                  const q4core::Data &projectedKv,
                                  const q4core::Data &kNormWeights,
                                  const q4core::Data &positionIds,
                                  const q4core::Data &ropeInvFreq,
                                  q4core::Data &output,
                                  int layers, int tokens,
                                  int kvHeads, int headDim, float eps);
bool Q4CudaDFlashMaterializeKVToCache(
                                  const q4core::Data &projectedKv,
                                  const q4core::Data &kNormWeights,
                                  const q4core::Data &positionIds,
                                  const q4core::Data &ropeInvFreq,
                                  const std::vector<q4core::Data*> &caches,
                                  int layers, int tokens,
                                  int kvHeads, int headDim, float eps);
bool Q4CudaDFlashCompactKVCache(
                                  const std::vector<q4core::Data*> &caches,
                                  int keepTokens);
size_t Q4CudaDFlashTopKScratchBytes(int rows);
bool Q4CudaDFlashTopK(
                                  const q4core::Data &logits,
                                  q4core::Data &packedCandidates,
                                  q4core::Data &scratch,
                                  int topk, int globalIdOffset);
bool Q4CudaDFlashMergeTopK(
                                  const q4core::Data &packedCandidates,
                                  q4core::Data &output,
                                  int ranks, int localRows,
                                  int firstRow, int outputRows,
                                  int topk);
// Advance active positions/live lengths in the three-plane decode input buffer.
// tokens may be a UVA peer pointer only after peer access has been enabled.
bool Q4CudaAdvanceDecodeInput(void *storage, int stride, int rows,
                                   const float *tokens = nullptr);
// tokenRows is a device table of local/UVA peer token addresses, rebound only
// while the decode pipeline is drained. Zero live lengths mark padded rows.
bool Q4CudaAdvanceMappedDecodeInput(void *storage, int stride, int rows,
        const float *const *tokenRows, float *localPositions, int *localLengths, int localRows);
// Per-request seeds/counters preserve sampling across batch reorder and replay.
bool Q4CudaTopKTopPSamplingToDeviceWithRng(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr,
                                  float *topPArr,
                                  int *penaltyIds, float *penaltyFactors,
                                  int penaltyTokens,
                                  int *output, float *floatOutput,
                                  int batch, int vocabSize,
                                  uint64_t *requestSeeds, uint64_t *requestOffsets);
bool Q4CudaTopKTopPSamplingToDevice(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr,
                                  float *topPArr,
                                  int *penaltyIds, float *penaltyFactors,
                                  int penaltyTokens,
                                  int *output, float *floatOutput,
                                  int batch, int vocabSize);
// Optional caller-owned scratch for long-vocabulary decode softmax. No allocation
// or capture occurs in these calls; missing/undersized scratch keeps the old path.
size_t Q4CudaSamplingSoftmaxWorkspaceSize(int batch, int vocabSize);
bool Q4CudaTopKTopPSamplingWithWorkspace(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr, float *topPArr,
                                  int *penaltyIds, float *penaltyFactors, int penaltyTokens,
                                  int *output, float *floatOutput, int batch, int vocabSize,
                                  uint64_t *requestSeeds, uint64_t *requestOffsets,
                                  void *softmaxWorkspace, size_t softmaxWorkspaceBytes);
bool Q4CudaGreedySampling(float *logits, int *output,
                               int batch, int vocabSize);
bool Q4CudaGreedySamplingWithFloatOutput(float *logits, int *output,
                                              float *floatOutput,
                                              int batch, int vocabSize);
bool Q4CudaGreedySamplingWithScores(float *logits, int *output,
                                         float *scores, int batch,
                                         int vocabSize);
bool Q4CudaGreedySamplingPackedCandidateWithIdOffset(
                                         float *logits,
                                         void *packedCandidates,
                                         int batch, int vocabSize,
                                         int idOffset);
bool Q4CudaMergeShardedGreedyCandidates(
                                         const void *packedCandidates,
                                         int *output, float *floatOutput,
                                         int ranks, int batch);
bool Q4CudaSampleTopK(float *topk, float *temperatures,
                           int *topKArr, float *topPArr, float *randoms,
                           int *output,
                           int batch, int maxTopK);

void Q4ResetLogitsOfEOS(int batch, q4core::Data *logits, const std::vector<int> res_lenght,
    const std::vector<int> eos_nums, const std::vector<int> eos_ids);
void Q4ResetLogitsOfEOSAll(int batch, q4core::Data *logits, const std::vector<int> &eos_ids);
}

// Scratch belongs to the caller and must outlive execution (and graph replay).
// Different in-flight calls must use disjoint scratch and output buffers.
size_t Q4CudaGreedySamplingWorkspaceBytes(int batch, int vocabSize);
bool Q4CudaGreedySamplingTyped(
    const void *logits, q4core::DataType type, int *output,
    float *floatOutput, const int *tokenMap, int batch, int vocabSize,
    void *scratch, size_t scratchBytes);
// Returns local token IDs and their FP32 scores for tensor-parallel merging.
// Unlike floatOutput above, scores contains maxima, not floating token IDs.
bool Q4CudaGreedySamplingTypedWithScores(
    const void *logits, q4core::DataType type, int *output, float *scores,
    int batch, int vocabSize, void *scratch, size_t scratchBytes);

// Host bitset, applied before temperature/top-k/top-p on the calling stream.
void Q4CudaApplyTokenMask(float *logits, const uint32_t *mask, int vocab);
// One host bitset per row; nullptr leaves that row unchanged. Unsupported
// batch geometry returns false before writing logits.
bool Q4CudaApplyTokenMasks(float *logits, const uint32_t *const *masks, int rows, int vocab);
