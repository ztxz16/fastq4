#pragma once
#include <cstdint>
#include <cstddef>
#include <fastllm_runtime/sampling/types.h>

namespace q4core { class Data; }

// Use the verifier's top-k boundary tie rule and apply top-p on the retained mass.
extern "C" bool Q4CudaMtpSampleDraftDeviceTopKFirst(float *logits, float *proposalProbs,
    float temperature, int topK, float topP, int *output, int vocabSize, q4core::Data &workspace);

extern "C" bool Q4CudaMtpRejectionSamplingTopKFirstDeviceIds(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs, const int *deviceTokens,
        int *output, int *accepted, int batch, int drafts, int vocab);

// Persist q directly into per-request chain storage. A zero stride selects
// contiguous vocabulary rows. Sampling uses identical probabilities and RNG.
bool Q4CudaMtpDraftSamplerRunBatchStrided(void *sampler, float *logits,
    float *proposalProbs, float *deviceTokens, uint64_t offset, int probabilityStride);

// Pack owner-local, step-major sampler outputs into request-major graph input.
bool Q4CudaMtpGatherVerifyIds(float *output, int width, const float *const *rows,
    const int *strides, const int *lengths, int count, int vocab);

struct Q4MtpVerifyRow {
    const float *ids;
    const int *continuation; // Stable pair [anchor, committed position] on the owning device.
    int stride, length, promptPosition, localSlot;
};
bool Q4CudaMtpGatherVerifyInputs(float *ids, float *positions, int *lengths,
    float *localPositions, int *localLengths, const Q4MtpVerifyRow *rows,
    int slots, int localSlots, int width, int vocab);

// Reuse the host mirror and event only for sampler graphs of the same shape.
bool Q4CudaMtpReadDraftIdsAsync(const float *ids, std::size_t count, float *&host, void *&ready);

uint64_t Q4CudaNextDraftSamplingSeed();
uint64_t Q4CudaPeekDraftSamplingSeed();

// Publish the anchors, temperatures and a fresh seed on the proposal graph's stream.
// Draft q is the full temperature-softmax; top-k/top-p are applied by the verifier.
bool Q4CudaMtpPrepareDraftReplay(void *sampler, float *deviceAnchors, int rows,
    const float *anchors, const float *temperatures);

// Prepare the same graph inputs without advancing the rank worker's RNG.
bool Q4CudaMtpPreviewDraftReplay(void *sampler, float *deviceAnchors, int rows,
    const float *anchors, const float *temperatures, uint64_t seed, const float *continuedAnchors = nullptr);

// Fuse BF16 base+bias (with BF16 rounding) and temperature softmax for large
// unfiltered draft batches. Unsupported cases return false before writing.
bool Q4CudaMtpDraftSamplerRunBF16BiasBatch(void *sampler, const void *base, const void *bias,
    const uint32_t *mask, int step, int steps, float *proposalProbs,
    float *deviceTokens, uint64_t offset, int probabilityStride);

// Host descriptors; pointed-to storage remains on the current CUDA device.
// Batch APIs stage only these descriptors, never the full-vocabulary caches.
struct Q4MtpProposalView {
    const float *logits;
    const float *logsumexp;
    const int *tokens;
};

using Q4CudaTopKCandidate = flrt::topk::Candidate;
struct Q4MtpVerifyShard {
    const Q4CudaTopKCandidate *top;
    const float *mass;
    int start;
};

// Keep full softmax mass on each shard for top-p before top-k.
bool Q4CudaMtpCanVerifyShards(int count, int rows, int topK, float topP);
bool Q4CudaMtpPrepareVerifyShard(Q4MtpVerifyShard &out, const float *logits, int start,
    int width, int rows, Q4CudaTopKCandidate *top, void *scratch, size_t bytes, float temperature);
bool Q4CudaMtpVerifyShards(const Q4MtpVerifyShard *shards, int count,
    Q4MtpProposalView q, int vocab, int rows, int topK, float topP, int *tokens, int &accepted);

struct Q4MtpDraftOutput {
    float *logits;
    float *logsumexp;
    int *token;
    float *floatToken;
    float *peakProbability = nullptr;
};

// A contiguous vocabulary slice and optional graph inputs for its next proposal.
struct Q4MtpDraftShard {
    const float *logits;
    int start;
    float *token = nullptr;
    float *position = nullptr;
    int *length = nullptr;
};

struct Q4MtpDraftStep {
    int position;
    int length;
};

// Without a host token the caller orders shard reuse after the sampling stream.
bool Q4CudaMtpSampleDraftShards(const Q4MtpDraftShard *shards, int count, const Q4MtpDraftOutput &out,
                                    float temperature, int vocab, int *hostToken,
                                    const Q4MtpDraftStep *next = nullptr, const int *subsetRows = nullptr);

// Proposal logits are cached AFTER temperature, before normalization. All
// outputs stay on the current CUDA stream; the caller owns their lifetime.
// Warm the maximum batch/vocabulary before capturing this primitive in a graph;
// captured graphs require its per-worker scratch addresses to remain stable.
// Compact draft head, full-vocabulary proposal for exact residual sampling.
// rows[token] is the compact row or -1 if the draft cannot propose that token.
bool Q4CudaMtpSampleDraftSubset(const float *logits, const int *rows, int vocab,
    float temperature, const Q4MtpDraftOutput &out);

bool Q4CudaMtpSampleDraftLogits(const float *logits, float *proposalLogits,
    float *proposalLogsumexp, int *output, float *floatOutput,
    const float *temperatures, int batch, int vocab, float *peakProbability = nullptr);

// Target probabilities have already received the ordinary sampling constraints.
// Only the first rejection (or bonus) is sampled. Outputs and prefix lengths
// are returned to the host together after GPU verification finishes.
bool Q4CudaMtpRejectionFromProbs(const float *targetProbs,
    const float *proposalLogits, const float *proposalLogsumexp,
    const int *deviceDraftTokens, int *output, int *accepted,
    int batch, int drafts, int vocab);
bool Q4CudaMtpFinalizeRelayRows(const float *p, const float *q, const int *ids, int *results,
    int batch, int drafts, int vocab, unsigned long long seed, const int *caps = nullptr,
    const float *fallbackP = nullptr, const void *cuts = nullptr);
// Retry only a rejected row with an empty FP32 residual. Reuse its output slot
// and acceptance RNG (the completed small-sampler counter, or the FlashInfer seed).
bool Q4CudaMtpRecoverRoundedResidual(const float *p, const float *q, const int *ids,
    int *deviceOutput, int &output, int row, int step, int drafts, int vocab,
    unsigned long long seed, const unsigned long long *counter,
    const float *fallbackP = nullptr, const void *cuts = nullptr);

// Same rejection law when the proposal is already stored as probabilities.
// Parallelizes only the first residual/bonus row over vocabulary tiles.
bool Q4CudaMtpRejectionFromProbabilities(const float *targetProbs,
    const float *proposalProbs, const int *deviceDraftTokens,
    int *output, int *accepted, int batch, int drafts, int vocab);

bool Q4CudaMtpRejectionSamplingLogits(float *targetLogits,
    const float *proposalLogits, const float *proposalLogsumexp,
    const int *deviceDraftTokens, const float *temperatures,
    const int *topKs, const float *topPs, int *output, int *accepted,
    int batch, int drafts, int vocab);

bool Q4CudaMtpSampleDraftLogitsBatch(const float *logits,
    const Q4MtpDraftOutput *outputs, const float *temperatures,
    int *hostTokens, int batch, int vocab, const int *subsetRows = nullptr, int subsetStride = 0);
bool Q4CudaMtpSampleDraftShardsBatch(const Q4MtpDraftShard *shards, int count,
    const Q4MtpDraftOutput *outputs, const float *temperatures,
    int *hostTokens, int batch, int vocab, const int *subsetRows = nullptr, int subsetStride = 0);
bool Q4CudaMtpRejectionFromProbsBatch(const float *targetProbs,
    const Q4MtpProposalView *proposals, int *output, int *accepted,
    int batch, int drafts, int vocab);
bool Q4CudaMtpRejectionSamplingLogitsBatch(float *targetLogits,
    const Q4MtpProposalView *proposals, const float *temperatures,
    const int *topKs, const float *topPs, int *output, int *accepted,
    int batch, int drafts, int vocab);

// Borrow the sampled rows of this small-rejection callback on its producer
// device. The next use of the sampling workspace may overwrite the rows.
const int *Q4CudaMtpSmallResultRows(const int *accepted,int batch,int drafts);
// Equivalent small-batch path with host token IDs copied into kernel arguments.
// Supports batch*drafts <= 64, drafts <= 8; larger shapes retain the device API.
bool Q4CudaMtpRejectionFromHostProbabilities(const float *targetProbs,
    const float *proposalProbs, const int *hostDraftTokens,
    int *output, int *accepted, int batch, int drafts, int vocab,
    void (*enqueue)(const int *, void *) = nullptr, void *context = nullptr,
    const float *fallbackTargetProbs = nullptr, const void *topPCuts = nullptr);
// Multi-SM singleton rejection sampler writing directly into a caller-owned
// relay output buffer (output[0..drafts] followed by accepted at output[drafts+1]).
bool Q4CudaMtpSingletonRelay(const float *targetProbs, const float *proposalProbs,
    const int *hostDraftTokens, int *deviceResults, int drafts, int vocab,
    const float *fallbackTargetProbs = nullptr, const void *topPCuts = nullptr,
    const int *caps = nullptr);
// Bound the sum of the shapes retained by one verifier, in vocabulary
// elements. Use the same limit when budgeting the two distribution planes.
inline constexpr uint64_t Q4MtpVerifierShapeLimit(uint64_t peakElements) {
    return 4 * peakElements;
}

// Request-owned target sampling, with stable normalization/scratch storage.
// Enqueue borrows logits/proposals until Resolve and may replay a CUDA graph.
// Resolve is the only host-result fence. A plan must not have overlapping calls;
// distinct requests own distinct plans, including across scheduler workers.
void *Q4CudaMtpCreateVerifier(int maxRows = 0, bool reserveFallback = false);
void Q4CudaMtpDestroyVerifier(void *plan);
bool Q4CudaMtpVerifierEnqueue(void *plan, float *targetLogits,
    const Q4MtpProposalView *proposals, const float *temperatures,
    const int *topKs, const float *topPs, int batch, int drafts, int vocab,
    bool useGraph);
// Same persistent plan with exact, already-normalized proposal probabilities.
// views.logits points to q; views.logsumexp is unused. Device token arrays and
// all q rows remain borrowed until Resolve. No draft-count specialization limit.
bool Q4CudaMtpVerifierEnqueueProbabilities(void *plan, float *targetLogits,
    const Q4MtpProposalView *proposals, const float *temperatures,
    const int *topKs, const float *topPs, int batch, int drafts, int vocab,
    bool useGraph);
bool Q4CudaMtpVerifierResolve(void *plan, int *output, int *accepted);

// Shared implementation between the normalization and rejection CUDA units.
void *Q4CudaMtpCreateTargetDistribution(int rows, int vocab);
// Independent graph arguments over serially reused sampling scratch.
void *Q4CudaMtpCreateGraphDistribution(int rows, int vocab, void *reuse, int maxRows = 0);
void Q4CudaMtpDestroyTargetDistribution(void *distribution);
bool Q4CudaMtpPrepareTargetDistribution(void *distribution,
    const float *temperatures, const int *topKs, const float *topPs, bool *changed);
bool Q4CudaMtpNormalizeTargetDistribution(void *distribution,
    float *logits, float **probabilities);

// Retarget only the input-reading normalization nodes; all scratch stays owned.
bool Q4CudaMtpRebindTargetDistribution(void *graph, void *exec, float *logits);

// Warm the current device's host-to-device staging and the current owner's
// small rejection readback before traffic reaches the decode workers.
bool Q4CudaMtpReserveHostSnapshots(size_t maxPacketBytes);
// Snapshot transient host inputs for eager execution; preserve the normal copy during capture.
void Q4CudaCopyMtpHostInput(void *dst, const void *src, size_t bytes);
bool Q4CudaMtpReserveSmallRejection(int vocab);

constexpr int kQ4MtpSmallRejectionMaxBatch = 1;
inline bool Q4MtpUsesSmallRejection(int batch, int draftTokens, int vocabSize) {
    return batch <= kQ4MtpSmallRejectionMaxBatch && draftTokens <= 8 && vocabSize >= 16384;
}

// Submit a same-stream consumer of the accepted prefix before the regular CPU
// result copy. The callback borrows the device pointer only for this submission.
// The output and accepted-prefix arrays are borrowed on the owner's sampling stream.
using Q4MtpRelayCallback = void (*)(void *, const int *prefix, const int *output);
// One outstanding verification per owner. Resolve covers result and cache
// publication. It excludes the successor graph on the continuation stream.
constexpr int kQ4MtpMaxTargetSlotMap = 128;
bool Q4CudaMtpSubmitRelay(void *&ticket, float *logits, float *proposal,
    const float *temperatures, const int *topKs, const float *topPs, const int *ids,
    int batch, int drafts, int vocab, Q4MtpRelayCallback enqueue, void *context, const int *caps = nullptr,
    bool bf16Logits = false, const int *targetSlots = nullptr, bool compactBf16Stride = false);
bool Q4CudaMtpReserveRelay(void *&ticket, int batch, int drafts, int vocab);
bool Q4CudaMtpResolveRelay(void *ticket, int *output, int *accepted);
void Q4CudaMtpDestroyRelay(void *ticket);
void Q4CudaMtpDiscardRelay(void *ticket);
bool Q4CudaMtpRejectionWithRelay(float *logits, float *proposalProbs,
    const float *temperatures, const int *topKs, const float *topPs, const int *draftTokenIds,
    int *output, int *accepted, int batch, int drafts, int vocab, Q4MtpRelayCallback enqueue,
    void *context, unsigned char *recovered, const int *caps = nullptr, bool bf16Logits = false,
    const int *targetSlots = nullptr, bool compactBf16Stride = false);
using Q4MtpAcceptedCallback = void (*)(void *, const int *);
bool Q4CudaMtpRejectionWithAccepted(float *logits, float *proposalProbs,
    const float *temperatures, const int *topKs, const float *topPs, const int *draftTokenIds,
    int *output, int *acceptedDraftTokens, int batch, int draftTokens, int vocabSize,
    Q4MtpAcceptedCallback callback, void *context);

size_t Q4CudaMtpGraphRejectBytes(int batch, int vocab);
extern "C" void Q4CudaMtpGraphReject(const float *p, const float *q, const int *tokens, int *result,
                                          void *partials, int batch, int drafts, int vocab, const int *live,
                                          uint64_t seed, unsigned long long *counter);
