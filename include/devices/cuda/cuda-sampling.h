#ifndef FASTQ4_CUDA_SAMPLING_H
#define FASTQ4_CUDA_SAMPLING_H
#include <cstddef>

enum class Q4CudaSamplingPolicy {
    TopKWithTies,
    LLMSampling // Exact-k and reciprocal-temperature scaling; probability sums stay FP64.
};

struct Q4CudaSamplingRow {
    const float *logits = nullptr;
    double uniform = 0.; // Request-owned RNG draw in [0, 1).
    float temperature = 1.f, topP = 1.f;
    int topK = 0;
    // Optional sorted device-side token lists. An empty allow-list is unmasked.
    const int *allowedTokens = nullptr;
    int allowedCount = 0;
    Q4CudaSamplingPolicy policy = Q4CudaSamplingPolicy::TopKWithTies;
    const int *repeatTokens = nullptr; // Sorted; duplicates apply repeated penalties.
    int repeatCount = 0;
    float repeatPenalty = 1.f;
};
struct Q4CudaSamplingResult { int token, error; };

// Exact small-top-k selection for ordinary, unmasked sampling. Each row
// returns 64 candidates, descending score then ascending token ID. Padding
// has token=-1. A negative first token reports invalid/all-infinite logits.
// Scaling uses the caller's FP32 reciprocal to preserve CPU sampling scores.
// Only the physical work tile is bounded; logical batches are unrestricted.
constexpr int Q4CudaLogitsTopKCapacity = 64;
struct Q4CudaTopKRow { const float *logits; float inverseTemperature; };
struct Q4CudaTopKCandidate { float score; int token; };
std::size_t Q4CudaLogitsTopKWorkspaceBytes(int batch, int vocab);
bool Q4CudaLogitsTopK(const Q4CudaTopKRow *rows, int batch, int vocab,
    Q4CudaTopKCandidate *output, void *workspace, std::size_t workspaceBytes,
    void *stream = nullptr);

// Each source row writes exact local candidates into its owner's peer-accessible
// inbox. Keep original FP32 values for the owner's ordinary temperature/RNG path.
struct alignas(8) Q4CudaTopKShard {
    Q4CudaTopKCandidate candidates[Q4CudaLogitsTopKCapacity];
    int nanCount;
};
bool Q4CudaDispatchLogitsTopK(const Q4CudaTopKRow *rows,
    Q4CudaTopKShard *const *destinations, int batch, int vocab, int vocabStart,
    Q4CudaTopKShard *selected, void *workspace, std::size_t workspaceBytes);
bool Q4CudaUnpackLogitsTopK(const Q4CudaTopKShard *candidates,
    float *logits, int rows, int shards);
bool Q4CudaRemapTopKTokens(const Q4CudaTopKShard *candidates,
    const float *probs, int *tokens, float *floatTokens, int rows, int shards);


// Stable descending score order, ascending token-id ties. Apply top-k first
// (optionally retaining cutoff ties), then top-p, retaining its boundary token. Logits
// remain unchanged. Invalid logits produce error=1, token=-1 for that row.
// Rows live on the host; their logits, output and workspace live on the GPU.
// Output holds batch results. Output, logits and scratch must not overlap.
// Caller-owned, 256-byte-aligned scratch permits stream/graph reuse; a null
// stream selects cudaStreamPerThread. The size query returns zero on failure.
std::size_t Q4CudaSampleLogitsWorkspaceBytes(int batch, int vocab);
bool Q4CudaSampleLogits(const Q4CudaSamplingRow *rows, int batch,
    int vocab, Q4CudaSamplingResult *output, void *workspace,
    std::size_t workspaceBytes, void *stream = nullptr);
#endif
