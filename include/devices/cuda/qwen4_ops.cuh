#pragma once

#include "cuda_common.cuh"

extern "C" {
bool Q4CudaQwen4GroupedRMSNorm(const q4core::Data &input,
                                    const q4core::Data &weight,
                                    q4core::Data &output, float eps,
                                    int groups);
bool Q4CudaQwen4PLEGate(const q4core::Data &key,
                             const q4core::Data &query,
                             const q4core::Data &value,
                             q4core::Data &output, int groups);
bool Q4CudaQwen4PLEDecodeBatch(const q4core::Data &normalized, const q4core::Data &gated,
        const q4core::Data &weight, const std::vector<float*> &histories, q4core::Data &residual,
        int kernel, int dilation);
bool Q4CudaQwen4PLECausalConv(
        const q4core::Data &normalized, const q4core::Data &gated,
        const q4core::Data &weight, const q4core::Data &history,
        q4core::Data &output, q4core::Data &newHistory,
        int kernel, int dilation);
bool Q4CudaQwen4HyperMix(const q4core::Data &normalized,
                              const q4core::Data &mixLogits,
                              q4core::Data &output, int groups);
bool Q4CudaQwen4HyperMixPromotedFloatLogits(
        const q4core::Data &normalized,
        const q4core::Data &mixLogits,
        q4core::Data &output, int groups);
bool Q4CudaQwen4HyperMixProjected(
        const q4core::Data &normalized,
        const q4core::Data &lowRank,
        q4core::Data &upWeight,
        q4core::Data &output, int groups);
bool Q4CudaFp32Fp16IndependentRows(const q4core::Data &input, const q4core::Data &weight,
        q4core::Data &output);
bool Q4CudaQwen4HyperProject(const q4core::Data &normalized,
                                  q4core::Data &downWeight,
                                  q4core::Data &injectionWeight,
                                  q4core::Data &activated,
                                  q4core::Data &injection,
                                  int groups);
bool Q4CudaQwen4HyperPrepare(const q4core::Data &lowRankProjection,
                                  q4core::Data &activated,
                                  int groups);
bool Q4CudaQwen4HyperInject(const q4core::Data &logits,
                                 q4core::Data &output, int groups);
bool Q4CudaQwen4HyperCombine(const q4core::Data &hyperInput,
                                  const q4core::Data &blockOutput,
                                  const q4core::Data &injection,
                                  q4core::Data &output, int groups);
bool Q4CudaQwen4HyperCombineRMSNorm(
    const q4core::Data &hyperInput,
    const q4core::Data &blockOutput,
    const q4core::Data &injection,
    const q4core::Data &normWeight,
    q4core::Data &residual,
    q4core::Data &normalized,
    float eps, int groups,
    q4core::Data *normalizedStorage = nullptr);
// Merges rank-major TopK(..., 1) pairs using Qwen4's existing tie order.
bool Q4CudaQwen4MergeTpGreedy(const float *candidates, int *output,
                                 float *floatOutput, int vocabulary, int ranks);
// Single-row FP32 MTP confidence; maxLogit comes from the existing greedy
// selection. Output is one device float, without materializing a softmax row.
bool Q4CudaQwen4TopProbability(const float *logits, float *output,
                                   int vocabulary, float maxLogit);
// Preserve TopK's token id and compute confidence without a host round trip.
bool Q4CudaQwen4TopProbabilityFromTopK(const float *logits, float *output,
                                           int vocabulary, const float *top);
// Convert resident FP8 embedding rows with the model's exact scaled CPU lookup table.
bool Q4CudaDecodeFp8Lookup(const uint8_t *input, float *output, int count, const float *lookup);
struct Q4PageTableEntry {
    int *destination;
    int value;
};
// The launch copies the host descriptors before returning.
bool Q4CudaWritePageTableEntries(const Q4PageTableEntry *entries, int count);
// Single-row paged QSA adds the FlashInfer indptrs to the same stable
// graph input as the live length. Virtual pages are one compression group.
struct Q4Qwen4PagedDecodeMeta {
    static constexpr int words = 7;
    // A physical pack of N needs (N+1) query offsets, (N+1) page offsets and N tail lengths.
    static constexpr int batchStride = 5;
    int32_t previous, rows, queries[2], pages[2], last;

    static Q4Qwen4PagedDecodeMeta ForToken(int previous, int budget, int ratio) {
        const int length = previous + 1;
        const int tail = length % ratio;
        const int pages = std::min(length / ratio, budget / ratio) + (tail != 0);
        return {previous, 1, {0, 1}, {0, pages}, tail ? tail : ratio};
    }
};
static_assert(sizeof(Q4Qwen4PagedDecodeMeta) == Q4Qwen4PagedDecodeMeta::words * sizeof(int32_t));
// Independent request storage with packed projection rows. Device metadata is
// [previous_length, valid_rows] (valid_rows is optional), or Q4Qwen4PagedDecodeMeta.
struct Q4CudaQwen4QSARequest {
    q4core::Data *key, *value, *tailKeys, *tailPositions, *blocks;
    const q4core::Data *positions, *meta;
    q4core::Data *scores, *selected, *rawKeyCapture;
    int rows;
};
// A replicated TP index may select once and distribute the resulting token IDs.
// All ranks still append their own raw keys and maintain their local KV slots.
struct Q4Qwen4QsaExchange {
    bool receive = false;
    std::function<void(q4core::Data &)> broadcast;
};
bool Q4CudaQwen4QSABatchGraph(
    const std::vector<Q4CudaQwen4QSARequest> &requests,
    const q4core::Data &queryGate, const q4core::Data &key, const q4core::Data &value,
    const q4core::Data &indexProjection, const q4core::Data &queryNorm,
    const q4core::Data &keyNorm, const q4core::Data &indexQueryNorm,
    const q4core::Data &indexKeyNorm, q4core::Data &output,
    int heads, int keyHeads, int headDim, int indexHeads, int indexDim,
    int ratio, int budget, int rotaryDim, float theta, float eps, q4core::Data *pagedBatchMeta = nullptr,
    const Q4Qwen4QsaExchange &exchange = {});

bool Q4CudaQwen4QSASelect(const q4core::Data &query,
                               const q4core::Data &compressedKeys,
                               q4core::Data &indices, int keyLength,
                               int heads, int headDim, int tokenBudget,
                               int compressRatio, int queryStart);
bool Q4CudaQwen4QSASelectBlocksRange(
                               const q4core::Data &query,
                               const q4core::Data &compressedKeys,
                               q4core::Data &selectedBlocks, int keyLength,
                               int heads, int headDim, int tokenBudget,
                               int compressRatio, int queryStart,
                               int rowStart, int rowCount);
// Fixed-capacity decode helpers used while replaying a CUDA graph.  The
// logical cache length lives in decodeMeta[0], so every kernel launch keeps
// the same pointer, grid, and output shape across decode tokens.
bool Q4CudaQwen4QSAAppendGraph(
        const q4core::Data &rawKey, const q4core::Data &position,
        const int32_t *decodeMeta, int tokenOffset, int compressRatio,
        q4core::Data &tailKeys, q4core::Data &tailPositions);
bool Q4CudaQwen4QSACommitGraph(
        const q4core::Data &compressedKey, const int32_t *decodeMeta,
        int tokenOffset, int compressRatio,
        q4core::Data &compressedKeys);
// Append 1..4 rows to a ratio-4 QSA cache, compressing a completed group
// with the same FP32 reduction and RoPE order as the separate operators.
bool Q4CudaQwen4QSAAppendCompress4(
        const q4core::Data &rawKeys,
        const q4core::Data &positions,
        const q4core::Data &normWeight,
        float ropeTheta,
        int previousLength,
        q4core::Data &tailKeys,
        q4core::Data &tailPositions,
        q4core::Data &compressedKeys,
        float eps);
bool Q4CudaQwen4QSAAppendCompress4Graph(
        const q4core::Data &rawKeys,
        const q4core::Data &positions,
        const q4core::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta,
        q4core::Data &tailKeys,
        q4core::Data &tailPositions,
        q4core::Data &compressedKeys,
        float eps);
// Ragged graph rows update persistent QSA state only for the device-side valid prefix.
bool Q4CudaQwen4QSAAppendRaggedGraph(
        const q4core::Data &rawKey, const q4core::Data &position,
        const int32_t *decodeMeta, int tokenOffset, int compressRatio,
        q4core::Data &tailKeys, q4core::Data &tailPositions, const int32_t *validRows);
bool Q4CudaQwen4QSACommitRaggedGraph(
        const q4core::Data &compressedKey, const int32_t *decodeMeta,
        int tokenOffset, int compressRatio,
        q4core::Data &compressedKeys, const int32_t *validRows);
bool Q4CudaQwen4QSAAppendCompress4RaggedGraph(
        const q4core::Data &rawKeys,
        const q4core::Data &positions,
        const q4core::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta,
        q4core::Data &tailKeys,
        q4core::Data &tailPositions,
        q4core::Data &compressedKeys,
        float eps, const int32_t *validRows);
bool Q4CudaQwen4LastValidRow(const q4core::Data &input,
        const int32_t *validRows, q4core::Data &output);

bool Q4CudaQwen4QSASelectGraph(
        const q4core::Data &query, const q4core::Data &compressedKeys,
        const int32_t *decodeMeta, q4core::Data &scores,
        q4core::Data &selectedBlocks, q4core::Data &indices,
        int heads, int headDim, int tokenBudget, int compressRatio);
bool Q4CudaQwen4KVAppend(
        const q4core::Data &key, const q4core::Data &value,
        int previousLength,
        q4core::Data &keyCache, q4core::Data &valueCache);
// Token-major projections -> normalized/rotated head-major Q and strided KV
// cache. Preserve the separate RMSNorm and RoPE rounding boundaries.
void Q4CudaQwen4AppendPagedIndex(const q4core::Data &keys, const q4core::Data &positions,
        const q4core::Data &norm, int previous, int axes, int sectionH, int sectionW, float eps,
        float theta, q4core::Data &tail, q4core::Data &tailPositions, q4core::Data &blocks);
bool Q4CudaQwen4CompressPrefillGroups(const q4core::Data &keys, const q4core::Data &positions,
    const q4core::Data &norm, int ratio, int rotary, float eps, float theta, q4core::Data &output);

bool Q4CudaQwen4AttentionPrepare(
        const q4core::Data &qGate, const q4core::Data &key,
        const q4core::Data &value, const q4core::Data &qNorm,
        const q4core::Data &kNorm, const q4core::Data &positions,
        q4core::Data &query, q4core::Data &gate,
        q4core::Data &keyCache, q4core::Data &valueCache,
        int headDim, int rotaryDim, int sectionH, int sectionW,
        float eps, float ropeTheta, int previousLength,
        bool skipGateCopy = false);
bool Q4CudaQwen4AttentionOutput(
        const q4core::Data &context, const q4core::Data &gate,
        q4core::Data &output);
bool Q4CudaQwen4KVAppendGraph(
        const q4core::Data &key, const q4core::Data &value,
        const int32_t *decodeMeta,
        q4core::Data &keyCache, q4core::Data &valueCache);
bool Q4CudaQwen4GatherKVGraph(
        const q4core::Data &key, const q4core::Data &value,
        const q4core::Data &indices, const int32_t *decodeMeta,
        q4core::Data &compactKey, q4core::Data &compactValue);
bool Q4CudaQwen4QSABuildMask(const q4core::Data &indices,
                                  const q4core::Data &reference,
                                  q4core::Data &mask, int keyLength);
bool Q4CudaQwen4GatherKV(const q4core::Data &key,
                             const q4core::Data &value,
                             const q4core::Data &indices,
                             q4core::Data &compactKey,
                             q4core::Data &compactValue);
// Registered multi-row indexed FP16 attention; causal lengths come from decodeMeta.
bool Q4CudaQwen4SparseBatchGraph(const q4core::Data &query,const q4core::Data &key,
        const q4core::Data &value,const q4core::Data &indices,q4core::Data &output,
        int groups,float scale,const int32_t *decodeMeta);
// Indexed FP16 single-query attention; decodeMeta supplies the graph replay position.
bool Q4CudaQwen4SparseDecode(const q4core::Data &query, const q4core::Data &key,
                                 const q4core::Data &value, const q4core::Data &indices,
                                 q4core::Data &output, int groups, float scale,
                                 const int32_t *decodeMeta = nullptr);

// Indexed FP16 prefill; unsupported layouts and graph capture use the fallback.
bool Q4CudaQwen4SparsePrefill(
    const q4core::Data &query, const q4core::Data &key,
    const q4core::Data &value, const q4core::Data &indices,
    q4core::Data &output, int groups, float scale);

bool Q4CudaQwen4GatedSparsePrefill(
    const q4core::Data &query, const q4core::Data &key, const q4core::Data &value,
    const q4core::Data &indices, const q4core::Data &gate, q4core::Data &output, float scale);

// Causal QSA indices are unique per row. Select the attention implementation
// for the early queries independently of the enclosing projection/MoE batch.
bool Q4CudaQwen4CausalPrefill(
    const q4core::Data &query, const q4core::Data &key,
    const q4core::Data &value, const q4core::Data &indices,
    q4core::Data &output, int groups, float scale, int previousLength,
    int denseContextLimit);

bool Q4CudaQwen4PrepareSparseBatch(
        const q4core::Data &query, const q4core::Data &key,
        const q4core::Data &value, const q4core::Data &indices,
        q4core::Data &packedQuery, q4core::Data &compactKey,
        q4core::Data &compactValue, q4core::Data &paddingMask,
        int rowStart, int rows);
bool Q4CudaQwen4PrepareSparseBatchGraph(
        const q4core::Data &query, const q4core::Data &key,
        const q4core::Data &value, const q4core::Data &indices,
        const int32_t *decodeMeta, int appendedSequence,
        q4core::Data &packedQuery, q4core::Data &compactKey,
        q4core::Data &compactValue, q4core::Data &paddingMask,
        int rowStart, int rows);
bool Q4CudaQwen4UnpackSparseBatch(
        const q4core::Data &packedOutput, q4core::Data &output,
        int rowStart, int rows);

bool Q4CudaLayerNormWithEpsilon(const q4core::Data &input,
    const q4core::Data &gamma, const q4core::Data &beta,
    q4core::Data &output, float epsilon);
bool Q4CudaQwen4ExpandSelectedBlocks(const q4core::Data &selected,
        int keyLength, int queryStart, int compressRatio, q4core::Data &indices,
        const q4core::Data *pageTable = nullptr, int pageLen = 0);
bool Q4CudaQwen4SelectBlocks(const q4core::Data &scores,
        int selectedK, int queryStart, int compressRatio, q4core::Data &selected);
}

// Fused HC read. Unsupported geometry/layout returns false before any write.
bool Q4CudaQwen4HyperRead(const q4core::Data &input,
    const q4core::Data *block, const q4core::Data *previousInjection,
    const q4core::Data &norm, const q4core::Data &down, const q4core::Data &up,
    const q4core::Data *inject, q4core::Data *residual, q4core::Data &mixed,
    q4core::Data *injection, int groups, float eps, int rowTile = 4, int columns = 16, bool planar = false);

// The callback is the existing model arithmetic, also used as the tuner oracle.
bool Q4CudaQwen4SelectHyperRead(const q4core::Data &input,
    const q4core::Data *block, const q4core::Data *previousInjection,
    const q4core::Data &norm, const q4core::Data &down, const q4core::Data &up,
    const q4core::Data *inject, q4core::Data *residual, q4core::Data &mixed,
    q4core::Data *injection, int groups, float eps, bool referenceMode,
    const std::function<void()> &reference);
