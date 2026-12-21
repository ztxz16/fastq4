#pragma once

#include "cuda_common.cuh"

extern "C" {
// One token per row, packed [1, requests, channels], independent FP32 histories.
bool Q4CudaCausalDepthwiseConv1DDecodeBatch(const q4core::Data &input, const q4core::Data &weight,
        const std::vector<q4core::Data *> &histories, q4core::Data &output, int taps, bool silu);
bool Q4CudaCausalDepthwiseConv1DDecode(
        const q4core::Data &input, const q4core::Data &weight,
        q4core::Data &state, q4core::Data &output,
        int kernel, bool silu, bool initializeState);
bool Q4CudaCausalDepthwiseConv1DPrefill(
        const q4core::Data &input, const q4core::Data &weight,
        q4core::Data &state, q4core::Data &output,
        int kernel, bool silu, bool initializeState);
bool Q4CudaQwen4GatedDeltaRuleDecode(
    const q4core::Data &qkv, const q4core::Data &alpha,
    const q4core::Data &beta,
    const q4core::Data &aLog, const q4core::Data &dtBias,
    q4core::Data &state, q4core::Data &output,
    int keyHeads, int valueHeads, int keyDim, int valueDim,
    float recurrentEps, q4core::Data *stateOutput = nullptr);
bool Q4CudaGatedDeltaRuleSequence(
    const q4core::Data &qkv, const q4core::Data &alpha,
    const q4core::Data &beta,
    const q4core::Data &aLog, const q4core::Data &dtBias,
    q4core::Data &state, q4core::Data &output,
    int keyHeads, int valueHeads, int keyDim, int valueDim,
    float recurrentEps, q4core::Data *stateOutput, bool betaIsProbability);
// Single-token FP16 decode with the exact output norm/gate in the same kernel.
// tiledOutput writes the local GGUF [value-within-group, key-head] layout.
// Unsupported inputs return false before modifying recurrent state.
bool Q4CudaQwen4GatedDeltaRuleDecodeOutput(
        const q4core::Data &qkv, const q4core::Data &alpha,
        const q4core::Data &beta, const q4core::Data &aLog,
        const q4core::Data &dtBias, const q4core::Data &normWeight,
        const q4core::Data &gate, q4core::Data &state,
        q4core::Data &output, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput);
// Independent single-token requests share one launch per bounded argument
// tile. Any request count is supported; validation failure changes no state.
struct Q4CudaQwen4GdnDecodeRequest {
    const q4core::Data *qkv, *alpha, *beta, *gate;
    q4core::Data *state, *output;
};
bool Q4CudaQwen4GatedDeltaRuleDecodeOutputBatch(
        const std::vector<Q4CudaQwen4GdnDecodeRequest> &requests,
        const q4core::Data &aLog, const q4core::Data &dtBias,
        const q4core::Data &normWeight, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput = false);
// Exact verifier tail for Qwen4 GDN: FP32->FP16 (round-to-zero), RMSNorm,
// FP16 sigmoid and FP16 multiply retain the same boundaries as the four
// standard operations while sharing one launch. Unsupported layouts return
// false without modifying output.
bool Q4CudaQwen4TryGdnChunkOutput(const q4core::Data &core, const q4core::Data &gate,
        const q4core::Data &weight, q4core::Data &output, float eps);
bool Q4CudaQwen4GdnOutputGateExact(
        const q4core::Data &input, const q4core::Data &normWeight,
        const q4core::Data &gate, q4core::Data &output, float eps,
        bool tiledOutput = false, int keyHeads = 0, int valueHeads = 0);

struct Q4CudaQwen4LinearReplayItem {
    const q4core::Data *convInput = nullptr;
    const q4core::Data *convWeight = nullptr;
    const q4core::Data *convCheckpoint = nullptr;
    q4core::Data *convState = nullptr;
    q4core::Data *convolved = nullptr;
    const q4core::Data *alpha = nullptr;
    const q4core::Data *beta = nullptr;
    const q4core::Data *aLog = nullptr;
    const q4core::Data *dtBias = nullptr;
    const q4core::Data *recurrentCheckpoint = nullptr;
    q4core::Data *recurrentState = nullptr;
    q4core::Data *coreOutput = nullptr;
};

// Record the already computed rank-one recurrent updates during verification.
// Each record contains normalized key[128], innovation[128], and decay[1].
// Unsupported layouts return false before modifying any state.
bool Q4CudaQwen4GatedDeltaRuleCaptureUpdates(
    const q4core::Data &qkv, const q4core::Data &alpha, const q4core::Data &beta,
    const q4core::Data &aLog, const q4core::Data &dtBias, q4core::Data &state,
    q4core::Data &nextState, q4core::Data &output, q4core::Data &updates,
    int keyHeads, int valueHeads, float recurrentEps);
struct Q4CudaQwen4BatchGdnConvItem {
    q4core::Data *convState;
    q4core::Data *convCapture;
    int startRow;
    int seqLen;
};
bool Q4CudaQwen4BatchGdnConv1DSequence(
    const q4core::Data &qkv, const q4core::Data &weight,
    const std::vector<Q4CudaQwen4BatchGdnConvItem> &items,
    q4core::Data &output, int kernel);
struct Q4CudaQwen4BatchGdnSeqItem {
    q4core::Data *state;
    q4core::Data *nextState;
    q4core::Data *updates;
    q4core::Data *alphaCapture;
    q4core::Data *betaCapture;
    int startRow;
    int seqLen;
    const q4core::Data *pendingUpdates = nullptr;
    int pendingCommitted = 0;
};
bool Q4CudaQwen4BatchGdnCaptureUpdates(
    const q4core::Data &qkv, const q4core::Data &alpha, const q4core::Data &beta,
    const q4core::Data &aLog, const q4core::Data &dtBias,
    const std::vector<Q4CudaQwen4BatchGdnSeqItem> &items,
    q4core::Data &output, int keyHeads, int valueHeads, float recurrentEps);
struct Q4CudaQwen4LinearCommitItem {
    const q4core::Data *convInput, *convCheckpoint, *recurrentCheckpoint, *updates;
    q4core::Data *convState, *recurrentState;
};
struct Q4CudaQwen4LinearUpdate {
    const void *input;
    const float *convCheckpoint, *recurrentCheckpoint, *updates;
    float *convState, *recurrentState;
    int batch, heads, channels, rows, kernel, inputType;
};
// Preparation validates every tensor before any mutation. Prepared pointers
// remain borrowed until launch completion; the caller owns their lifetime.
bool Q4CudaQwen4PrepareLinearUpdates(
    const std::vector<Q4CudaQwen4LinearCommitItem> &items, int committedInputs,
    std::vector<Q4CudaQwen4LinearUpdate> &prepared);
// mode: 0 = both recurrent + conv, 1 = conv only, 2 = recurrent only
void Q4CudaQwen4LaunchLinearUpdates(
    const std::vector<Q4CudaQwen4LinearUpdate> &prepared, int committedInputs, void *stream,
    int mode = 0);
bool Q4CudaQwen4CommitLinearUpdates(
    const std::vector<Q4CudaQwen4LinearCommitItem> &items, int committedInputs);

// Replays independent linear-attention cache transitions after a rejected
// speculative suffix.  Every item has the same Qwen GDN geometry, allowing
// all layers to share three launches instead of replaying three operations per
// layer.  Unsupported devices or shapes return false before launching.
bool Q4CudaQwen4ReplayLinearAttentionBatch(
        const std::vector<Q4CudaQwen4LinearReplayItem> &items,
        q4core::Data &pointerWorkspace,
        std::vector<uint8_t> &pointerCache,
        int sequence, int convKernel, bool silu,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, bool batchRecurrent = true, bool synchronize = true);

namespace q4core {
bool Q4CudaChunkGatedDeltaRuleVarlenPrefill(
        Data &q, Data &k, Data &v, Data &g, Data &attn,
        Data &decayMask, Data &kCumdecay, Data &lastRecurrentState,
        bool fuseDecayMask, bool directOutputQk,
        const std::vector<int> &seqLens, Data &coreAttnOut);
}

struct Q4CudaGdnSeqConvItem {
    float *state;
    void *captureOut;
    int startRow;
    int seqLen;
};
bool Q4CudaHalfMultiLinearFusedConv1DSeq(
    const q4core::Data &input, const q4core::Data *const *weights,
    q4core::Data *const *outputs, int count,
    const q4core::Data &convWeight, const std::vector<Q4CudaGdnSeqConvItem> &items,
    q4core::Data &convOutput, const void *indirectSpec = nullptr, int indirectCount = 0);

void Q4RecurrentGatedDeltaRule(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b, q4core::Data &last_recurrent_state, q4core::Data &core_attn_out, float qScale = 1.0f);
bool Q4LinearAttentionStateTransposeKVToVKFloat16(q4core::Data &last_recurrent_state);
bool Q4LinearAttentionStateTransposeVKToKVFloat16(q4core::Data &last_recurrent_state);
bool Q4RecurrentGatedDeltaRuleNormTransposedFloat16(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b, q4core::Data &normWeight, q4core::Data &last_recurrent_state, q4core::Data &core_attn_out, float eps, float qScale = 1.0f);
bool Q4RecurrentGatedDeltaRuleNormBaTransposedFloat16(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &a, q4core::Data &b, q4core::Data &normWeight, q4core::Data &aLog, q4core::Data &dtBias, q4core::Data &last_recurrent_state, q4core::Data &core_attn_out, float eps, float qScale = 1.0f);
bool Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
// Benchmark/validation entry for the single-token transposed recurrent kernel.
bool Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16WithConfig(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, int tileV, bool exactNorm128);
bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16Snapshots(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    q4core::Data **tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
struct Q4GdnSequenceOutputGate {
    const q4core::Data &input, &weight;
    int offset;
    bool applied = false;
    // Keep the first prefix as a full state and record subsequent rank-one updates.
    bool recordPrefixUpdates = false;
};
struct Q4GdnPrefixCommit {
    const q4core::Data *firstState;
    q4core::Data *destination;
    std::vector<const q4core::Data*> updates;
};
bool Q4CudaCommitGdnPrefixes(const std::vector<Q4GdnPrefixCommit> &layers);
bool Q4CudaGdnVerifySequenceWithGate(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out,
    q4core::Data **tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, Q4GdnSequenceOutputGate *gate,
    int baOffset = 0);
// Restore independent accepted prefixes from cached verify activations. Full
// prefixes are untouched; rollback states remain read-only. Memory is O(B*T*D).
bool Q4CudaDFlashRestoreLinearPrefixes(
    q4core::Data &input, q4core::Data &conv, q4core::Data &ba,
    q4core::Data &norm, q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &keys,
    const std::vector<q4core::Data*> &values,
    const std::vector<q4core::Data*> &initialKeys,
    const std::vector<q4core::Data*> &initialValues,
    const std::vector<int> &prefixLengths,
    int keyHeads, int valueHeads, int headKDim, int headVDim, float eps);
bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshots(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
// Optional distinct, preallocated output states preserve the input states.
// Snapshot and output arithmetic are identical to the in-place sequence.
bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutput(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<q4core::Data*> &outputStates);
bool Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutputWithTable(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<q4core::Data*> &outputStates, void **liveTable, void **liveOutputs = nullptr);
bool Q4CudaGdnVerifyBatchWithGate(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &lastRecurrentStates,
    q4core::Data &coreAttnOut,
    const std::vector<q4core::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale,
    const std::vector<q4core::Data*> &outputStates, void **liveTable, void **liveOutputs,
    Q4GdnSequenceOutputGate *gate);
void Q4RecurrentGatedDeltaRuleBatch(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b, std::vector<q4core::Data*> &last_recurrent_states, q4core::Data &core_attn_out, float qScale = 1.0f);
bool Q4RecurrentGatedDeltaRuleBatchDevicePointers(
    q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &g, q4core::Data &b,
    q4core::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    q4core::Data &core_attn_out, float qScale = 1.0f);
void Q4RecurrentGatedDeltaRuleBatchFromConvBa(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    std::vector<q4core::Data*> &last_recurrent_states, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
void Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposed(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    std::vector<q4core::Data*> &last_recurrent_states, q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool Q4RecurrentGatedDeltaRuleBatchFromConvBaDevicePointers(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedDevicePointers(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    q4core::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool Q4RecurrentGatedDeltaRuleBatchFromConvBaTransposedSlots(
    q4core::Data &convOutput, q4core::Data &ba, q4core::Data &normWeight,
    q4core::Data &aLog, q4core::Data &dtBias,
    void *cudaStatePool, void *cudaSlotIds, int batch,
    q4core::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
void Q4ChunkGatedDeltaRulePrefill(q4core::Data &q, q4core::Data &k, q4core::Data &v,
    q4core::Data &g, q4core::Data &attn, q4core::Data &k_cumdecay,
    q4core::Data &last_recurrent_state, q4core::Data &core_attn_out);
bool Q4ChunkGatedDeltaRuleVarlenPrefillNative(
    q4core::Data &q, q4core::Data &k, q4core::Data &v,
    q4core::Data &g, q4core::Data &attn,
    q4core::Data &k_cumdecay, q4core::Data &last_recurrent_state,
    const std::vector<int> &seqLens, q4core::Data &core_attn_out,
    const q4core::Data *decay_mask = nullptr,
    bool apply_decay_mask = false);
}
