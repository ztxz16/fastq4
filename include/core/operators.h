#pragma once

#include "core/tensor.h"

namespace q4core {
    void ToDataType(const Data &input, DataType dataType);
    void ToDataType(const Data &input, Data &output, DataType dataType);

    // 与 ToDataType(input, dataType) 行为相同，但强制只在 CPU device 上完成转换。
    // 适用于希望权重保留在 CPU 上、避免被算子派发逻辑迁移到 GPU 的场景（例如不开 cuda_embedding 时的 embedding 权重）。
    void ToDataTypeForceCPU(const Data &input, DataType dataType);

    void MergeMOE(const Data &input, const Data &index, const Data &score,
                  std::vector<Data*> &weights, std::vector<Data*> &biass,
                  Data &w1, Data &w2, Data &w3, Data &curInput, Data &curOutput,
                  float sharedScale, Data &output, int layer, MoeActivationPrecision precision = MoeActivationPrecision::Preserve);

    void Attention(const Data &q, const Data &k, const Data &v, const Data &mask, Data &output,
                   int group, float scale, int attentionType);

    // Single-token causal depthwise convolution. The float32 state has shape
    // [batch, channels, kernel] and is shifted/updated in place; input is
    // [batch, channels, 1], output is float32 [batch, 1, channels].
    void CausalDepthwiseConv1DDecode(const Data &input, const Data &weight,
                                     Data &state, int kernel, bool silu,
                                     Data &output);

    // Multi-token causal depthwise convolution in token-major layout.
    // input is [batch, sequence, channels], the float32 state is
    // [batch, channels, kernel] and is updated in place. The output has the
    // same shape as input and is float32 by default; callers may request an
    // activation storage type without materializing a separate conversion.
    void CausalDepthwiseConv1DPrefill(const Data &input, const Data &weight,
                                      Data &state, int kernel, bool silu,
                                      Data &output);
    void CausalDepthwiseConv1DPrefill(const Data &input, const Data &weight,
                                      Data &state, int kernel, bool silu,
                                      Data &output, DataType outputType);

    void Embedding(const Data &input, Data &weight, Data &output);

    void RMSNorm(const Data &input, const Data &weight, float eps, Data &output);

    // Fused one-token GDN recurrence from packed, convolved Q/K/V and raw
    // alpha/beta gates.  The state remains float32; CPU and CUDA share this
    // executor contract, while backends may specialize common head sizes.
    void GatedDeltaRuleDecode(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output);

    // Small or general multi-token recurrence in token-major layout.  It
    // advances the same float32 state in causal token order while allowing a
    // backend to keep the whole sequence inside one operation.
    void GatedDeltaRuleSequence(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output,
            Data *stateOutput = nullptr);
    // Use a gate already activated in the model dtype.
    void GatedDeltaRuleSequence(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output,
            Data *stateOutput, bool betaIsProbability);

    // Qwen4-Exp hyper-connection primitives.  Keeping these behind the regular
    // executor lets CPU and CUDA share one model path while avoiding the many
    // Split/Cat/elementwise launches in the operator-composed reference.
    void Qwen4GroupedRMSNorm(const Data &input, const Data &weight,
                             float eps, int groups, Data &output);
    // PLE keeps the ngram table lookup on the host, but the projection tail
    // uses regular executor operations so CUDA does not round-trip the full
    // sequence through host memory. PLEGate produces float32 gated values;
    // PLECausalConv consumes the normalized values and returns both the
    // residual result and the next float32 convolution history.
    void Qwen4PLEGate(const Data &key, const Data &query,
                      const Data &value, int groups, Data &output);
    void Qwen4PLECausalConv(const Data &normalized, const Data &gated,
                            const Data &weight, const Data &history,
                            int kernel, int dilation, Data &output,
                            Data &newHistory);
    void Qwen4HyperMix(const Data &normalized, const Data &mixLogits,
                       int groups, Data &output);
    // Project low-rank logits and mix hyper-connection groups in one
    // executor operation. Backends may keep the rounded projection in its
    // native storage type instead of materializing a wider intermediate.
    void Qwen4HyperMixProjected(const Data &normalized,
                                const Data &lowRank, Data &upWeight,
                                int groups, Data &output);
    // Compute the two bias-free hyper-connection projections and apply their
    // prepare/injection activations.  Backends may fuse the independent
    // projections, while the executor contract remains available on CPU.
    // By default outputs retain the input type; outputType can request a
    // wider storage type without changing the projection arithmetic.
    void Qwen4HyperProject(const Data &normalized, Data &downWeight,
                           Data &injectionWeight, int groups,
                           Data &activated, Data &injection);
    void Qwen4HyperProject(const Data &normalized, Data &downWeight,
                           Data &injectionWeight, int groups,
                           Data &activated, Data &injection,
                           DataType outputType);
    // Fuse the low-rank scale and SiLU without changing either projection's
    // GEMM geometry or the independent injection-gate dataflow.
    void Qwen4HyperPrepare(const Data &lowRankProjection, int groups,
                           Data &activated);
    void Qwen4HyperInject(const Data &logits, int groups, Data &output);
    void Qwen4HyperCombine(const Data &hyperInput, const Data &blockOutput,
                           const Data &injection, int groups, Data &output);
    // Hyper-connection residual update followed by grouped RMSNorm.  The
    // residual is rounded to hyperInput's dtype before normalization, exactly
    // matching Qwen4HyperCombine + Qwen4GroupedRMSNorm while avoiding the
    // intermediate launch and reload. normalizedStorage optionally receives
    // the same normalized values in a caller-selected activation type.
    void Qwen4HyperCombineRMSNorm(
        const Data &hyperInput, const Data &blockOutput,
        const Data &injection, const Data &normWeight,
        float eps, int groups, Data &residual, Data &normalized);
    void Qwen4HyperCombineRMSNorm(
        const Data &hyperInput, const Data &blockOutput,
        const Data &injection, const Data &normWeight,
        float eps, int groups, Data &residual, Data &normalized,
        Data *normalizedStorage,
        DataType normalizedStorageType = DataType::FLOAT16);
    // Qwen4 QSA primitives. QSASelect scores compressed block keys, selects
    // the highest-scoring blocks, and expands them to sorted token indices.
    // queryStart >= 0 enables row-wise causal selection for prefill: row r can
    // only select keys [0, queryStart + r]. QSABuildMask converts the indices
    // to the standard attention-mask contract; SparseAttention consumes them
    // directly without materializing a sequence-by-context mask. All
    // operations are available through the normal CPU/CUDA executor.
    void Qwen4QSASelect(const Data &query, const Data &compressedKeys,
                        int keyLength, int heads, int headDim,
                        int tokenBudget, int compressRatio, Data &indices,
                        int queryStart = -1);
    void Qwen4QSABuildMask(const Data &indices, const Data &reference,
                           int keyLength, Data &mask);
    void Qwen4SparseAttention(const Data &query, const Data &key,
                              const Data &value, const Data &indices,
                              int group, float scale, Data &output);

    void LayerNorm(Data &input, Data &gamma, Data &beta, int axis, Data &output);

    void Linear(Data &input, Data &weight, const Data &bias, Data &output, bool keepTpReplicated = false);

    void LinearSwiglu(const Data &input, const Data &weight, const Data &bias, Data &middle, Data &output);

    bool CanRunLinearSwiglu(const Data &input, const Data &weight);

    void Split(const Data &input, int axis, int start, int end, Data &output);

    void Repeat(const Data &input, int axis, int repeatTimes, Data &output);

    // input0 += Repeat(input1, axis, repeatTimes) * alpha without
    // materializing the repeated tensor.
    void RepeatAddTo(Data &input0, const Data &input1, int axis,
                     int repeatTimes, float alpha = 1.0f);

    void Copy(const Data &input, Data &output);

    void Cat(const Data &input0, const Data &input1, int axis, Data &output);

    void Pad(const Data &input, int axis, int padSize, Data &output);

    void CatDirect(Data &input0, const Data &input1, int axis); // 直接把input1的数据拷贝到input0后面（需要input0提前扩容了足够的空间）

    void MatMul(const Data &input0, const Data &input1, Data &output, float alpha = 1.0, int group = 1);

    void MatMulTransB(const Data &input0, const Data &input1, Data &output, float alpha = 1.0, int group = 1);

    void Softmax(const Data &input, Data &output, int axis);

    void Silu(const q4core::Data &input, q4core::Data &output);

    void Sigmoid(const Data &input, Data &output);

    // input *= cast_like(input, sigmoid(gate)). The gate may be a scalar,
    // have the same shape as input, or broadcast over contiguous channels.
    void SigmoidMulTo(Data &input, const Data &gate);

    void Exp(const Data &input, Data &output);

    void Gelu(const Data &input, Data &output);

    void GeluNew(const Data &input, Data &output);

    void Geglu(const q4core::Data &input, q4core::Data &output);

    void Swiglu(const q4core::Data &input, q4core::Data &output);

    void MambaSoftplus(const Data &input, Data &aLog, Data &dtBias, Data &output);

    void SigmoidMambaSoftplus(Data &sigmoidInputOutput, const Data &softplusInput, Data &aLog, Data &dtBias, Data &softplusOutput);

    void Mul(const Data &input, float v, Data &output);

    void MulTo(Data &input0, const Data &input1); // input0 *= input1

    void CausalMask(Data &input, int base, float maskValue);

    void TransferAttn(Data &input);

    void ChunkGatedDeltaRulePrefill(Data &q, Data &k, Data &v, Data &g,
                                Data &attn, Data &k_cumdecay,
                                Data &last_recurrent_state, Data &core_attn_out);

    void AddTo(Data &input0, const Data &input1, float alpha = 1.0); // input0 += input1 * alpha

    void Permute(const Data &input, const std::vector<int> &axis, Data &output); // 转置

    void PermuteSelf(const Data &input, const std::vector<int> &axis); // 转置

    void TopK(const Data &input, Data &output, int topK); // 求topk

    void SelectExpert(const Data &logits, Data &index, Data &score, int topk, bool needNorm = false, float routeScale = 1.0f, const Data *gateBias = nullptr); // MOE专家选择

    void FusedSoftmaxSelectExpert(const Data &logits, Data &index, Data &score, int topk, bool needNorm = false, float routeScale = 1.0f, const Data *gateBias = nullptr); // Softmax与MOE专家选择融合

    // preciseFreq matches the inverse-frequency rounding of the former text RoPE tables.
    void RopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale, bool preciseFreq = false); // RoPE encoding，直接用rope_theta和rope_scale计算，无需sin/cos缓存

    void InterleavedRope(Data &input, const Data &positionIds, int rotaryDim,
                               int sectionT, int sectionH, int sectionW,
                               float ropeTheta, float ropeScale); // interleaved MRoPE

    void CumSumLastDim(Data &input);

    void MakeDecayMask(Data &input, Data &output);

}
