#pragma once

#include "cuda_common.cuh"

// Device-resident request/chunk offsets shared by the ragged GDN frontend,
// recurrent kernels, and output layout conversion.  The backing storage is
// owned by a per-worker CUDA cache; callers must only retain this view until
// the next call made by the same worker with different sequence lengths.
struct Q4CudaRaggedGdnMetadataView {
    const int *tokenOffsets = nullptr;
    const int *chunkOffsets = nullptr;
    const int *chunkTokenBases = nullptr;
    const int *chunkValidTokens = nullptr;
    int batch = 0;
    int totalTokens = 0;
    int totalChunks = 0;
    int maxChunks = 0;
    int maxPaddedTokens = 0;
};

extern "C" {
void Q4CudaShiftAppendWindow(uint8_t *cache, const uint8_t *newToken, int channels, int window, int unitSize);
void Q4CudaRepeat(void *input, void *output, int outer, int repeatTimes, int inputStride, int outputStride0, int outputStride1, int copyLen);
void Q4CudaPagedCacheCopy(uint8_t *pagedData, int pageIdx, int pageLen, int numHeads, int headDim,
                               q4core::DataType dstType, uint8_t *inputData, q4core::DataType srcType,
                               int seqLen, int inputOffset, int copyLen, int pageOffset);
bool Q4CudaPagedCacheCopyMultiPage(uint8_t *pagedData, const int *pageIdxHost, int pageCount,
                                        int firstPageOffset, int pageLen, int numHeads, int headDim,
                                        q4core::DataType dstType, uint8_t *inputData,
                                        q4core::DataType srcType, int seqLen);
// Append a packed ragged batch laid out as [heads, totalTokens, headDim] into
// paged KV storage. All routing metadata lives on the device, so the launch is
// reusable from a CUDA Graph while page ids and in-page offsets change.
bool Q4CudaPagedCacheAppendPackedBatch(
        uint8_t *pagedData,
        const int32_t *qSizes, const int32_t *pageSizes,
        const int32_t *pageIndexs, const int32_t *baseTokenLens,
        int batch, int totalTokens, int pageLen, int numHeads, int headDim,
        q4core::DataType dstType, const uint8_t *inputData,
        q4core::DataType srcType);
bool Q4CudaPreparePagedBatchParamsSingle(
    int32_t *qSizes, int32_t *pageSizes, int32_t *pageIndexs,
    int32_t *lastPageLens, const int *pageIdxHost, int pageIndexCount,
    int totalPages, int qSize, int lastPageLen);
// Upload the paged batch parameters via a kernel carrying the values in its
// parameter space (upstream #722): bounded chunks fit legacy 4 KiB limits,
// avoid blocking pageable H2D copies, and can be captured by a CUDA Graph.
// Returns false for unsupported sizes; callers keep the memcpy fallback.
bool Q4CudaUploadPagedIntParams(
    int32_t *qSizes, int qSizesCount,
    int32_t *pageSizes, int pageSizesCount,
    int32_t *pageIndexs, int pageIndexsCount,
    int32_t *lastPageLens, int lastPageLensCount,
    const int *qSizesHost, const int *pageSizesHost,
    const int *pageIndexsHost, const int *lastPageLensHost);
void Q4CudaPagedCacheCopyBatch(uint8_t *pagedData, int32_t *pageIdxArray, int32_t *pageOffsetArray,
                                    int pageLen, int batch, int numHeads, int headDim,
                                    q4core::DataType dstType, uint8_t *inputData, q4core::DataType srcType,
                                    bool sync = true);

bool Q4FloatToHalf(void *a, void *b, int len);
bool Q4HalfToFloat(void *a, void *b, int len);
bool Q4BF16ToFloat(void *a, void *b, int len);
bool Q4FloatToBF16(void *a, void *b, int len);
bool Q4BF16ToHalf(void *a, void *b, int len);
bool Q4HalfToBF16(void *a, void *b, int len);

void Q4Reduce(uint8_t *output, uint8_t* partOutput, int len, int threadNum, q4core::DataType dataType);

bool Q4CudaGGUFEmbedding(const q4core::Data &input, const q4core::Data &weight, q4core::Data &output);
// Write repeated packed embedding rows to caller-provided FLOAT32 CUDA storage.
bool Q4CudaGGUFEmbeddingRepeat(const q4core::Data &input, const q4core::Data &weight,
                                   q4core::Data &output, int repeats);
bool Q4CudaEmbedding(const q4core::Data &input, const q4core::Data &weight, q4core::Data &output);
bool Q4CudaEmbeddingDirect(const q4core::Data &input, const q4core::Data &weight, q4core::Data &output);
bool Q4CudaAttention(const q4core::Data &q, const q4core::Data &k, const q4core::Data &v,
                          const q4core::Data &mask, const q4core::Data &output, int group, float scale, int maskType);
bool Q4CudaGeluNew(const q4core::Data &input, q4core::Data &output);
bool Q4CudaGelu(const q4core::Data &input, q4core::Data &output);
bool Q4CudaGeglu(const q4core::Data &input, q4core::Data &output);
bool Q4CudaRelu(const q4core::Data &input, q4core::Data &output);
bool Q4CudaSilu(const q4core::Data &input, q4core::Data &output);
bool Q4CudaSigmoid(const q4core::Data &input, q4core::Data &output);
bool Q4CudaSigmoidMulTo(q4core::Data &input,
                             const q4core::Data &gate);
bool Q4CudaClamp(q4core::Data &input, bool hasMin, float minValue, bool hasMax, float maxValue);
bool Q4CudaGlm5NextClampedSilu(const q4core::Data &input, float limit, q4core::Data &output);

// Input must already use V4.1's block-32 activation quantization.
// FP32 routed-expert sum and BF16 shared expert, with an explicit BF16
// rounding boundary before the HC residual transform.
// Round each FP32 local branch to BF16, then round their sum to BF16.
// The distinct output is ready for a BF16 collective; inputs are not modified.
bool Q4CudaMoeJoinBFloat16(const float *routed, const float *shared,
                                        void *output, int count);
// BF16 routed rows: preserve activation rounding before block-32 FP8 quantization.
bool Q4CudaGroup32BFloat16SwigluQuantized(const void *input, void *output,
        int rows, int intermediate, float limit, const float *routeScales);
bool Q4CudaGroup32SharedSwiglu(const q4core::Data &input, float limit, q4core::Data &output);
bool Q4CudaGroup32SharedSwigluQuantized(const q4core::Data &input, float limit, q4core::Data &output, const float *routeScales = nullptr);
bool Q4CudaExp(const q4core::Data &input, q4core::Data &output);
bool Q4CudaMambaSoftplus(const q4core::Data &input, q4core::Data &output, q4core::Data &aLogData, q4core::Data &dtBiasData, float outputScale = 1.0f);
bool Q4CudaSigmoidMambaSoftplus(q4core::Data &sigmoidInputOutput, const q4core::Data &softplusInput, q4core::Data &softplusOutput, const q4core::Data &aLogData, const q4core::Data &dtBiasData);
bool Q4CudaSigmoidMambaSoftplusCombinedFloat16(
        const q4core::Data &input,
        const q4core::Data &aLogData,
        const q4core::Data &dtBiasData,
        int batch, int seqLen, int inputChannels,
        int baOffset, int channels,
        q4core::Data &sigmoidOutput,
        q4core::Data &softplusOutput);
bool Q4CudaSwiglu(const q4core::Data &input, q4core::Data &output);
bool Q4CudaCrossSwiglu(const q4core::Data &input, q4core::Data &output);
bool Q4CudaCopy(const q4core::Data &input, q4core::Data &output);
bool Q4CudaAdd(const q4core::Data &input, float v, q4core::Data &output);
bool Q4CudaMul(const q4core::Data &input, float v, q4core::Data &output);
bool Q4CudaSoftmax(const q4core::Data &input, q4core::Data &output, int axis);
bool Q4CudaAddTo(q4core::Data &input0, const q4core::Data &input1, float alpha);
bool Q4CudaRepeatAddTo(q4core::Data &input0,
                            const q4core::Data &input1,
                            int outer, int outputStride,
                            int inputStride, float alpha);
bool Q4CudaMulTo(q4core::Data &input0, const q4core::Data &input1, float alpha);
bool Q4CudaSiluMulTo(q4core::Data &gate, const q4core::Data &up);
bool Q4CudaMulToCausalMask(q4core::Data &input0,
                                const q4core::Data &input1,
                                float alpha, int base, float maskValue);
bool Q4CudaMulCausalMask(const q4core::Data &input0,
                              const q4core::Data &input1,
                              q4core::Data &output,
                              float alpha, int base, float maskValue);
bool Q4CudaAttentionMask(q4core::Data &input, const q4core::Data &mask, float maskValue);
bool Q4CudaTransferAttn(q4core::Data &input);
bool Q4CudaCumSumLastDim(q4core::Data &input);
bool Q4CudaCausalMask(q4core::Data &input, int base, float maskValue);
bool Q4CudaMakeDecayMask(q4core::Data &input, q4core::Data &output);
bool Q4CudaCumSumLastDimMakeDecayMask(q4core::Data &input,
                                           q4core::Data &output);
bool Q4CudaCumSumDecayMaskNegMulCausal(
        q4core::Data &input, const q4core::Data &matrix,
        q4core::Data &decayMask, q4core::Data &output);
bool Q4CudaApplyChunkDecayByLastLogG(q4core::Data &input, const q4core::Data &g);

bool Q4CudaRMSNorm(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float eps);
bool Q4CudaRMSNormCombinedQKFloat16(
        const q4core::Data &qkvInput, const q4core::Data &weight,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float eps,
        q4core::Data &q, q4core::Data &k);
bool Q4CudaGdnConvPostConvExactFloat16(
        const q4core::Data &qkvInput, const q4core::Data &convWeight,
        q4core::Data &convState, const q4core::Data &normWeight,
        const q4core::Data &gInput, const q4core::Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        q4core::Data &q, q4core::Data &k, q4core::Data &v,
        q4core::Data &g, q4core::Data &beta,
        q4core::Data &kBeta, q4core::Data &vBeta);
// Benchmark/validation entry. threadCount == 0 selects the legacy launch;
// threadCount == 32 selects the exact FP16 channel-128 specialization.
bool Q4CudaRMSNormFloat16WithThreadCount(const q4core::Data &input, q4core::Data &weight,
                                              q4core::Data &output, float eps, int threadCount);
// Benchmark/validation entry. threadCount == 0 selects the legacy launch;
// threadCount == 256 selects the exact BF16 channel-3072 specialization.
bool Q4CudaRMSNormBFloat16WithThreadCount(const q4core::Data &input, q4core::Data &weight,
                                               q4core::Data &output, float eps, int threadCount);
bool Q4CudaRMSNormPart(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float eps, int start, int end);

// 计算每个 outer 行在 [start, end) 范围内的 sum(x^2) (FP32)，用于多卡 RMSNorm 的跨卡归约。
// outer 与通道的物理布局来自 input；output sumOut 长度为 outer。
// 同时如果 copyInput == true 且 input != outputBuffer，会把 input 完整内容拷到 outputBuffer（用于后续 apply 阶段就地写回）。
bool Q4CudaRMSNormPartSum2(const q4core::Data &input, float *sumOut, int start, int end);
// 给定外部已经聚合好的 sumIn（长度 outer，FP32），按 partChannelsGlobal 计算 scale，并对 input[start:end) 做 weight * scale 写到 output。
// input == output 时为 in-place 操作；start/end 可以是 input 局部坐标，weight 物理上是与 partLocal 对齐的局部权重。
bool Q4CudaRMSNormPartApply(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, const float *sumIn, float eps, int start, int end, int partChannelsGlobal);
bool Q4CudaRMSNormSiluMulFloat16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &gateInput, q4core::Data &output, float eps);
bool Q4CudaRMSNormSiluMulFloat16WithThreadCount(
    const q4core::Data &input, q4core::Data &weight, const q4core::Data &gateInput,
    q4core::Data &output, float eps, int threadCount);
bool Q4CudaRMSNormSiluMulFloat16CombinedGate(
    const q4core::Data &input, q4core::Data &weight,
    const q4core::Data &combinedGateInput,
    int gateOffset, int gateHeads,
    q4core::Data &output, float eps);
bool Q4CudaRMSNormSiluMulFloat16HeadMajorCombinedGate(
    const q4core::Data &headMajorInput, q4core::Data &weight,
    const q4core::Data &combinedGateInput,
    int batch, int seqLen,
    int gateOffset, int gateHeads,
    q4core::Data &output, float eps);
bool Q4CudaLayerNorm(const q4core::Data &input, q4core::Data &gamma, q4core::Data &beta, q4core::Data &output, int axis);
bool Q4CudaTopK(const q4core::Data &input, q4core::Data &output, int topk);
bool Q4CudaSelectExpert(const q4core::Data &logits, const q4core::Data *gateBias,
    q4core::Data &index, q4core::Data &score, int topk, bool needNorm, float routeScale);
bool Q4CudaFusedSoftmaxSelectExpert(const q4core::Data &logits, const q4core::Data *gateBias,
    q4core::Data &index, q4core::Data &score, int topk, bool needNorm, float routeScale);
bool Q4CudaFusedSigmoidSelectExpert(const q4core::Data &logits, const q4core::Data *gateBias,
    q4core::Data &index, q4core::Data &score, int topk, bool needNorm, float routeScale);
// Remap global expert ids in [expertStart, expertEnd) to local ids. Remote slots
// become index -1 with score 0 so fused MoE kernels can skip them entirely.
bool Q4CudaMaskAndRemapExpertsForLocalRange(q4core::Data &index, q4core::Data &score,
                                                 int expertStart, int expertEnd);
bool Q4CudaPermute(q4core::Data &input, const std::vector<int> &axis);
bool Q4CudaPermuteTo(const q4core::Data &input, q4core::Data &output,
                          const std::vector<int> &axis);

bool Q4CudaConv1DPerChannelFloat32(const q4core::Data &input, q4core::Data &weight, q4core::Data &bias, int inputChannels, int outputChannels, int kernel, int stride, int pad, q4core::Data &output);
bool Q4CudaConv1DPerChannelSiluSingleTokenFloat16(const q4core::Data &input, q4core::Data &weight, q4core::Data &bias, q4core::Data &output);
bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16(q4core::Data &cache, const q4core::Data &newToken, q4core::Data &weight, q4core::Data &bias, q4core::Data &output);
bool Q4CudaShiftAppendConv1DPerChannelSiluTwoTokenFloat16(q4core::Data &cache, const q4core::Data &newTokens, q4core::Data &weight, q4core::Data &bias, q4core::Data &output, q4core::Data *firstTokenCache = nullptr);
bool Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16(q4core::Data &cache, const q4core::Data &newTokens, q4core::Data &weight, q4core::Data &bias, q4core::Data &output, q4core::Data **tokenCaches, int numTokenCaches);
bool Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointers(
    const std::vector<q4core::Data*> &caches, const q4core::Data &newTokens,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output,
    const std::vector<q4core::Data*> &tokenCaches, int numTokenCaches,
    int tokenMajorInputOffset = 0);
bool Q4CudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointersWithTable(
    const std::vector<q4core::Data*> &caches, const q4core::Data &newTokens,
    q4core::Data &weight, q4core::Data &bias, q4core::Data &output,
    const std::vector<q4core::Data*> &tokenCaches, int numTokenCaches,
    int tokenMajorInputOffset, void **liveTable);
bool Q4CudaShiftAppendConv1DPerChannelSiluRaggedPrefillFloat16BatchPointers(
    const std::vector<q4core::Data*> &caches, const q4core::Data &newTokens,
    const std::vector<int> &seqLens, q4core::Data &weight,
    q4core::Data &bias, q4core::Data &output);
bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchPointers(const std::vector<q4core::Data*> &caches, const q4core::Data &newToken, q4core::Data &weight, q4core::Data &bias, q4core::Data &output);
bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchDevicePointers(void *cudaCachePointers, int batch, const q4core::Data &firstCache, const q4core::Data &newToken, q4core::Data &weight, q4core::Data &bias, q4core::Data &output);
bool Q4CudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchSlots(void *cudaCachePool, void *cudaSlotIds, int batch, const q4core::Data &firstCache, const q4core::Data &newToken, q4core::Data &weight, q4core::Data &bias, q4core::Data &output);

bool Q4CudaPackRaggedGdnPrefillFloat16(
    const q4core::Data &q, const q4core::Data &k,
    const q4core::Data &v, const q4core::Data &b,
    const q4core::Data &g, const std::vector<int> &seqLens,
    int paddedSeqLen, float qScale,
    q4core::Data &qPadded, q4core::Data &kPadded,
    q4core::Data &vPadded, q4core::Data &bPadded,
    q4core::Data &gPadded);
bool Q4CudaUnpackRaggedGdnPrefillFloat16(
    const q4core::Data &padded, const std::vector<int> &seqLens,
    q4core::Data &ragged);
bool Q4CudaPackRaggedGdnPrefillChunksFloat16(
    const q4core::Data &q, const q4core::Data &k,
    const q4core::Data &v, const q4core::Data &b,
    const q4core::Data &g, const std::vector<int> &seqLens,
    int chunkSize, float qScale,
    q4core::Data &qPacked, q4core::Data &kPacked,
    q4core::Data &vPacked, q4core::Data &bPacked,
    q4core::Data &gPacked);
bool Q4CudaUnpackRaggedGdnPrefillChunksFloat16(
    const q4core::Data &packed, const std::vector<int> &seqLens,
    int chunkSize, q4core::Data &ragged);
bool Q4CudaGetRaggedGdnMetadata(
    const std::vector<int> &seqLens, int chunkSize,
    Q4CudaRaggedGdnMetadataView &view);

bool Q4CudaConv2DFloat32(const q4core::Data &input, q4core::Data &weight, q4core::Data &bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, q4core::Data &output);

bool Q4CudaBatchMatMul(const q4core::Data &input0, const q4core::Data &input1, q4core::Data &output,
                                  int input0Spatial, int input1Spatial, int outputSpatial,
                                  int input0Stride, int input1Stride,
                                  int batch, int n, int m, int k, float alpha);
// Dense [batch, rows, channels] projections with the same one-row cuBLAS
// calls as decode. Read/write strided rows directly, without Split/Cat copies.
bool Q4CudaBatchMatMulSingleRows(const q4core::Data &input,
    const q4core::Data &weight, q4core::Data &output, bool transposeWeight, float alpha = 1.0f);
bool Q4CudaBatchMatMulTransB(const q4core::Data &input0, const q4core::Data &input1, q4core::Data &output,
                              int input0Spatial, int input1Spatial, int outputSpatial,
                              int input0Stride, int input1Stride,
                              int batch, int n, int m, int k, float alpha);
bool Q4CudaBatchMatMulTransBHeadMapped(
    const q4core::Data &input0, const q4core::Data &input1,
    q4core::Data &output, int headGroup, float alpha = 1.0f);
bool Q4CudaRotatePosition2D(q4core::Data &data, const q4core::Data &positionIds,
                                 const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim);
bool Q4CudaNearlyRotatePosition2D(q4core::Data &data, const q4core::Data &positionIds,
                                 const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim, int positionStride);
bool Q4CudaLlamaRotatePosition2D(q4core::Data &data, const q4core::Data &positionIds,
                                 const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim);
bool Q4CudaLlamaRotatePosition2DPart(q4core::Data &data, const q4core::Data &positionIds,
                                 const q4core::Data &sinData, const q4core::Data &cosData, int rotaryDim, int part);
// Fused contiguous head-wise FP16 RMSNorm + RoPE. Returns false for layouts
// not covered by this fast path; callers retain the ordinary operators.
bool Q4CudaRMSNormRope(q4core::Data &input, q4core::Data &weight,
        const q4core::Data &positions, float eps, int rotateDim,
        float theta, float ropeScale, bool preciseFreq = false);
bool Q4CudaRopeEncoding(q4core::Data &data, const q4core::Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale, bool preciseFreq = false);
bool Q4CudaInterleavedRope(q4core::Data &data, const q4core::Data &positionIds, int rotaryDim,
                                      int sectionT, int sectionH, int sectionW,
                                      float ropeTheta, float ropeScale);
struct Q4PackedPageTable {
    const int32_t *qSizes, *pageSizes, *pageIndices, *baseTokenLens;
    int batch, pageLen;
};

bool Q4CudaAttentionBatch(q4core::Data **q, q4core::Data **k, q4core::Data **v,
                          q4core::Data **mask, q4core::Data **output, int group, float scale, int batch);
bool Q4CudaHalfAttention(const q4core::Data &q, const q4core::Data &k, const q4core::Data &v,
                          const q4core::Data &mask, const q4core::Data &output, int group, float scale, int maskType);
bool Q4CudaDFlashAttention(
                          const q4core::Data &q,
                          const q4core::Data &k,
                          const q4core::Data &v,
                          q4core::Data &output,
                          int group, float scale,
                          int runtimeBlockSize, int slidingWindow);
bool Q4CudaHalfPagedAttention(q4core::Data &q, q4core::Data &k, q4core::Data &v, q4core::Data &output, int group, float scale, bool inited = false);
bool Q4CudaHalfPagedAttentionBatch(q4core::Data &q, q4core::Data &kCaches, q4core::Data &vCaches, q4core::Data &qSizes, q4core::Data &pageSizes, q4core::Data &pageIndexs, q4core::Data &lastPageLens, q4core::Data &output, int group, float scale, int attentionType, bool inited = false, bool sync = true, bool enableCudaGraph = false, int flashInferCudaGraph = -1, int windowLeft = -1);
// Contiguous FP16 [n,m] x [k,m]^T, FP32 accumulation, FP16 output.
// Explicit opt-in for models whose routing requires FP32 reductions.
bool Q4CudaHalfMatMulFloat16Fp32(const void *input, const void *weight, void *output, int n, int m, int k);
bool Q4CudaHalfMatMulFloat16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k, bool addTo = false);
// Runs up to four no-bias FP16 projections sharing a dense input. The registry
// selects cuBLAS or tiled native reductions for the actual shape; physical tile
// sizes do not limit logical rows. Off mode retains the original selection.
bool Q4CudaHalfMultiLinear(
    const q4core::Data &input, const q4core::Data *const *weights,
    q4core::Data *const *outputs, int count);
bool Q4CudaBf16MultiLinear(
    const q4core::Data &input, const q4core::Data *const *weights,
    q4core::Data *const *outputs, int count);
bool Q4CudaQwen4HyperReadBf16(
    const q4core::Data &input, const q4core::Data *block,
    const q4core::Data *previousInjection, const q4core::Data &norm,
    const q4core::Data &down, const q4core::Data &up,
    const q4core::Data *inject, q4core::Data *residual,
    q4core::Data &mixed, q4core::Data *injection, int groups, float eps);
}
