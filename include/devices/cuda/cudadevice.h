//
// Created by huangyuyang on 6/14/23.
//

#ifndef FASTQ4_CUDADEVICE_H
#define FASTQ4_CUDADEVICE_H

#include "devices/cuda/moe_capture.h"
#include "device.h"

namespace q4core {
    void DoCudaAttentionReshape(Data &q, Data &v, Data &output);
    void DoCudaAttention(Data &q, Data &k, Data &v, Data &mask, Data &output, int group, float scale, int maskType);
    void DoCudaAttentionBatchReshape(Data **qs, Data **vs, Data **outputs, int batch);
    void DoCudaAttentionBatch(Data **qs, Data **ks, Data **vs, Data **masks, Data **outputs, int group, float scale, int batch);
    void DoCudaLinearReshape(Data &input, Data &weight, Data &output);
    bool IsCudaLinearDataTypeSupported(DataType inputType, DataType weightType, DataType biasType);
    void DoCudaLinear(Data &input, Data &weight, const Data &bias, Data &output);
    void DoCudaSwigluReshape(Data &input, Data &output);
    void DoCudaSwiglu(Data &input, Data &output);
    bool CanUseCudaCutlassSwigluLinear(int rows, bool tensorParallel = false);
    void DoCudaGegluReshape(Data &input, Data &output);
    void DoCudaGeglu(Data &input, Data &output);
    void DoCudaSplitReshape(Data &input, int axis, int start, int end, Data &output);
    void DoCudaSplit(Data &input, int axis, int start, int end, Data &output);
    void DoCudaCatDirect(Data &input0, Data &input1, int axis);
    void DoCudaCatDirectBatch(Data **input0s, Data **input1s, int batch, int axis);
    void DoCudaPermuteSelf(Data &input, const std::vector <int> &axis);
    void DoCudaMergeMOE(Data &input, Data &output, Data &index, Data &score, Data &w1, Data &w2, Data &w3, 
        Data **weights, Data **biass, float sharedScale, MoeGateType gateType = MoeGateSwiglu, int weightsBatch = -1, float swigluLimit = 0.0f, bool deepSeekV41 = false);
    // Eager reference for unsupported V4.1 layouts and numerical regression.
    // Requires the original expert allocations; unavailable after Marlin repack.
    void DoCudaMergeMOEV41Fallback(Data &input, Data &output, Data &index, Data &score,
        Data **weights, int weightsBatch, float sharedScale, float swigluLimit);
    void DoCudaFusedMOE(Data &input, Data &output, Data &index, Data &score,
        Data &gate, Data &up, Data &down, Data &w1,
        MoeGateType gateType = MoeGateSwiglu, float swigluLimit = 0.0f);
    void DoCudaAttentionPaged(Data &q, Data &k, Data &v, Data &output, int group, float scale, bool inited = false);
    
    class CudaDevice : public BaseDevice {
    public:
        CudaDevice ();

    };

    class CudaToFloat16 : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaToFloat32 : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaConvertToFloat16 : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaConvertToFloat32 : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaToBFloat16 : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaConvertToBFloat16 : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaAttention : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMergeAttention : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaLayerNormOp : public BaseOperator {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaEmbedding : public CpuEmbedding {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaEmbeddingDirect : public CpuEmbeddingDirect {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaRMSNormOp : public BaseOperator {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaChunkGatedDeltaRulePrefillOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaLinearOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaLinearSwigluOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSplitOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaRepeatOp : public CpuRepeatOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaRepeatAddToOp : public CpuRepeatAddToOp {
        void Run(Op opType, const DataDict &datas,
                 const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaCopyOp : public CpuCopyOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4GroupedRMSNormOp : public CpuQwen4GroupedRMSNormOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4PLEGateOp : public CpuQwen4PLEGateOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4PLECausalConvOp : public CpuQwen4PLECausalConvOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4HyperMixOp : public CpuQwen4HyperMixOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4HyperProjectOp : public CpuQwen4HyperProjectOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4HyperPrepareOp : public CpuQwen4HyperPrepareOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4HyperInjectOp : public CpuQwen4HyperInjectOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4HyperCombineOp : public CpuQwen4HyperCombineOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4HyperCombineRMSNormOp : public CpuQwen4HyperCombineRMSNormOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4QSASelectOp : public CpuQwen4QSASelectOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4QSABuildMaskOp : public CpuQwen4QSABuildMaskOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4SparseAttentionOp : public CpuQwen4SparseAttentionOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaCausalDepthwiseConv1DDecodeOp : public CpuCausalDepthwiseConv1DDecodeOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaCausalDepthwiseConv1DPrefillOp : public CpuCausalDepthwiseConv1DPrefillOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaQwen4GatedDeltaRuleDecodeOp : public CpuQwen4GatedDeltaRuleDecodeOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaScaleQRatoryOp : public CpuScaleQRatoryOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaCatOp : public CpuCatOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaPadOp : public CpuPadOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaCatDirectOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMatMulOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMatMulTransBOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSoftMaxOp : public BaseOperator {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaExpOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaGeluOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaGeluNewOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaGegluOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSiluOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSigmoidOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSigmoidMulToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMambaSoftplusOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSigmoidMambaSoftplusOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSwigluOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMulOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaAddToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMulToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaCausalMaskOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaTransferAttnOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaCumSumLastDimOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMakeDecayMaskOp : public CpuMakeDecayMaskOp {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaTopKOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaSelectExpertOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaFusedSelectExpertOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaPermuteSelfOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaRopeEncodingOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaInterleavedRopeOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CudaMergeMOE : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams) override;
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 分页注意力
    class CudaAttentionPagedOp : public CpuAttentionPagedOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 分页缓存追加
    class CudaAppendPagedCacheOp : public CpuAppendPagedCacheOp {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 分页缓存批量追加
    // 分页注意力批量
    class CudaAttentionPagedBatchOp : public CpuAttentionPagedBatchOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 生成分页批量参数
    class CudaGeneratePagedBatchParamsOp : public CpuGeneratePagedBatchParamsOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 生成 AppendPagedCacheBatch 所需的 insertIndexs、insertPositions
    class CudaGenerateAppendPagedCacheBatchParamsOp : public CpuGenerateAppendPagedCacheBatchParamsOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };
}

#endif //FASTQ4_CUDADEVICE_H
