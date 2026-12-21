//
// Created by huangyuyang on 6/13/23.
//

#ifndef FASTQ4_CPUDEVICE_H
#define FASTQ4_CPUDEVICE_H

#include "devices/cpu/alivethreadpool.h"
#include "device.h"
#include "alivethreadpool.h"

namespace q4core {
    void DoCpuLinearReshape(Data &input, Data &weight, Data &output);
    void DoCpuLinear(Data &input, Data &weight, const Data &bias, Data &output);

    void DoCpuGegluReshape(Data &input, Data &output);
    void DoCpuGeglu(Data &input, Data &output);
    void DoCpuSwigluReshape(Data &input, Data &output);
    void DoCpuSwiglu(Data &input, Data &output);
    
    void DoCpuCatDirect(Data &input0, Data &input1, int axis);

    struct MultiThreadFloat32ToBFloat16Op : MultiThreadBaseOp {
        float *input;
        uint16_t *output;
        int len;

        MultiThreadFloat32ToBFloat16Op (float *input, uint16_t *output, int len) :
                input(input), output(output), len(len) {}

        void Run();
    };

    struct MultiThreadFloat32ToQ8KOp : MultiThreadBaseOp {
        float *input;
        uint8_t *output;
        int len;
        int ggmlType;

        MultiThreadFloat32ToQ8KOp (float *input, uint8_t *output, int len, int ggmlType) :
                input(input), output(output), len(len), ggmlType(ggmlType) {}

        void Run();
    };

    struct MultiThreadOnlineQuantizationOp : MultiThreadBaseOp {
        float *input;
        uint8_t *output;
        LowBitConfig *configs;
        int n, m, group, groupCnt;
        float *inputSums, *iscales, *izeros;
        int permuteType;

        MultiThreadOnlineQuantizationOp (float *input, uint8_t *output, LowBitConfig *configs, int n, int m, int group, int groupCnt,
                                        float *inputSums, float *iscales, float *izeros, 
                                        int permuteType) :
                input(input), output(output), configs(configs), n(n), m(m), group(group), groupCnt(groupCnt), 
                inputSums(inputSums), iscales(iscales), izeros(izeros),
                permuteType(permuteType) {} ;

        void Run();
    };

    struct MultiThreadSwigluGptOssOp : MultiThreadBaseOp {
        float *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadSwigluGptOssOp (float *input, int mid, int len, float *output,
                             int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadSwigluOp : MultiThreadBaseOp {
        float *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadSwigluOp (float *input, int mid, int len, float *output,
                             int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadGegluOp : MultiThreadBaseOp {
        float *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadGegluOp (float *input, int mid, int len, float *output,
                            int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadCrossSwigluOp : MultiThreadBaseOp {
        float *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadCrossSwigluOp (float *input, int mid, int len, float *output,
                             int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadSwigluFloat16Op : MultiThreadBaseOp {
        uint16_t *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadSwigluFloat16Op (uint16_t *input, int mid, int len, uint16_t *output,
                             int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadGegluFloat16Op : MultiThreadBaseOp {
        uint16_t *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadGegluFloat16Op (uint16_t *input, int mid, int len, uint16_t *output,
                             int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadSwigluBFloat16Op : MultiThreadBaseOp {
        uint16_t *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadSwigluBFloat16Op (uint16_t *input, int mid, int len, uint16_t *output,
                             int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadGegluBFloat16Op : MultiThreadBaseOp {
        uint16_t *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadGegluBFloat16Op (uint16_t *input, int mid, int len, uint16_t *output,
                             int n, int inputStride, int outputStride) :
            input(input), mid(mid), len(len), output(output),
            n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadInt4GroupLinearOp : MultiThreadBaseOp {
        float *inputData;
        uint8_t *weightData;
        float *biasData, *outputData;
        uint16_t *mins, *scales;
        int n, m, k, st, end, group, groupCnt;

        MultiThreadInt4GroupLinearOp(float *inputData, uint8_t *weightData, float *biasData, float *outputData,
                                uint16_t *mins, uint16_t *scales, int n, int m, int k, int st, int end, int group, int groupCnt) : 
            inputData(inputData), weightData(weightData), biasData(biasData), outputData(outputData), mins(mins), scales(scales),
            n(n), m(m), k(k), st(st), end(end), group(group), groupCnt(groupCnt) {}

        void Run();
    };
    
    // Causal Mask: mask[i][j] = (lastlen + i < j)
    struct MultiThreadSoftmaxOp : MultiThreadBaseOp {
        float *value;
        int n, m, lastlen;

        MultiThreadSoftmaxOp(float *value, int n, int m, int lastlen) : value(value), n(n), m(m), lastlen(lastlen) {}

        void Run();
    };

    struct MultiThreadSiluOp : MultiThreadBaseOp {
        float *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadSiluOp (float *input, int len, float *output,
                           int n, int inputStride, int outputStride) :
                input(input), len(len), output(output),
                n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    struct MultiThreadGeluOp : MultiThreadBaseOp {
        float *input, *output;
        int mid, len, n, inputStride, outputStride;

        MultiThreadGeluOp (float *input, int len, float *output,
                           int n, int inputStride, int outputStride) :
                input(input), len(len), output(output),
                n(n), inputStride(inputStride), outputStride(outputStride) {}

        void Run();
    };

    // q布局: [qlen, qdim]
    // k布局: [klen, qdim]
    // v布局: [klen, vdim]
    // output布局: [qlen, vdim]
    // Causal Mask: mask[i][j] = (lastlen + i < j)
    struct MultiThreadSingleAttentionCausalOp : MultiThreadBaseOp {
        float *qd, *kd, *vd, *od;
        float scale;
        int qlen, qdim, lastlen, klen, vdim;

        MultiThreadSingleAttentionCausalOp(float *qd, float *kd, float *vd, float *od,
                                           float scale, int qlen, int qdim, int lastlen, int klen, int vdim) :
                qd(qd), kd(kd), vd(vd), od(od),
                scale(scale), qlen(qlen), qdim(qdim),
                lastlen(lastlen), klen(klen), vdim(vdim) {}

        void Run();
    };

    void SiluMultiThread(float *input, int len, float *output,
                         int n, int inputStride, int outputStride, AliveThreadPool *pool);

    void GeluMultiThread(float *input, int len, float *output,
                         int n, int inputStride, int outputStride, AliveThreadPool *pool);

    void SoftmaxMultiThread(float *input, int n, int m, int lastlen, AliveThreadPool *pool);
    void SwigluMultiThread(float *input, int mid, int len, float *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);
    void GegluMultiThread(float *input, int mid, int len, float *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);
    void SwigluMultiThreadFloat16(uint16_t *input, int mid, int len, uint16_t *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);
    void GegluMultiThreadFloat16(uint16_t *input, int mid, int len, uint16_t *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);
    void SwigluMultiThreadBFloat16(uint16_t *input, int mid, int len, uint16_t *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);
    void GegluMultiThreadBFloat16(uint16_t *input, int mid, int len, uint16_t *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);
    void CrossSwigluMultiThread(float *input, int mid, int len, float *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);
    void SwigluGptOssMultiThread(float *input, int mid, int len, float *output,
        int n, int inputStride, int outputStride, AliveThreadPool *pool);

    void MultiplyInt4GroupMultiThreadLaunch(uint8_t *a, uint8_t *b, float *c, int n, int m, int k,
        int *weightSums, float *weightMins, float *scales, float *bias,
        std::vector <float> &inputSums, std::vector <float> &iscales, std::vector <float> &izeros,
        std::vector <LowBitConfig> &configs, int startTid, int threadNum, int group, int groupCnt,
        std::vector<q4core::MultiThreadBaseOp*> &ops, AliveThreadPool *pool);


    class CpuDevice : public BaseDevice {
    public:
        CpuDevice ();

        int threads = 4;
    };

    class CpuToFloat16 : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuToFloat32 : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuConvertToFloat16 : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuConvertToFloat32 : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuToBFloat16 : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuConvertToBFloat16 : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuAttention : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    protected:
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuMergeMOE : public BaseOperator {
    protected:
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuEmbedding : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuEmbeddingDirect : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuLayerNormOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuRMSNormOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuRMSNormExOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4GroupedRMSNormOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4PLEGateOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4PLECausalConvOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4HyperMixOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4HyperProjectOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4HyperPrepareOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4HyperInjectOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4HyperCombineOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4HyperCombineRMSNormOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4QSASelectOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4QSABuildMaskOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4SparseAttentionOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuCausalDepthwiseConv1DDecodeOp : public BaseOperator {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuCausalDepthwiseConv1DPrefillOp : public BaseOperator {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuQwen4GatedDeltaRuleDecodeOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuLinearOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    protected:
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // inputChannels = outputChannels = group的conv1d
    // 逐通道conv, 首用于Qwen3_next中的GDN结构
    class CpuSplitOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuCatOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuPadOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuRepeatOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuRepeatAddToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas,
                 const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuCopyOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuScaleQRatoryOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuCatDirectOp : public BaseOperator {
        protected:
            void  Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuMatMulOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuMatMulTransBOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuSoftMaxOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuSiluOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuSigmoidOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuSigmoidMulToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuExpOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuGeluOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuGeluNewOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuGegluOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuSwigluOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuMambaSoftplusOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuMulOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuMulToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuAddToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuTransferAttnOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuChunkGatedDeltaRulePrefillOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuCausalMaskOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };
    
    class CpuTopKOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuSelectExpertOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuPermuteOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuPermuteSelfOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuRopeEncodingOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuInterleavedRopeOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuCumSumLastDimOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class CpuMakeDecayMaskOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 分页注意力
    class CpuAttentionPagedOp : public BaseOperator {
        friend class CpuAttentionPagedBatchOp;
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 分页缓存追加
    class CpuAppendPagedCacheOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 分页缓存批量追加
    // 分页注意力批量
    class CpuAttentionPagedBatchOp : public BaseBatchOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 生成分页批量参数
    class CpuGeneratePagedBatchParamsOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 生成 AppendPagedCacheBatch 所需的 insertIndexs、insertPositions
    class CpuGenerateAppendPagedCacheBatchParamsOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };
}

#endif //FASTQ4_CPUDEVICE_H
