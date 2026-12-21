//
// Created by huangyuyang on 8/2/24.
//

#ifndef FASTQ4_MULTICUDADEVICE_H
#define FASTQ4_MULTICUDADEVICE_H

#include "device.h"

namespace q4core {
    class MultiCudaDevice : public BaseDevice {
        
    private:
        CudaDevice *cudaDevice;

    public:
        MultiCudaDevice (CudaDevice *cudaDevice);

        // 是否可以运行某一个算子
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);

        // 对某一个算子进行形状推理
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);

        // 对某一个算子进行推理
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaLinearOp : public CudaLinearOp {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaToFloat16 : public CudaToFloat16 {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaToFloat32 : public CudaToFloat32 {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaConvertToFloat16 : public CudaConvertToFloat16 {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaConvertToFloat32 : public CudaConvertToFloat32 {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaToBFloat16 : public CudaToBFloat16 {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaConvertToBFloat16 : public CudaConvertToBFloat16 {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaSoftMaxOp : public CudaSoftMaxOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaSigmoidOp : public CudaSigmoidOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaSelectExpertOp : public CudaSelectExpertOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaLinearSwigluOp : public BaseOperator {
        bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaRMSNormOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaAddToOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaCatOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaSplitOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaSwigluOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaPermuteSelfOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaRopeEncodingOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaInterleavedRopeOp : public BaseOperator {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaCatDirectOp : public CudaCatDirectOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    // 标量乘：复制布局下逐卡就地执行，切分布局下每卡只处理本地分片。
    class MultiCudaMulOp : public CudaMulOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaAppendPagedCacheOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaAttentionPagedOp : public CudaAttentionPagedOp {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaAttentionPagedBatchOp : public BaseOperator {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaMLPOp : public CudaLinearOp {
        void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

    class MultiCudaMergeMOE : public CpuMergeMOE {
        void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);
    };

}

#endif //FASTQ4_MULTICUDADEVICE_H
