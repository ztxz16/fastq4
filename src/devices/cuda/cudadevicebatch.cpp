//
// Created by huangyuyang on 7/19/23.
//

#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"

#include "cuda_common.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "utils.h"

namespace q4core {
    void DoCudaCatDirectBatch(Data **input0s, Data **input1s, int batch, int axis) {
        std::vector <void*> dsts, srcs;
        std::vector <size_t> dpitchs, spitchs, widths, heights;
        dsts.resize(batch);
        srcs.resize(batch);
        dpitchs.resize(batch);
        spitchs.resize(batch);
        widths.resize(batch);
        heights.resize(batch);

        for (int b = 0; b < batch; b++) {
            Data &input0 = *input0s[b];
            Data &input1 = *input1s[b];

            if (input0.dims.size() == 0) {
                input0.Resize(input1.dims);
                Q4Check(input0.expansionDims.size() == input1.dims.size() &&
                                input1.dims[axis] <= input0.expansionDims[axis],
                                "CatDirect Error: input0's expansion size is not enough.\n");
                int outer = input1.Count(0) / input1.Count(axis);
                int input0Stride = input0.Count(axis);
                int input1Stride = input1.Count(axis);
                int inner = input0.strides[axis];
                int unitSize = input0.unitSize;

                dsts[b] = (input0.cudaData);
                dpitchs[b] = (input0Stride * unitSize);
                srcs[b] = (input1.cudaData);
                spitchs[b] = (input1Stride * unitSize);
                widths[b] = (input1.dims[axis] * inner * unitSize);
                heights[b] = (outer);
                continue;
            }

            int oldAxisDims = input0.dims[axis];
            input0.dims[axis] += input1.dims[axis];
            int outer = input0.Count(0) / input0.Count(axis);
            int input0Stride = input0.Count(axis);
            int input1Stride = input1.Count(axis);

            int inner = input0.strides[axis];
            int unitSize = input0.unitSize;

            dsts[b] = ((uint8_t *) input0.cudaData + oldAxisDims * inner * unitSize);
            dpitchs[b] = (input0Stride * unitSize);
            srcs[b] = (input1.cudaData);
            spitchs[b] = (input1Stride * unitSize);
            widths[b] = (input1.dims[axis] * inner * unitSize);
            heights[b] = (outer);
        }

        Q4CudaMemcpy2DDeviceToDeviceBatch(dsts.data(), dpitchs.data(), srcs.data(),
                                               spitchs.data(), widths.data(), heights.data(), dsts.size());
    }

    void DoCudaAttentionBatchReshape(Data **qs, Data **vs, Data **outputs, int batch) {
        for (int i = 0; i < batch; i++) {
            outputs[i]->dataType = qs[i]->dataType;
            outputs[i]->Resize({qs[i]->dims[0], qs[i]->dims[1], vs[i]->dims[2]});
        }
    }

    void DoCudaAttentionBatch(Data **qs, Data **ks, Data **vs, Data **masks, Data **outputs, int group, float scale, int batch) {
        long long aveLen = 0;
        for (int i = 0; i < batch; i++) {
            aveLen += ks[i]->dims[1];
        }
        aveLen /= batch;
        if (qs[0]->dataType == DataType::FLOAT32 || 
            true) {
            for (int i = 0; i < batch; i++) {
                outputs[i]->Allocate();
            }
            Q4CudaAttentionBatch(qs, ks, vs, masks, outputs, group, scale, batch);
        } else {
            for (int i = 0; i < batch; i++) {
                outputs[i]->Allocate();
            }
            for (int i = 0; i < batch; i++) {
                if (qs[i]->dataType == DataType::FLOAT16) {
                    if (masks == nullptr || masks[i] == nullptr) {
                        Q4CudaHalfAttention(*qs[i], *ks[i], *vs[i], Data(), *outputs[i], group, scale, 0);
                    } else {
                        Q4CudaHalfAttention(*qs[i], *ks[i], *vs[i], *masks[i], *outputs[i], group, scale, 0);
                    }
                } else {
                    Q4Error("AttentionBatch: datatype should be float32 or float16.");
                }
            }
        }
    }

}