#pragma once

#include "core/environment.h"
#include "core/pages.h"
#include "contextconfig.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "devices/multicuda/multicuda.cuh"
#include "devices/multicuda/tp2prefill.h"

namespace q4core {


    inline void DraftCudaClearMultiDeviceState(Data &data) {
        for (auto &it : data.multiDeviceDatas) {
            delete it.second;
        }
        data.multiDeviceDatas.clear();
        data.multiDeviceData = false;
        data.ClearTensorParallelLayout();
    }

    inline void DraftCudaPrepareLocalOutput(Data &data, int device) {
        if (data.isFake) {
            data.isFake = false;
            data.cpuData = nullptr;
            data.cudaData = nullptr;
            data.expansionSize = 0;
            data.expansionBytes = 0;
        }

        bool needFree = false;
        if (data.dataDevice != DataDevice::CUDA) {
            needFree = data.cpuData != nullptr || data.cudaData != nullptr ||
                       data.expansionBytes != 0;
        } else if (!data.dataDeviceIds.empty() && data.dataDeviceIds[0] != device) {
            needFree = true;
        } else if (data.cudaData != nullptr) {
            int ptrDevice = GetPointerDeviceId(data.cudaData);
            needFree = ptrDevice >= 0 && ptrDevice != device;
        }
        if (needFree) {
            data.FreeSpace();
        }
        DraftCudaClearMultiDeviceState(data);
        data.dataDevice = DataDevice::CUDA;
        data.dataDeviceIds = {device};
        data.lockInCPU = false;
    }

    class DraftCudaRunner {
    public:
        explicit DraftCudaRunner(int deviceId) : deviceId(deviceId) {
            device.deviceIds = {deviceId};
        }

        void Run(Op opType,
                 const DataDict &datas,
                 const FloatDict &floatParams = FloatDict(),
                 const IntDict &intParams = IntDict(),
                 const std::vector<std::string> &outputs = {}) {
            Q4CudaSetDevice(deviceId);
            for (auto &name : outputs) {
                auto it = datas.find(name);
                if (it != datas.end() && it->second != nullptr) {
                    DraftCudaPrepareLocalOutput(*it->second, deviceId);
                }
            }
            Q4Check(device.CanRun(opType, datas, floatParams, intParams),
                    "Draft CUDA runner cannot run " + std::string(OpName(opType)) + ".\n");
            device.Reshape(opType, datas, floatParams, intParams);
            device.Run(opType, datas, floatParams, intParams);
        }

    private:
        int deviceId;
        CudaDevice device;
    };

    inline void DraftCudaLinear(DraftCudaRunner &runner,
                                Data &input, Data &weight,
                                const Data &bias, Data &output) {
        runner.Run(Op::Linear,
                   DataDict{{"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias}, {"output", &output}},
                   FloatDict(), IntDict(), {"output"});
    }

    inline void DraftCudaTopK(DraftCudaRunner &runner,
                              Data &input, Data &output, int topk) {
        runner.Run(Op::TopK,
                   DataDict{{"input", &input}, {"output", &output}},
                   FloatDict(), IntDict{{"topk", topk}}, {"output"});
    }

    inline void DraftCudaLinearSwiglu(DraftCudaRunner &runner,
                                      Data &input, Data &weight,
                                      const Data &bias, Data &middle, Data &output) {
        runner.Run(Op::LinearSwiglu,
                   DataDict{{"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias},
                            {"middle", &middle}, {"output", &output}},
                   FloatDict(), IntDict(), {"middle", "output"});
    }

    inline void DraftCudaSwiglu(DraftCudaRunner &runner,
                                Data &input, Data &output) {
        runner.Run(Op::Swiglu,
                   DataDict{{"input", &input}, {"output", &output}},
                   FloatDict(), IntDict(), {"output"});
    }

    inline bool DraftCudaEnvDefaultEnabled(const char *name) {
        const char *env = ::q4core::Environment(name);
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0 &&
               std::strcmp(env, "no") != 0 && std::strcmp(env, "NO") != 0;
    }

    inline void DraftCudaSplit(DraftCudaRunner &runner,
                               Data &input, int axis, int start, int end, Data &output) {
        runner.Run(Op::Split,
                   DataDict{{"input", &input}, {"output", &output}},
                   FloatDict(), IntDict{{"axis", axis}, {"start", start}, {"end", end}}, {"output"});
    }

    inline void DraftCudaAddTo(DraftCudaRunner &runner,
                               Data &input0, const Data &input1, float alpha = 1.0f) {
        runner.Run(Op::AddTo,
                   DataDict{{"input0", &input0}, {"input1", (Data*)&input1}},
                   FloatDict{{"alpha", alpha}}, IntDict());
    }

    inline void DraftCudaToDataType(DraftCudaRunner &runner, Data &input, DataType dataType) {
        if (input.dataType == dataType) {
            return;
        }
        if (dataType == DataType::FLOAT32) {
            runner.Run(Op::ToFloat32, DataDict{{"input", &input}});
        } else if (dataType == DataType::FLOAT16) {
            runner.Run(Op::ToFloat16, DataDict{{"input", &input}});
        } else if (dataType == DataType::BFLOAT16) {
            runner.Run(Op::ToBFloat16, DataDict{{"input", &input}});
        } else {
            Q4Error("DraftCudaToDataType: unsupported data type.\n");
        }
    }
} // namespace q4core
