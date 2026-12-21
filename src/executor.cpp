//
// Created by huangyuyang on 6/13/23.
//

#include "core/environment.h"
#include "utils.h"

#include "executor.h"
#include "utils/autotune.h"

#include "devices/cpu/cpudevice.h"
#include "devices/disk/diskdevice.h"


#include "devices/cuda/cudadevice.h"
#include "devices/cuda/cuda_common.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/multicuda/multicudadevice.h"
#include "devices/multicuda/multicuda.cuh"



#include "devices/numas/numasdevice.h"

namespace q4core {
    static bool UsesSharedHostMoe(BaseDevice *device, const DataDict &datas, const IntDict &params) {
        if (device->deviceType == "numa") return true;
        if (device->deviceType == "cpu") return CanRunHostMoe(datas, params);
        return false;
    }

    static bool TensorNeedsDeviceCopy(
            Op opType, const std::string &name,
            BaseDevice *device, const DataDict &datas, bool sharedHostMoe) {
        // All router variants overwrite both outputs. A previous host MoE
        // may have read them on CPU. Uploading those stale values would also
        // invalidate stream capture when the dense segment is recorded.
        if (name == "output" ||
            ((name == "index" || name == "score") &&
             (opType == Op::SelectExpert || opType == Op::FusedSoftmaxSelectExpert ||
              opType == Op::FusedSigmoidSelectExpert))) {
            return false;
        }
        if (opType == Op::MergeMOE &&
            (device->deviceType == "cuda" || sharedHostMoe) &&
            (name == "w1" || name == "w2" || name == "w3")) {
            // CUDA/shared host MoE overwrites these workspaces before reading them (or
            // leaves them unused). Moving between layer devices must allocate
            // on the destination without transferring the previous layer's data.
            // Keep input semantics if a caller also binds this Data as an input.
            const Data *workspace = datas.at(name);
            for (const char *input : {"input", "index", "score"}) {
                auto it = datas.find(input);
                if (it != datas.end() && it->second == workspace) {
                    return true;
                }
            }
            return false;
        }
        return true;
    }

    static bool KeepHostMoeTensorOnSource(
            const std::string &name, const Data *data, bool sharedHostMoe) {
        if (!sharedHostMoe || data == nullptr ||
            data->dataDevice != DataDevice::CUDA ||
            data->cudaData == nullptr || data->multiDeviceData) {
            return false;
        }
        // The shared host/CUDA implementation stages its CPU activation in a
        // reusable pinned buffer and keeps the CUDA mirror for GPU experts.
        // Letting the generic executor move these tensors first creates a
        // pageable D2H allocation and discards/reallocates the reusable CUDA
        // output once per MoE layer.
        return name == "input" || name == "index" || name == "score" ||
               name == "output";
    }

    static bool KeepCudaMoeCacheWeightsOnHost(
            Op opType, const std::string &name,
            BaseDevice *device, const DataDict &datas,
            const IntDict &intParams) {
        if (!Q4CudaMoeCacheRequested() ||
            opType != Op::MergeMOE || name != "weights" ||
            device == nullptr || device->deviceType != "cuda") {
            return false;
        }
        auto weightsBatchIt = intParams.find("weights___batch");
        auto inputIt = datas.find("input");
        auto indexIt = datas.find("index");
        auto scoreIt = datas.find("score");
        auto weightsIt = datas.find("weights");
        if (weightsBatchIt == intParams.end() ||
            inputIt == datas.end() || inputIt->second == nullptr ||
            indexIt == datas.end() || indexIt->second == nullptr ||
            scoreIt == datas.end() || scoreIt->second == nullptr ||
            weightsIt == datas.end() || weightsIt->second == nullptr) {
            return false;
        }
        const auto gateTypeIt = intParams.find("gateType");
        const MoeGateType gateType = gateTypeIt == intParams.end()
            ? MoeGateSwiglu : static_cast<MoeGateType>(gateTypeIt->second);
        return Q4CudaCanRunMoeCacheSmallBatch(
            *inputIt->second, *indexIt->second, *scoreIt->second,
            reinterpret_cast<Data **>(weightsIt->second),
            weightsBatchIt->second, gateType);
    }

    static bool KeepMultiCudaMergeMoeTensorOnSource(Op opType,
                                                     const std::string &name,
                                                     BaseDevice *device,
                                                     const Data *data,
                                                     const IntDict &intParams) {
        auto expertParallelIt = intParams.find("expertParallel");
        bool expertParallel =
            expertParallelIt != intParams.end() && expertParallelIt->second != 0;
        if (opType != Op::MergeMOE || device == nullptr || device->deviceType != "multicuda" ||
            data == nullptr || !expertParallel) {
            return false;
        }

        const bool v41 = intParams.count("deepSeekV4Mode") && intParams.at("deepSeekV4Mode") &&
            intParams.count("activationQuantBlock") && intParams.at("activationQuantBlock") == 32;
        const int maxRows = v41 ? 8 : 1;
        // Small V4.1 batches and batch-1 EP accept any participating CUDA root.
        // Keep the hidden state and GPU route results together on
        // the layer's current device instead of first copying all three tensors
        // to multicuda's deviceIds[0].  That device then packs the single NCCL
        // broadcast packet and receives the final reduce result directly.
        if (data->dataDevice == DataDevice::CUDA && data->cudaData != nullptr &&
            !data->multiDeviceData) {
            if (name == "input") {
                return data->dims.size() > 0 && data->dims[0] >= 1 && data->dims[0] <= maxRows &&
                       (data->dataType == DataType::FLOAT16 ||
                        data->dataType == DataType::BFLOAT16 ||
                        data->dataType == DataType::FLOAT32);
            }
            if (data->dims.size() >= 2 && data->dims[0] >= 1 && data->dims[0] <= maxRows && data->dims[1] <= 16) {
                return (name == "index" && data->dataType == DataType::INT32) ||
                       (name == "score" && data->dataType == DataType::FLOAT32);
            }
        }

        // CPU routing is retained as a fallback.  Letting the generic executor
        // move these tiny tensors to a CUDA root would make MultiCudaMergeMOE
        // copy them straight back before dispatching ranks.
        if (data->dataDevice == DataDevice::CPU && (name == "index" || name == "score")) {
            return true;
        }
        return false;
    }


    static void SelectCudaDeviceForCandidate(BaseDevice *device) {
        if (device == nullptr) {
            return;
        }
        if (device->deviceType == "cuda" && !device->deviceIds.empty()) {
            Q4CudaSetDevice(device->deviceIds[0]);
        } else if (device->deviceType == "multicuda" &&
                   !device->deviceIds.empty()) {
            // Several MultiCuda CanRun implementations use the active rank set
            // to decide whether their true TP path is available.  Publish it
            // before capability probing so the first invocation cannot fall
            // through to a single-GPU CUDA implementation.
            Q4MultiCudaSetDevice(device->deviceIds);
            Q4MultiCudaSetDeviceRatio(device->deviceIdsRatio);
        }
    }

    static void SyncCudaDeviceForProfiler(BaseDevice *device) {
        if (!GetBackendOptions().cudaSync || device == nullptr) {
            return;
        }
        if (device->deviceType == "cuda") {
            ForceDeviceSync();
        } else if (device->deviceType == "multicuda") {
            if (device->deviceIds.empty()) {
                ForceDeviceSync();
                return;
            }
            for (int deviceId : device->deviceIds) {
                if (deviceId >= 0) {
                    Q4CudaSyncDevice(deviceId);
                }
            }
        }
    }

    Executor::Executor() : Executor(Scope::All) {}
    Executor::Executor(bool localOnly) : Executor(localOnly ? Scope::Local : Scope::All) {}

    Executor::Executor(Scope scope) {
        const bool localOnly = scope != Scope::All;
        this->devices.clear();
        if (Q4CudaGetDeviceCount() > 0) {
            this->devices.push_back((BaseDevice*) new CudaDevice());
            if (!localOnly)
                this->devices.push_back((BaseDevice*) new MultiCudaDevice((CudaDevice*)this->devices.back()));
        }
        if (scope == Scope::CudaOnly) return;
        if (!localOnly) this->devices.push_back((BaseDevice*) new NumasDevice());
        this->devices.push_back((BaseDevice*) new DiskDevice());
        this->devices.push_back((BaseDevice*) new CpuDevice());
    }

    Executor::~Executor() {
        for (int i = 0; i < devices.size(); i++) {
            delete devices[i];
        }
    }

    void Executor::ClearDevices() {
        this->devices.clear();
        this->firstDevice.clear();
    }

    void Executor::AddDevice(q4core::BaseDevice *device) {
        this->devices.push_back(device);
        this->firstDevice.clear();
    }

    std::string Executor::GetFirstDeviceType() {
        return this->devices[0]->deviceType;
    }

    void Executor::SetFirstDevice(const std::string &device) {
        if (this->firstDevice == device && !this->devices.empty()) {
            return;
        }
        auto temp = this->devices;
        this->devices.clear();
        for (int i = 0; i < temp.size(); i++) {
            if (StartWith(device, temp[i]->deviceType)) {
                this->devices.push_back(temp[i]);
                this->devices.back()->deviceIds = ParseDeviceIds(device, temp[i]->deviceType, this->devices.back()->deviceIdsRatio);
            }
        }
        for (int i = 0; i < temp.size(); i++) {
            if (!StartWith(device, temp[i]->deviceType)) {
                this->devices.push_back(temp[i]);
            }
        }

        this->firstDevice = device;
    }

    bool Executor::HasDevice(const std::string &deviceType) {
        for (int i = 0; i < devices.size(); i++) {
            if (devices[i]->deviceType == deviceType) {
                return true;
            }
        }
        return false;
    }

    std::vector <int> Executor::GetDeviceIds(const std::string &device) {
        for (int i = 0; i < devices.size(); i++) {
            if (StartWith(devices[i]->deviceType, device)) {
                return devices[i]->deviceIds;
            }
        }
        return {0};
    }

    bool Executor::CanRunOnFirstDevice(Op opType, const q4core::DataDict &datas, const q4core::FloatDict &floatParams,
                       const q4core::IntDict &intParams) {
        SelectCudaDeviceForCandidate(this->devices[0]);
        return this->devices[0]->CanRun(opType, datas, floatParams, intParams);
    }

    static void Execute(BaseDevice *device, Op opType, const DataDict &datas,
                        const FloatDict &floatParams, const IntDict &intParams) {
        const bool sharedHostMoe = opType == Op::MergeMOE && UsesSharedHostMoe(device, datas, intParams);
        const bool hasParams = !intParams.empty();
        for (auto &it: datas) {
            const auto count = hasParams ? intParams.find(it.first + "___batch") : intParams.end();
            if (count != intParams.end()) {
                const int batch = count->second;
                if (KeepCudaMoeCacheWeightsOnHost(
                        opType, it.first, device, datas, intParams)) {
                    continue;
                }
                if ((it.first == "weights" || it.first == "biass") && ((Data**)it.second)[2]) {
                    if ((device->deviceType == "cpu" || device->deviceType == "numa" || device->deviceType == "disk") &&
                        ((Data**)it.second)[2]->dataDevice == DataDevice::CPU) {
                        continue;
                    }
                    if ((device->deviceType == "cuda" || device->deviceType == "multicuda") && ((Data**)it.second)[2]->dataDevice == DataDevice::CUDA) {
                        continue;
                    }
                }
                if ((it.first == "biass") && !((Data**)it.second)[2]) {
                    continue;
                }
                for (int i = 0; i < batch; i++) {
                    if (((Data**)it.second)[i]) {
                        ((Data**)it.second)[i]->ToDevice((void *) device);
                    }
                }
            } else {
                if (it.second) {
                    const bool copyData = TensorNeedsDeviceCopy(opType, it.first, device, datas, sharedHostMoe);
                    if (!KeepHostMoeTensorOnSource(it.first, it.second, sharedHostMoe) &&
                        !KeepMultiCudaMergeMoeTensorOnSource(
                            opType, it.first, device, it.second,
                            intParams)) {
                        it.second->ToDevice((void *) device, copyData);
                    }
                }
            }
        }
        static const bool traceOps = ::q4core::Environment("FASTQ4_TRACE_OPS") != nullptr;
        if (traceOps) {
            auto wIt = datas.find("weight");
            const char *wName = (wIt != datas.end() && wIt->second != nullptr &&
                                 !wIt->second->name.empty()) ? wIt->second->name.c_str() : "";
            fprintf(stderr, "[op] %s on %s %s\n", OpName(opType),
                    device->deviceType.c_str(), wName);
            fflush(stderr);
        }
        device->Reshape(opType, datas, floatParams, intParams);
        AutotuneOpScope tuning(opType, sharedHostMoe ? "numa" : device->deviceType, datas, intParams);
        device->Run(opType, datas, floatParams, intParams);
        SyncCudaDeviceForProfiler(device);
    }

    void Executor::Run(Op opType, const q4core::DataDict &datas, const q4core::FloatDict &floatParams,
                       const q4core::IntDict &intParams) {
        auto st = std::chrono::system_clock::now();
        {
            auto positionIt = datas.find("positionIds");
            if (positionIt != datas.end() && positionIt->second != nullptr &&
                positionIt->second->dataType != DataType::FLOAT32 &&
                intParams.find("positionIds___batch") == intParams.end()) {
                this->Run(Op::ToFloat32, {{"input", positionIt->second}}, {}, {});
            }
        }
        bool lockInCPU = false;
        if (GetKVCacheInCPU() || GetHistoryCacheInCPU()) {
            // 暂时只有kvcache可能lock在CPU上
            for (auto &it: datas) {
                if (intParams.find(it.first + "___batch") != intParams.end()) {
                    int batch = intParams.find(it.first + "___batch")->second;
                    for (int i = 0; i < batch; i++) {
                        lockInCPU |= (((Data**)it.second)[i] && ((Data**)it.second)[i]->lockInCPU);
                    }
                } else {
                    lockInCPU |= (it.second && it.second->lockInCPU);
                }
            }
        }

        bool run = false;
        for (auto device: devices) {
            if (lockInCPU && device->deviceType != "cpu") {
                continue;
            }
            SelectCudaDeviceForCandidate(device);
            if (device->CanRun(opType, datas, floatParams, intParams)) {
                Execute(device, opType, datas, floatParams, intParams);
                run = true;
                break;
            }
        }
        if (!run) {
            Q4Error("Can't run " + std::string(OpName(opType)) + " in any device.");
        }
        float spend = GetSpan(st, std::chrono::system_clock::now());
        profiler[static_cast<size_t>(opType)] += spend;
    }

    void Executor::RunOnDevice(const std::string &deviceType,
                               Op opType,
                               const q4core::DataDict &datas,
                               const q4core::FloatDict &floatParams,
                               const q4core::IntDict &intParams) {
        auto st = std::chrono::system_clock::now();
        bool run = false;
        for (auto device: devices) {
            if (device->deviceType != deviceType) {
                continue;
            }
            SelectCudaDeviceForCandidate(device);
            if (!device->CanRun(opType, datas, floatParams, intParams)) {
                continue;
            }
            Execute(device, opType, datas, floatParams, intParams);
            run = true;
            break;
        }
        if (!run) {
            Q4Error("Can't run " + std::string(OpName(opType)) + " on device " + deviceType + ".");
        }
        float spend = GetSpan(st, std::chrono::system_clock::now());
        profiler[static_cast<size_t>(opType)] += spend;
    }

    void Executor::ClearProfiler() {
        profiler.fill(0);
    }

    void Executor::PrintProfiler() {
        float sum = 0.0f;
        for (size_t i = 0; i < profiler.size(); ++i) {
            if (profiler[i] == 0) continue;
            printf("%s spend %f\n", OpName(static_cast<Op>(i)), profiler[i]);
            sum += profiler[i];
        }
        printf("total spend %f\n", sum);
    }
}
