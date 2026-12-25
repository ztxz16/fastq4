#include "utils/hybrid_expert_order.h"
#include "devices/cuda/moe_capture.h"
#include "core/environment.h"
#include "devices/cuda/linear_policy.cuh"
#include "core/generation.h"
#include "core/pages.h"
#include "core/weights.h"
#include "qwen4_ple_history.h"
#include "models/qwen4_prefill_capture.h"
#include "devices/cuda/mapped-experts.h"
#include "../../app/memory.h"
#include "qwen_dflash_runtime.h"
#include <random>
#include <climits>
#include "qwen4_exp.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/cuda-gguf-projections.h"
#include "utils/dflash_sampling.h"
#include "utils/adaptive_draft.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_tp.h"
#include "qwen4_exp_hybrid.h"
#include "utils/hybrid_moe.h"
#include "models/qwen4_paged_cache.h"

#include "devices/cpu/alivethreadpool.h"
#include "devices/disk/diskdevice.h"
#include "executor.h"
#include "gguf.h"
#include "json11.hpp"
#include "utils.h"
#include "moe_cache_config.h"
#include "utils/cuda_cache_budget.h"
#include "utils/recurrent_prefix_cache.h"

#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/moe-exchange.h"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include "devices/cuda/cudaworkspace.h"
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/sampling_api.cuh"
#include "devices/cuda/cuda-graph-workspace.h"
#include "devices/cuda/splitk-workspace.h"
#include "devices/cuda/prefill-workspace.h"
#include "cuda-mtp.cuh"
#include "devices/cuda/cuda-sampling.h"
#include "devices/cuda/cuda-moe-policy.h"
#include "devices/cuda/cuda-moe-activation.h"
#include "devices/cuda/cuda-device-scope.h"
#include "devices/cuda/cuda-moe-prefill.h"
#include "devices/cuda/moe-prefetch.h"
#include "multicuda.cuh"
#include "devices/numas/numasdevice.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "qwen4_exp_helpers.h"
#include "qwen4_exp_staging.h"
#include "qwen4_exp_transfer.h"
#include "qwen4_exp_decode_scope.h"

#include "qwen4_exp_slot.h"

namespace q4core {

    const std::string Qwen4ExpModel::languagePrefix = "model.language_model.";
    const std::string Qwen4ExpModel::visualPrefix = "model.visual.";
    thread_local bool qwen4ThreadTpExecution = false;

    // Attention projections only read these activations. Borrow a dense tensor
    // already in the requested dtype instead of replacing a cast with a copy.
    void Qwen4AttentionInput(const Data &input, Data &output, DataType type) {
        bool dense = input.strides.size() == input.dims.size();
        uint64_t stride = 1;
        for (int i = int(input.dims.size()) - 1; i >= 0 && dense; --i) {
            dense = input.dims[i] > 0 && (input.dims[i] == 1 || input.strides[i] == stride);
            stride *= input.dims[i];
        }
        if (input.dataType == type && dense && !input.kvMemConfig && !input.kvStorageOwner &&
            (input.dataDevice == CPU || input.dataDevice == CUDA)) {
            output.FakeFrom(input, 0); output.Resize(input.dims);
        } else ToDataType(input, output, type);
    }

        struct Qwen4QsaMirrorCompletion {
            int device = Q4CudaGetDevice();
            void *event = Q4CudaEventCreate();
            ~Qwen4QsaMirrorCompletion() {
                const int previous = Q4CudaGetDevice();
                Q4CudaSetDevice(device);
                Q4CudaEventDestroy(event);
                Q4CudaSetDevice(previous);
            }
        };

        Qwen4ExpModel::QsaHostMirrorTransfer::Batch::~Batch() { Flush(); }
        void Qwen4ExpModel::QsaHostMirrorTransfer::Batch::Flush() {
            if (devices.empty()) return;
            const int previous = Q4CudaGetDevice();
            for (auto &item : devices) {
                auto &group = item.second;
                if (group.destinations.empty()) continue;
                Q4CudaSetDevice(item.first);
                Q4Check(Q4CudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    group.destinations.data(), group.sources.data(), group.sizes.data(),
                    (int)group.sizes.size()), "Qwen4 QSA mapped mirror batch failed.");
                Q4CudaEventRecordCurrentThread(group.completion->event);
            }
            devices.clear();
            Q4CudaSetDevice(previous);
        }

        Qwen4ExpModel::QsaHostMirrorTransfer::~QsaHostMirrorTransfer() {
            Release();
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Prepare(const std::vector<float> &rawKeys,
                     const std::vector<float> &positions,
                     int expectedRows, int rowWidth) {
            Q4Check(
                expectedRows >= 0 && rowWidth > 0,
                "Qwen4-Exp QSA host mirror received an invalid history shape.");
            if (committedRows == expectedRows) {
                Q4Check(
                    committedRows == 0 || headDim == rowWidth,
                    "Qwen4-Exp QSA host mirror changed its row width.");
                return;
            }
            Q4Check(
                rawKeys.size() >= (size_t)expectedRows * rowWidth &&
                    positions.size() >= (size_t)expectedRows,
                "Qwen4-Exp QSA host mirror cannot recover its CUDA history.");
            EnsureCapacity(expectedRows, rowWidth);
            Synchronize();
            if (expectedRows > 0) {
                std::memcpy(rawStorage, rawKeys.data(),
                            (size_t)expectedRows * rowWidth * sizeof(float));
                std::memcpy(positionStorage, positions.data(),
                            (size_t)expectedRows * sizeof(float));
            }
            committedRows = expectedRows;
            headDim = rowWidth;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::ReserveForPrefill(
                int promptRows, int outputLimit, int rowWidth) {
            const int decodeRows = outputLimit > 0
                ? std::min(outputLimit - 1, kQwen4DenseCacheMaxGrowth)
                : kQwen4DenseCacheMaxGrowth;
            const int rows = (int)std::min<int64_t>(
                (int64_t)promptRows + decodeRows, std::numeric_limits<int>::max());
            EnsureCapacity(Qwen4RoundUpCacheCapacity(rows, 4096), rowWidth);
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Materialize(std::vector<float> &rawKeys,
                         std::vector<float> &positions, int rows) {
            Synchronize();
            rows = rows < 0 ? committedRows : std::min(rows, committedRows);
            if (rows == 0) {
                rawKeys.clear();
                positions.clear();
                return;
            }
            rawKeys.assign(rawStorage,
                           rawStorage + (size_t)rows * headDim);
            positions.assign(positionStorage,
                             positionStorage + rows);
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::MarkDeviceSynchronized() {
            pending = false;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Rollback(int rows, Batch *batch) {
            Q4Check(
                rows >= 0 && rows <= committedRows,
                "Qwen4-Exp QSA host mirror cannot roll forward.");
            if (batch && pending && completion && !batch->synced.insert(completion.get()).second) {
                pending = false;
            } else {
                Synchronize();
            }
            committedRows = rows;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Queue(const Data &rawKeys,
                   const Data &positions,
                   int previousRows, int rowCount, int rowWidth, Batch *batch) {
            Q4Check(
                committedRows == previousRows && rowCount > 0 &&
                rowWidth > 0 &&
                rawKeys.dataDevice == DataDevice::CUDA &&
                rawKeys.cudaData != nullptr &&
                positions.dataDevice == DataDevice::CUDA &&
                positions.cudaData != nullptr,
                "Qwen4-Exp QSA host mirror received an invalid CUDA append.");
            Q4Check(
                committedRows == 0 || headDim == rowWidth,
                "Qwen4-Exp QSA host mirror changed its row width.");
            const int nextDevice = rawKeys.dataDeviceIds.empty()
                ? Q4CudaGetDevice() : rawKeys.dataDeviceIds[0];
            if (device >= 0 && device != nextDevice) {
                Synchronize();
                Q4CudaSetDevice(device);
                completion.reset();
                Q4CudaSetDevice(nextDevice);
                mappedRaw = static_cast<float *>(Q4CudaHostDevicePointer(rawStorage));
                mappedPositions = static_cast<float *>(Q4CudaHostDevicePointer(positionStorage));
            }
            device = nextDevice;
            Q4CudaSetDevice(device);
            if (batch && rowCapacity < previousRows + rowCount) batch->Flush();
            EnsureCapacity(previousRows + rowCount, rowWidth);
            if (batch && mappedRaw && mappedPositions) {
                auto &group = batch->devices[device];
                if (pending && group.waited.insert(completion.get()).second)
                    Q4CudaCurrentThreadStreamWaitEvent(completion->event);
                if (!group.completion) {
                    group.completion = completion ? completion
                        : std::make_shared<Qwen4QsaMirrorCompletion>();
                }
                // Subsequent appends in this batch are ordered by its single
                // launch; don't wait on an event that it has yet to record.
                group.waited.insert(group.completion.get());
                completion = group.completion;
                group.destinations.push_back(mappedRaw + (size_t)previousRows * rowWidth);
                group.sources.push_back(rawKeys.cudaData);
                group.sizes.push_back((size_t)rowCount * rowWidth * sizeof(float));
                group.destinations.push_back(mappedPositions + previousRows);
                group.sources.push_back(positions.cudaData);
                group.sizes.push_back((size_t)rowCount * sizeof(float));
                committedRows += rowCount;
                headDim = rowWidth;
                pending = true;
                return;
            }
            // The ordinary DMA path supports unmapped hosts and eager sources.
            if (batch) batch->Flush();
            if (!completion) completion = std::make_shared<Qwen4QsaMirrorCompletion>();
            // A request may resume on another scheduler worker. Order writes
            // to the same pinned mirror after its last producer's copies.
            if (pending) Q4CudaCurrentThreadStreamWaitEvent(completion->event);
            const size_t rawBytes =
                (size_t)rowCount * rowWidth * sizeof(float);
            const size_t positionBytes =
                (size_t)rowCount * sizeof(float);
            const bool rawQueued =
                Q4CudaCopyFromDeviceToHostAsyncCurrentThread(
                    rawStorage + (size_t)previousRows * rowWidth,
                    rawKeys.cudaData, rawBytes);
            const bool positionsQueued =
                Q4CudaCopyFromDeviceToHostAsyncCurrentThread(
                    positionStorage + previousRows,
                    positions.cudaData, positionBytes);
            Q4Check(
                rawQueued && positionsQueued,
                "Qwen4-Exp failed to stage its CUDA QSA host mirror.");
            committedRows += rowCount;
            headDim = rowWidth;
            Q4CudaEventRecordCurrentThread(completion->event);
            pending = true;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Synchronize() {
            if (!pending) {
                return;
            }
            Q4CudaSetDevice(device);
            // Wait for the actual producer, including a different host
            // worker's per-thread stream, without draining expert admission.
            Q4CudaEventSynchronize(completion->event);
            pending = false;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::EnsureCapacity(int requiredRows, int rowWidth) {
            if (rowCapacity >= requiredRows) {
                return;
            }
            Synchronize();
            // Preserve geometric growth for dense requests. Doubling a long
            // KVMem mirror can pin another full context on the host.
            int grownRows = std::max(requiredRows, 4096);
            if (rowCapacity > 0) {
                const int growth = tiered ? std::min(rowCapacity, Qwen4KvMem::deviceIndexTokens) : rowCapacity;
                grownRows = (int)std::min<int64_t>(std::numeric_limits<int>::max(),
                    std::max<int64_t>(grownRows, (int64_t)rowCapacity + growth));
            }
            float *newRaw = reinterpret_cast<float *>(
                Q4CudaHostMalloc(
                    (size_t)grownRows * rowWidth * sizeof(float)));
            float *newPositions = reinterpret_cast<float *>(
                Q4CudaHostMalloc(
                    (size_t)grownRows * sizeof(float)));
            if (newRaw == nullptr || newPositions == nullptr) {
                if (newRaw != nullptr) {
                    Q4CudaHostFree(newRaw);
                }
                if (newPositions != nullptr) {
                    Q4CudaHostFree(newPositions);
                }
            }
            Q4Check(
                newRaw != nullptr && newPositions != nullptr,
                "Qwen4-Exp failed to allocate pinned QSA mirror memory.");
            if (committedRows > 0) {
                Q4Check(
                    headDim == rowWidth,
                    "Qwen4-Exp QSA host mirror changed its row width.");
                std::memcpy(newRaw, rawStorage,
                            (size_t)committedRows * rowWidth * sizeof(float));
                std::memcpy(newPositions, positionStorage,
                            (size_t)committedRows * sizeof(float));
            }
            if (rawStorage != nullptr) {
                Q4CudaHostFree(rawStorage);
            }
            if (positionStorage != nullptr) {
                Q4CudaHostFree(positionStorage);
            }
            rawStorage = newRaw;
            positionStorage = newPositions;
            mappedRaw = static_cast<float *>(Q4CudaHostDevicePointer(rawStorage));
            mappedPositions = static_cast<float *>(Q4CudaHostDevicePointer(positionStorage));
            rowCapacity = grownRows;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Release() {
            if (device >= 0) {
                Q4CudaSetDevice(device);
            }
            Synchronize();
            completion.reset();
            mappedRaw = mappedPositions = nullptr;
            if (rawStorage != nullptr) {
                Q4CudaHostFree(rawStorage);
                rawStorage = nullptr;
            }
            if (positionStorage != nullptr) {
                Q4CudaHostFree(positionStorage);
                positionStorage = nullptr;
            }
            rowCapacity = 0;
            committedRows = 0;
            headDim = 0;
        }

    void Qwen4PrefillTemporaries(std::initializer_list<Data *> tensors) {
        BindPrefillTemporaries(tensors);
    }

    bool Qwen4EndsWith(const std::string &value, const std::string &suffix) {
        return value.size() >= suffix.size() &&
               value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    bool Qwen4ParsePackedExpertName(const std::string &name, const std::string &languagePrefix,
                                    int blockCnt, int &layer, bool &isGate) {
        if (name == kMtpPackedGateName) {
            layer = blockCnt;
            isGate = true;
            return true;
        }
        if (name == kMtpPackedDownName) {
            layer = blockCnt;
            isGate = false;
            return true;
        }
        const std::string layersPrefix = languagePrefix + "layers.";
        if (!Qwen4StartsWith(name, layersPrefix)) return false;
        const char *start = name.c_str() + layersPrefix.size();
        char *end = nullptr;
        const long parsed = std::strtol(start, &end, 10);
        if (end == start || parsed < 0 || parsed >= blockCnt) return false;
        if (std::strcmp(end, ".mlp.experts.gate_up_proj") == 0) {
            layer = int(parsed);
            isGate = true;
            return true;
        }
        if (std::strcmp(end, ".mlp.experts.down_proj") == 0) {
            layer = int(parsed);
            isGate = false;
            return true;
        }
        return false;
    }

    bool Qwen4ExpModel::CompactPrefill(int rows) const {
        if (rows < qwen4::HyperPrefillTileRows) return false;
        if (qwen4ThreadTpExecution) return qwen4::PreferCompactTpMemory();
        return chunkedPrefillSize > qwen4::HyperPrefillTileRows && executionMode == ExecutionMode::Gpu &&
               !threadTpState && threadTpRank < 0 && embeddingRegistration;
    }

    bool Qwen4ExpModel::ReusePrefillWorkspace(int sequence, bool hybridMtp) const {
        if (sequence < 32 || Q4CudaGraphIsCapturingFast()) return false;
        if (hybridMtp || CurrentPrefillWorkspace()) return true;
        if (sequence >= 32768 && qwen4ThreadTpExecution) return qwen4::PreferLongPrefillReuse();
        return CompactPrefill(sequence);
    }

    thread_local bool qwen4MtpDecodeEquivalentTarget = false;
    thread_local bool qwen4IndependentDecode = false;
    bool Qwen4PrepareDecodeGraphTensor(Data &destination, const Data &source, int device) {
        if (source.dataDevice != DataDevice::CUDA ||
            source.cudaData == nullptr || source.multiDeviceData) {
            return false;
        }
        Q4CudaSetDevice(device);
        bool reset = destination.isFake ||
                     destination.dataDevice != DataDevice::CUDA ||
                     destination.dataType != source.dataType ||
                     destination.cudaData == nullptr ||
                     (!destination.dataDeviceIds.empty() &&
                      destination.dataDeviceIds[0] != device);
        if (reset) {
            if (destination.isFake) {
                destination.isFake = false;
                destination.cpuData = nullptr;
                destination.cudaData = nullptr;
                destination.expansionSize = 0;
                destination.expansionBytes = 0;
            } else {
                destination.FreeSpace();
            }
            destination.dataType = source.dataType;
            destination.UpdateUnitSize();
            destination.dataDevice = DataDevice::CUDA;
            destination.dataDeviceIds = {device};
            destination.multiDeviceData = false;
        }
        destination.expansionDims.clear();
        destination.Resize(source.dims);
        destination.Allocate(false);
        if (destination.cudaData == source.cudaData) {
            return true;
        }
        return Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
            destination.cudaData, source.cudaData, source.GetBytes());
    }

    bool Qwen4PrepareDecodeGraphWorkspace(Data &workspace, DataType dataType,
                                          const std::vector<int> &dims, int device) {
        Q4CudaSetDevice(device);
        return qwen4::PrepareOutput(
            workspace, dataType, dims, device);
    }

    void Qwen4BorrowCudaStorage(Data &destination, const Data &source) {
        Q4Check(source.dataDevice == DataDevice::CUDA &&
                        source.cudaData != nullptr &&
                        !source.multiDeviceData,
                        "Qwen4 received invalid borrowed CUDA storage.\n");
        Q4Check(destination.cpuData == nullptr &&
                        destination.cudaData == nullptr,
                        "Qwen4 borrowed CUDA destination must be empty.\n");
        destination.isFake = false;
        destination.dataType = source.dataType;
        destination.UpdateUnitSize();
        destination.dataDevice = DataDevice::CUDA;
        destination.dataDeviceIds = source.dataDeviceIds;
        destination.dims = source.dims;
        destination.strides = source.strides;
        destination.expansionDims = source.expansionDims;
        destination.expansionSize = source.expansionSize;
        destination.expansionBytes = source.expansionBytes;
        destination.cudaData = source.cudaData;
        destination.cudaDataBorrowed = true;
        destination.multiDeviceData = false;
    }

    bool Qwen4CudaOnlyDeviceMap(const std::map<std::string, int> &deviceMap) {
        for (const auto &item : deviceMap) {
            const std::string &name = item.first;
            if (item.second > 0 && name != "cuda" &&
                !(name.size() > 5 && name.compare(0, 5, "cuda:") == 0)) {
                return false;
            }
        }
        return true;
    }

    bool Qwen4CudaOrHostOnlyDeviceMap(const std::map<std::string, int> &deviceMap) {
        for (const auto &item : deviceMap) {
            const std::string &name = item.first;
            const bool cuda = name == "cuda" ||
                (name.size() > 5 && name.compare(0, 5, "cuda:") == 0);
            if (item.second > 0 && !cuda && !IsSharedHostMoeDevice(name)) {
                return false;
            }
        }
        return true;
    }

    void Qwen4EnsureAppendCapacity(Data &cache, const Data &append, int axis, int quantum,
                                   int maxGrowth, bool geometricGrowth, int reserveTokens) {
        Q4Check(!append.dims.empty() && axis >= 0 &&
                        axis < (int)append.dims.size() &&
                        append.dims[axis] >= 0 && reserveTokens >= 0,
                        "Qwen4-Exp cache append received an invalid tensor.\n");
        if (!cache.dims.empty()) {
            Q4Check(cache.dims.size() == append.dims.size() &&
                            axis < (int)cache.dims.size(),
                            "Qwen4-Exp cache append rank mismatch.\n");
        }
        if (cache.kvMemConfig) {
            Q4Check(axis == 1 && cache.dims.size() == 3 &&
                cache.dims[1] + append.dims[1] <= cache.expansionDims[1],
                "Qwen4 KVMem logical capacity exceeded.");
            return;
        }
        if (Qwen4IsPagedKV(cache)) {
            Qwen4ReservePagedAppend(cache, cache.dims[1] + append.dims[1]);
            return;
        }
        const int logical = cache.dims.empty() ? 0 : cache.dims[axis];
        const int64_t required64 =
            (int64_t)logical + append.dims[axis] + reserveTokens;
        Q4Check(required64 <= std::numeric_limits<int>::max(),
                        "Qwen4-Exp cache capacity overflow.\n");
        const int required = (int)required64;
        const int currentCapacity = Qwen4AxisCapacity(cache, axis);
        if (currentCapacity >= required) {
            return;
        }
        std::vector<int> expanded = cache.dims.empty()
            ? append.dims : cache.dims;
        if (geometricGrowth) {
            expanded[axis] = Qwen4NextCacheCapacity(
                currentCapacity, required, quantum, maxGrowth);
        } else {
            const int roundedAppend = Qwen4RoundUpCacheCapacity(
                append.dims[axis] + reserveTokens, quantum);
            const int64_t legacyCapacity =
                (int64_t)logical + roundedAppend;
            Q4Check(
                legacyCapacity <= std::numeric_limits<int>::max(),
                "Qwen4-Exp cache capacity overflow.\n");
            expanded[axis] = (int)legacyCapacity;
        }
        cache.Expansion(expanded);
    }

    Data Qwen4BuildCausalMask(int previousLength, int sequence) {
        const int keyLength = previousLength + sequence;
        std::vector<float> values(
            (size_t)sequence * keyLength, 0.0f);
        for (int query = 0; query < sequence; query++) {
            for (int key = previousLength + query + 1;
                 key < keyLength; key++) {
                // fastq4's dense Attention mask uses 1 for masked
                // entries; zero keeps a key visible.
                values[(size_t)query * keyLength + key] = 1.0f;
            }
        }
        return Data(
            DataType::FLOAT32, {1, sequence, keyLength}, values);
    }

    int Qwen4AxisCapacity(const Data &data, int axis) {
        if (data.dims.empty()) {
            return 0;
        }
        Q4Check(axis >= 0 && axis < (int)data.dims.size(),
                        "Qwen4-Exp cache axis is out of range.\n");
        if (data.expansionDims.size() == data.dims.size()) {
            return std::max(data.dims[axis],
                            data.expansionDims[axis]);
        }
        return data.dims[axis];
    }

    int Qwen4RoundUpCacheCapacity(int requiredCapacity, int quantum) {
        Q4Check(requiredCapacity >= 0 && quantum > 0,
                        "Qwen4-Exp cache rounding received invalid limits.\n");
        const int64_t limit = std::numeric_limits<int>::max();
        const int64_t required = requiredCapacity;
        if (required > limit - (quantum - 1)) {
            return requiredCapacity;
        }
        return (int)(((required + quantum - 1) / quantum) * quantum);
    }

    bool Qwen4TpDecodeFitsCapacityClass(const GenerationConfig &config, int indexerBudget) {
        if (indexerBudget <= 0) return false;
        if (config.input_token_length >= indexerBudget) return true;
        // A short request that will outgrow its idle capacity class cannot
        // amortize retained graph variants. Keep its legacy allocation and
        // rank-zero ownership, including unbounded generation.
        return config.input_token_length > 0 && config.output_token_limit > 0 &&
            (int64_t)config.input_token_length + config.output_token_limit - 1 <=
                2LL * Qwen4RoundUpCacheCapacity(config.input_token_length, 128);
    }

    bool Qwen4BorrowCudaTensor(const Data &source, Data &destination, bool linear,
                               bool sharePages) {
        if (sharePages && source.isPagedKVCache) {
            Qwen4SharePagedCache(source, destination);
            return true;
        }
        if (source.dataDevice != DataDevice::CUDA ||
            source.cudaData == nullptr || source.multiDeviceData) {
            return false;
        }
        if (!sharePages && destination.cudaDataBorrowed && !destination.isPagedKVCache &&
            !destination.isFake && destination.cudaData == source.cudaData &&
            destination.dataDevice == DataDevice::CUDA && destination.dataType == source.dataType &&
            destination.isLinearAttention == linear && destination.isKVCache &&
            destination.dims.size() == source.dims.size() &&
            destination.strides.size() == source.strides.size() &&
            destination.dataDeviceIds == source.dataDeviceIds) {
            if (!linear) {
                for (size_t d = 0; d < source.dims.size(); ++d) destination.dims[d] = source.dims[d];
                for (size_t d = 0; d < source.strides.size(); ++d) destination.strides[d] = source.strides[d];
                destination.expansionSize = source.expansionSize;
                destination.expansionBytes = source.expansionBytes;
                if (destination.expansionDims.size() == source.dims.size()) {
                    const auto &srcExp = (source.expansionDims.size() == source.dims.size()) ? source.expansionDims : source.dims;
                    for (size_t d = 0; d < source.dims.size(); ++d) destination.expansionDims[d] = srcExp[d];
                    if (Qwen4IsPagedKV(source) && destination.expansionDims.size() > 1) {
                        destination.expansionDims[1] = (int)source.pageIndex.size() * source.pageLen;
                    }
                } else {
                    destination.expansionDims = (source.expansionDims.size() == source.dims.size()) ? source.expansionDims : source.dims;
                    if (Qwen4IsPagedKV(source) && destination.expansionDims.size() > 1) {
                        destination.expansionDims[1] = (int)source.pageIndex.size() * source.pageLen;
                    }
                }
            }
            destination.kvMemConfig = source.kvMemConfig;
            destination.kvMemCache = source.kvMemCache;
            destination.isLinearAttentionTransposed = source.isLinearAttentionTransposed;
            return true;
        }
        const long long cacheUid = destination.cacheUid;
        Qwen4ReleasePagedReference(destination);
        destination.FreeSpace();
        destination.isFake = false;
        destination.dataType = source.dataType;
        destination.UpdateUnitSize();
        destination.dims = source.dims;
        destination.strides = source.strides;
        destination.expansionSize = source.expansionSize;
        destination.expansionBytes = source.expansionBytes;
        destination.expansionDims = source.expansionDims;
        // Data::CopyFrom intentionally drops expansionDims when capacity
        // exactly equals the logical shape.  The legacy scheduler still
        // uses expansionDims[1] as its cache-capacity marker, so restore
        // the canonical exact-capacity metadata for a borrowed view.
        if (destination.expansionDims.size() !=
            destination.dims.size()) {
            destination.expansionDims = destination.dims;
        }
        if (!sharePages && Qwen4IsPagedKV(source)) {
            // The TP root is a scheduler-only view. Count the rank's used
            // pages without taking references that would force a needless
            // COW on every decode append. Workers own the actual page tables.
            destination.expansionDims[1] = (int)source.pageIndex.size() * source.pageLen;
        }
        destination.dataDevice = DataDevice::CUDA;
        destination.dataDeviceIds = source.dataDeviceIds;
        destination.cudaData = source.cudaData;
        destination.cudaDataBorrowed = true;
        destination.kvMemConfig = source.kvMemConfig;
        destination.kvMemCache = source.kvMemCache;
        destination.cacheUid = cacheUid;
        destination.isKVCache = true;
        destination.isLinearAttention = linear;
        destination.isLinearAttentionTransposed =
            source.isLinearAttentionTransposed;
        destination.isPagedKVCache = false;
        destination.pagedKVCacheData = nullptr;
        destination.pageIndex.clear();
        destination.lastPageLen = 0;
        destination.multiDeviceData = false;
        destination.multiDeviceDatas.clear();
        destination.ClearTensorParallelLayout();
        return true;
    }

    float Qwen4TopProbability(Data &logits, float maxLogit) {
        if (logits.dataDevice == DataDevice::CUDA && logits.dataType == FLOAT32 &&
            logits.cudaData != nullptr && !logits.multiDeviceData &&
            !logits.dims.empty() && logits.dims.back() > 0 &&
            logits.Count(0) == logits.dims.back()) {
            Qwen4CudaDeviceGuard deviceGuard(logits.dataDeviceIds);
            Data probability(FLOAT32, {1});
            probability.ToDevice(DataDevice::CUDA, logits.dataDeviceIds);
            probability.Allocate();
            if (Q4CudaQwen4TopProbability(
                    (const float *)logits.cudaData, (float *)probability.cudaData,
                    logits.dims.back(), maxLogit)) {
                probability.ToDevice(DataDevice::CPU);
                return *(const float *)probability.cpuData;
            }
        }
        Data probabilities, top;
        Softmax(logits, probabilities, -1);
        TopK(probabilities, top, 1);
        top.ToDevice(DataDevice::CPU);
        const float probability = reinterpret_cast<const float *>(top.cpuData)[1];
        return std::isfinite(probability) ? probability : 0;
    }

    bool Qwen4StartsWith(const std::string &value, const std::string &prefix) {
        return value.size() >= prefix.size() &&
               value.compare(0, prefix.size(), prefix) == 0;
    }

    const char *Qwen4TensorDumpDirectory() {
        const char *path = ::q4core::Environment("FASTQ4_QWEN4_DUMP_DIR");
        return path && *path ? path : nullptr;
    }

    bool Qwen4ExpModel::PrefixCacheEnabled() const {
        return attentionDpRank < 0 && !SupportsPrefillBatching() && engineOptions.prefix && !engineOptions.strict;
    }

    bool Qwen4ExpModel::RetainCudaWorkspace() const {
        // Keep the warmed prefill chunk in the bounded eager pool between requests.
        if (threadTpState || threadTpRank >= 0) return true;
        return Qwen4CudaOnlyDeviceMap(deviceMap) &&
            (Qwen4HostOnlyDeviceMap(moeDeviceMap) ||
             (executionMode == ExecutionMode::Gpu && servingCache));
    }

    bool Qwen4ExpModel::RestoreThreadTpPrefixSnapshot(
            ResponseContext *context,
            const std::shared_ptr<PrefixSnapshot> &snapshot) {
        ThreadTpState &tp = *threadTpState;
        std::lock_guard<std::mutex> guard(tp.forwardMutex);
        if (tp.ranks.empty() || snapshot->ranks.size() != tp.ranks.size() ||
            (int)context->pastKeyValues.size() < block_cnt) return false;
        for (const auto &shard : snapshot->ranks) {
            if (!shard || shard->cachedLen != snapshot->cachedLen ||
                shard->tokens != snapshot->tokens) return false;
        }
        const Data *key = &context->pastKeyValues.front().first;
        if (tp.caches.count(key)) return false;
        // A restored request needs its own mutable buffers; an idle graph's
        // captured addresses cannot be transplanted onto a prefix snapshot.
        tp.ReleaseCache(nullptr, tp.idleCache);
        auto entry = std::make_unique<ThreadTpState::RequestCache>();
        entry->ranks.resize(tp.ranks.size());
        for (size_t rank = 1; rank < tp.ranks.size(); ++rank) {
            entry->ranks[rank].resize(block_cnt);
        }
        Qwen4CudaDeviceGuard deviceGuard;
        bool restored = true;
        try {
            for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
                Q4CudaSetDevice(tp.devices[rank]);
                auto &cache = rank == 0 ? context->pastKeyValues : entry->ranks[rank];
                restored = tp.ranks[rank]->RestorePrefixSnapshot(
                    cache, context->generationConfig, snapshot->ranks[rank],
                    kvMemConfig.enabled ? KVReservationTokens(*context, kvMemConfig.maxTokens) : 0, !context->prefixImages.empty());
                // Rank workers run on different per-thread streams.
                Q4CudaSyncCurrentThreadStream();
                if (!restored) break;
            }
        } catch (...) {
            tp.ReleaseCache(key, entry);
            throw;
        }
        if (!restored) {
            tp.ReleaseCache(key, entry);
            // Retire the whole hit, including a target-only snapshot rejected
            // after enabling MTP. Recompute once and record compatible shards.
            for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
                auto &model = *tp.ranks[rank];
                std::lock_guard<std::mutex> lock(model.prefixCacheMutex);
                auto &records = model.prefixSnapshots;
                records.erase(std::remove(records.begin(), records.end(),
                                          snapshot->ranks[rank]), records.end());
            }
            return false;
        }
        tp.caches.emplace(key, std::move(entry));
        return true;
    }

    Qwen4ExpModel::Qwen4ExpModel() : ModelRuntime() {
        this->canDoBatchForward = true;
        // Decode batches share projections and experts while each segment
        // retains its own KV, recurrent state and MTP acceptance history.
        this->canDoConcurrentForward = true;
        this->model_type = "qwen4_exp";
        this->model_struct = "qwen4_exp";
        this->strictThinking = true;
        this->defaultChunkedPrefillSize = 4096;
        this->block_cnt = 48;
        this->rotary_dim = 64;

        this->weight.embeddingNames.clear();
        this->weight.linearNames.clear();
        this->weight.embeddingNames.insert(languagePrefix + "embed_tokens.weight");
        this->weight.linearNames = {
            "lm_head.weight",
            languagePrefix + "hyper_connection_mixer.input_mix_weight_down.weight",
            languagePrefix + "hyper_connection_mixer.input_mix_weight_up.weight",
            languagePrefix + "layers.*.attn_hyper_connection.input_mix_weight_down.weight",
            languagePrefix + "layers.*.attn_hyper_connection.input_mix_weight_up.weight",
            languagePrefix + "layers.*.attn_hyper_connection.block_inject_weight.weight",
            languagePrefix + "layers.*.mlp_hyper_connection.input_mix_weight_down.weight",
            languagePrefix + "layers.*.mlp_hyper_connection.input_mix_weight_up.weight",
            languagePrefix + "layers.*.mlp_hyper_connection.block_inject_weight.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_qkv.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_z.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_b.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_a.weight",
            languagePrefix + "layers.*.linear_attn.out_proj.weight",
            languagePrefix + "layers.*.self_attn.q_proj.weight",
            languagePrefix + "layers.*.self_attn.k_proj.weight",
            languagePrefix + "layers.*.self_attn.v_proj.weight",
            languagePrefix + "layers.*.self_attn.o_proj.weight",
            languagePrefix + "layers.*.self_attn.indexer.index_qk_proj.weight",
            languagePrefix + "layers.*.mlp.gate.weight",
            languagePrefix + "layers.*.mlp.shared_expert_gate.weight",
            languagePrefix + "layers.*.mlp.shared_expert.gate_proj.weight",
            languagePrefix + "layers.*.mlp.shared_expert.up_proj.weight",
            languagePrefix + "layers.*.mlp.shared_expert.down_proj.weight",
            languagePrefix + "layers.*.mlp.shared_expert.gateup_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.gate_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.up_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.down_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.gateup_proj.weight",
            languagePrefix + "layers.*.mlp.experts.gate_up_proj",
            languagePrefix + "layers.*.mlp.experts.down_proj",
            languagePrefix + "layers.*.ple.key_proj.weight",
            languagePrefix + "layers.*.ple.value_proj.weight",
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            "mtp.layers.*.attn_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.*.attn_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.*.attn_hyper_connection.block_inject_weight.weight",
            "mtp.layers.*.mlp_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.*.mlp_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.*.mlp_hyper_connection.block_inject_weight.weight",
            "mtp.layers.*.self_attn.q_proj.weight",
            "mtp.layers.*.self_attn.k_proj.weight",
            "mtp.layers.*.self_attn.v_proj.weight",
            "mtp.layers.*.self_attn.o_proj.weight",
            "mtp.layers.*.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.*.mlp.gate.weight",
            "mtp.layers.*.mlp.shared_expert_gate.weight",
            "mtp.layers.*.mlp.shared_expert.gate_proj.weight",
            "mtp.layers.*.mlp.shared_expert.up_proj.weight",
            "mtp.layers.*.mlp.shared_expert.down_proj.weight",
            "mtp.layers.*.mlp.shared_expert.gateup_proj.weight",
            "mtp.layers.*.mlp.experts.*.gate_proj.weight",
            "mtp.layers.*.mlp.experts.*.up_proj.weight",
            "mtp.layers.*.mlp.experts.*.down_proj.weight",
            "mtp.layers.*.mlp.experts.*.gateup_proj.weight"
        };
    }

    Qwen4ExpModel::~Qwen4ExpModel() {
        ShutdownRuntime();
        threadTpState.reset();
        for (auto &item : decodeServingSlots) ReleaseDecodeServingSlot(item.second);
        decodeServingSlots.clear();
        for (auto &slot : idleDecodeServingSlots) ReleaseDecodeServingSlot(slot);
        idleDecodeServingSlots.clear();
        prefillPipeline.reset();
        hybridPeer.reset();
        if (pinnedPleCtx) {
            Q4CudaQwen4DestroyPinnedPle(pinnedPleCtx);
            pinnedPleCtx = nullptr;
            pinnedPleDevice = -1;
            pinnedPleTried = false;
        }
        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            this->pendingPrefixRestores.clear();
            this->prefixSnapshots.clear();
        }
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            this->decodeCudaGraphStates.clear();
            this->requestStates.clear();
        }
        ClearServingBatchGraphs();
        servingCache.reset();
        auto releaseResidentFp8 = [](std::vector<Data *> &layer) {
            if (layer.size() < 4 || !layer[2] || (layer[2]->dataType != FP8_E4M3 &&
                    layer[2]->dataType != FP8_E4M3_BLOCK_128 && layer[2]->dataType != FP8_E4M3_MARLIN) ||
                layer[2]->dataDevice != CUDA || layer[2]->dataDeviceIds.empty()) return;
            CudaDeviceScope device(layer[2]->dataDeviceIds);
            ReleaseCudaIndexedMoeWeights(layer.data());
        };
        for (auto &layer : weights) releaseResidentFp8(layer);
        releaseResidentFp8(mtpMoeWeights);
        if (threadTpRank < 0 || !threadTpOwner->hybrid.hostMoe || hybridEpWorld > 1) {
            DiscardMoeExchange(weights);
            ReleaseMoeCudaCache(this->weights);
        }
        if (threadTpRank >= 0) {
            Q4CudaSetDevice(threadTpOwner->devices[threadTpRank]);
            for (int i = 0; i < (int)this->weights.size(); ++i) {
                if (threadTpOwner->hybrid.hostMoeLayers[i]) continue;
                auto &layer = this->weights[i];
                if (layer.size() > 2 && layer[2] != nullptr)
                    Q4CudaReleaseMergeMOEVllmMarlinCache(layer[2]);
            }
            if ((!threadTpOwner->hybrid.hostMoeLayers.back() || threadTpOwner->mtpGpuExperts) &&
                mtpMoeWeights.size() > 2 && mtpMoeWeights[2])
                Q4CudaReleaseMergeMOEVllmMarlinCache(mtpMoeWeights[2]);
        }
    }

    bool Qwen4ExpModel::MtpSupportsGenerationConfig(
            const GenerationConfig &generationConfig) const {
        const bool greedy = generationConfig.IsSimpleGreedy();
        const bool samplingSupported =
            generationConfig.top_k > 1 &&
            std::isfinite(generationConfig.temperature) &&
            generationConfig.temperature > 0.0f &&
            std::isfinite(generationConfig.top_p) &&
            generationConfig.top_p > 0.0f &&
            generationConfig.top_p <= 1.0f;
        const auto *tp = threadTpOwner ? threadTpOwner : threadTpState.get();
        const bool hasDFlash = dflash != nullptr || (tp && tp->hasDFlash);
        bool dflashTopologyOk = Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
            (executionMode == ExecutionMode::Gpu || executionMode == ExecutionMode::Hybrid);
        if (hasDFlash && deviceMap.size() > 1) {
            if (tp || !dflash) {
                dflashTopologyOk = false;
            } else {
                const std::string lastDev = SelectDeviceFromMap(this->deviceMap, this->block_cnt, this->block_cnt);
                for (int l = 0; l < this->block_cnt; ++l) {
                    if (dflash->Captures(l) &&
                        SelectDeviceFromMap(this->deviceMap, l + 1, this->block_cnt) != lastDev) {
                        dflashTopologyOk = false;
                        break;
                    }
                }
            }
        }
        const bool draftAvailable = hasDFlash ? dflashTopologyOk : HasMtpWeights();
        if (tp && (Qwen4TensorDumpDirectory() || (!hasDFlash && !greedy && tp->vocabSize <= 0)))
            return false;
        return draftAvailable && (greedy || samplingSupported) &&
            !generationConfig.output_logits && !generationConfig.tool_call_token_mask &&
            generationConfig.tool_call_allowed_token_ids.empty() &&
            std::fabs(generationConfig.repeat_penalty - 1.0f) <= 1.0e-6f &&
            !generationConfig.tool_call_name_constraint_enabled &&
            !generationConfig.tool_call_parameter_name_constraint_enabled &&
            !generationConfig.tool_call_content_sampling_enabled &&
            Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
            // Mixed placement is supported. Each graph entry independently
            // requires CUDA-resident experts or a usable GPU expert cache.
            // ResolveExecutionMode only selects ExecutionMode::Gpu when every
            // layer's main and MoE placement resolves to a GPU device.
            (executionMode == ExecutionMode::Gpu ||
             (Qwen4CudaOrHostOnlyDeviceMap(this->moeDeviceMap) &&
              Qwen4CudaOrHostOnlyDeviceMap(this->layeredMoeDeviceMap)));
    }

    bool Qwen4ExpModel::TryRunThreadTpPrefixCudaGraph(
            Data &hiddenStates,
            std::vector<std::pair<Data, Data>> &pastKeyValues) {
#if !defined(USE_CUDA) || defined(USE_ROCM)
        return false;
#else
        if (threadTpRank < 0 || !GetBackendOptions().cudaGraph ||
            this->pleLayer != 1 || !this->IsLinearAttentionLayer(0) ||
            hiddenStates.dims != std::vector<int>({1, 1, this->hcCount * this->embed_dim}) ||
            GetKVCacheInCPU() ||
            Qwen4TensorDumpDirectory() != nullptr ||
            !Qwen4CudaOnlyDeviceMap(this->deviceMap) ||
            !Qwen4CudaOnlyDeviceMap(this->moeDeviceMap) ||
            !Qwen4CudaOnlyDeviceMap(this->layeredMoeDeviceMap)) {
            return false;
        }
        const int device = threadTpOwner->devices[threadTpRank];
        auto onDevice = [&](const Data &data) {
            return data.dataDevice == DataDevice::CUDA && data.cudaData != nullptr &&
                !data.multiDeviceData &&
                (data.dataDeviceIds.empty() || data.dataDeviceIds[0] == device);
        };
        Data &pastConv = pastKeyValues[0].first;
        Data &pastRecurrent = pastKeyValues[0].second;
        // Prefill initializes both recurrent buffers. Hybrid/cache policy
        // decisions stay outside capture and continue on their existing path.
        const bool ready = onDevice(hiddenStates) && onDevice(pastConv) &&
            onDevice(pastRecurrent) && !pastConv.dims.empty() &&
            !pastRecurrent.dims.empty() && !this->weights.empty() &&
            !this->weights[0].empty() &&
            !Q4CudaUseMoeHybrid(this->weights[0].data(), this->weights[0].size());
        if (!ThreadTpAllTrue(ready)) {
            return false;
        }

        DecodeCudaGraphState *graphState;
        bool captureFrozen = false;
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            const auto request = requestStates.find(&pastKeyValues[0].first);
            captureFrozen = request != requestStates.end() && request->second.decodeGraphsFrozen;
            auto &backbone = this->decodeCudaGraphStates[&pastKeyValues[0].first];
            if (!backbone) backbone.reset(new DecodeCudaGraphState());
            if (!backbone->tpPrefix) backbone->tpPrefix.reset(new DecodeCudaGraphState());
            graphState = backbone->tpPrefix.get();
        }
        std::lock_guard<std::mutex> guard(graphState->mutex);
        const std::vector<void*> cachePointers = {pastConv.cudaData, pastRecurrent.cudaData};
        const bool sameStorage = graphState->device == device &&
            graphState->linearCachePointers == cachePointers &&
            graphState->hiddenStates[0].dims == hiddenStates.dims &&
            graphState->hiddenStates[0].dataType == hiddenStates.dataType;
        if (!ThreadTpAllTrue(sameStorage)) {
            graphState->Reset(device);
        }
        graphState->linearCachePointers = cachePointers;
        const bool prepared = Qwen4PrepareDecodeGraphTensor(
            graphState->hiddenStates[0], hiddenStates, device);
        if (!ThreadTpAllTrue(prepared)) {
            return false;
        }

        auto runBody = [&]() {
            Data &input = graphState->hiddenStates[0];
            const std::string prefix = languagePrefix + "layers.0.";
            const std::string attnPrefix = prefix + "attn_hyper_connection.";
            const std::string mlpPrefix = prefix + "mlp_hyper_connection.";
            Data norm, attnInput, attnInjection, attnOutput;
            GroupedRMSNorm(input, this->weight[attnPrefix + "hc_norm.weight"], norm);
            HyperMixNormalized(norm, attnPrefix, attnInput, &attnInjection);
            norm.FreeSpace();
            RunLinearAttention(0, attnInput, pastConv, pastRecurrent, attnOutput);
            if (Q4CudaGraphIsCapturingFast() && Q4CudaGetThreadError()) return;
            Data residual, mlpNorm, mlpInput, mlpInjection, mlpOutput;
            HyperCombineRMSNorm(input, attnOutput, attnInjection,
                this->weight[mlpPrefix + "hc_norm.weight"], residual, mlpNorm);
            HyperMixNormalized(mlpNorm, mlpPrefix, mlpInput, &mlpInjection);
            mlpNorm.FreeSpace();
            RunMoE(0, mlpInput, mlpOutput);
            if (Q4CudaGraphIsCapturingFast() && Q4CudaGetThreadError()) return;
            HyperCombine(residual, mlpOutput, mlpInjection, graphState->hiddenStates[1]);
        };
        auto &segment = graphState->segments[0];
        if (!segment.captured) {
            Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
            if (!segment.warmed || segment.disabled || captureFrozen) {
                runBody();
                segment.warmed = true;
                segment.disabled = !ThreadTpAllTrue(
                    !segment.disabled && !Q4CudaMergeMOEUsedGraphUnsafeFallback());
            } else {
                void *graph = nullptr, *exec = nullptr;
                bool poolActive = false, captureActive = false;
                bool ok = ThreadTpAllTrue(Q4CudaGraphPrepareCaptureDevice());
                if (ok) {
                    if (threadTpRank == 0) {
                        poolActive = Q4CudaGraphMemoryPoolBegin();
                        ok = poolActive;
                    }
                    ok = ThreadTpAllTrue(ok);
                }
                if (ok) {
                    Q4CudaClearThreadError();
                    Q4CudaClearGraphError();
                    captureActive = Q4CudaGraphBeginCapture();
                    ok = captureActive;
                }
                ok = ThreadTpAllTrue(ok);
                if (ok) {
                    bool threw = false;
                    const bool markers = Q4CudaGraphSetParallelMarkersEnabled(false);
                    try {
                        runBody();
                    } catch (...) {
                        threw = true;
                    }
                    Q4CudaGraphSetParallelMarkersEnabled(markers);
                    const bool unsafe = Q4CudaMergeMOEUsedGraphUnsafeFallback();
                    const bool failed = threw || unsafe || Q4CudaGetThreadError() ||
                        Q4CudaGetGraphError() || Q4CudaGraphCaptureInvalidated();
                    ok = Q4CudaGraphEndCapture(&graph);
                    captureActive = false;
                    ok = ok && !failed && graph != nullptr;
                    segment.disabled = unsafe;
                }
                if (captureActive) {
                    void *discarded = nullptr;
                    Q4CudaGraphEndCapture(&discarded);
                    if (discarded) Q4CudaGraphDestroy(discarded);
                }
                ok = ThreadTpAllTrue(ok);
                if (ok && threadTpRank == 0) {
                    ok = Q4CudaGraphMemoryPoolEnd(segment.reservedPointers);
                    poolActive = false;
                }
                ok = ThreadTpAllTrue(ok);
                if (poolActive) Q4CudaGraphMemoryPoolAbort();
                ThreadTpAllTrue(true);
                if (ok) {
                    ok = Q4CudaGraphInstantiate(graph, &exec) && exec != nullptr;
                }
                ok = ThreadTpAllTrue(ok);
                if (ok) {
                    segment.graph = graph;
                    segment.exec = exec;
                    segment.captured = true;
                } else {
                    if (exec) Q4CudaGraphExecDestroy(exec);
                    if (graph) Q4CudaGraphDestroy(graph);
                    Q4CudaGraphMemoryPoolRelease(segment.reservedPointers);
                    segment.reservedPointers.clear();
                    ++segment.captureFailures;
                    segment.disabled = !ThreadTpAllTrue(
                        !segment.disabled && segment.captureFailures < 3);
                    std::fprintf(stderr,
                        "[fastq4] Qwen4 TP layer-0 graph capture failed on GPU %d "
                        "(attempt %d): %s; using eager fallback.\n",
                        device, segment.captureFailures, Q4CudaGraphLastError());
                    Q4CudaClearThreadError();
                    Q4CudaClearGraphError();
                    Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
                    runBody();
                    segment.disabled = !ThreadTpAllTrue(
                        !segment.disabled && !Q4CudaMergeMOEUsedGraphUnsafeFallback());
                }
            }
        }
        if (segment.captured) {
            // Capturing enqueues no recurrent updates; launch exactly once.
            // A replay error cannot safely rerun a partially submitted layer.
            const bool launched = Q4CudaGraphLaunch(segment.exec);
            Q4Check(ThreadTpAllTrue(launched),
                "Qwen4 TP layer-0 CUDA graph replay failed.");
        }
        hiddenStates.FreeSpace();
        hiddenStates.FakeFrom(graphState->hiddenStates[1], 0);
        hiddenStates.Resize(graphState->hiddenStates[1].dims);
        hiddenStates.dataDeviceIds = {device};
        return true;
#endif
    }

    int Qwen4ExpModel::Forward(
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<float> *retLogits) {
        std::vector<std::vector<float> *> batchLogits = {retLogits};
        return ForwardBatch(1, inputIds, attentionMask, positionIds,
                            pastKeyValues, generationConfig, lastTokens,
                            &batchLogits)[0];
    }

    void Qwen4ExpModel::ResetDecodeServingState(RequestState &state, bool freezeGraphs) {
        Qwen4CudaDeviceGuard deviceGuard;
        RequestState fresh;
        fresh.reusableGraphRequest = true;
        fresh.servingSlot = state.servingSlot;
        fresh.batchState = state.batchState;
        fresh.decodeGraphsFrozen = freezeGraphs;
        fresh.servingCache = state.servingCache;
        fresh.deferredLinearUpdates[0] = std::move(state.deferredLinearUpdates[0]);
        fresh.deferredLinearUpdates[1] = std::move(state.deferredLinearUpdates[1]);
        fresh.deferredLinearSlot = 0;
        fresh.deferredLinearPendingSlot = 0;
        fresh.deferredLinearCommitted = 0;
        fresh.deferredLinearDevice = -1;
        // PLE is part of the captured backbone. Keep its owned history
        // addresses across requests, but erase both buffers before reusing
        // the slot so neither ordinary decode nor MTP sees prior tokens.
        if (UseFullHybridGraph() || state.batchState) {
            std::map<int, std::pair<std::vector<void*>, std::vector<size_t>>> pleZeros;
            for (int index = 0; index < 2; ++index) {
                auto &history = state.pleConvHistoryTensors[index];
                if (history && history->dataDevice == CUDA && history->cudaData &&
                    !history->isFake && !history->cudaDataBorrowed) {
                    const int dev = history->dataDeviceIds.empty() ? -1 : history->dataDeviceIds.front();
                    pleZeros[dev].first.push_back(history->cudaData);
                    pleZeros[dev].second.push_back(history->GetBytes());
                    fresh.pleConvHistoryTensors[index] = std::move(history);
                }
            }
            for (auto &kv : pleZeros) {
                if (kv.first >= 0) Q4CudaSetDevice(kv.first);
                qwen4::Memset0BatchAsync(kv.second.first.data(), kv.second.second.data(),
                                         (int)kv.second.first.size());
            }
        }
        fresh.indexerTailKeyTensors.swap(state.indexerTailKeyTensors);
        fresh.indexerTailPositionTensors.swap(state.indexerTailPositionTensors);
        fresh.indexerBlockKeyTensors.swap(state.indexerBlockKeyTensors);
        fresh.indexerHostMirrorTransfers.swap(state.indexerHostMirrorTransfers);
        for (auto *tensors : {&fresh.indexerTailKeyTensors,
                              &fresh.indexerTailPositionTensors,
                              &fresh.indexerBlockKeyTensors}) {
            for (auto &item : *tensors) {
                if (item.second && !item.second->dims.empty()) {
                    auto dims = item.second->dims;
                    dims[0] = 0;
                    item.second->Resize(dims);
                }
            }
        }
        for (auto &item : fresh.indexerHostMirrorTransfers) {
            if (item.second) {
                item.second->MarkDeviceSynchronized();
                item.second->Rollback(0);
            }
        }
        fresh.mtpState = std::move(state.mtpState);
        if (fresh.mtpState) {
            auto &mtp = *fresh.mtpState;
            ResetDecodeServingState(mtp.attentionState, freezeGraphs);
            for (Data *tensor : {&mtp.key, &mtp.value}) {
                if (!tensor->dataDeviceIds.empty()) Q4CudaSetDevice(tensor->dataDeviceIds.front());
                if (!tensor->dims.empty()) Qwen4ResizeKVCache(*tensor, 0);
            }
            mtp.dflashSession.reset();
            mtp.proposals.clear();
            mtp.pendingOutputTokens.clear();
            mtp.proposalCount = 0;
            mtp.sampleProposal = false;
            mtp.proposalTemperature = 1.0f;
            mtp.deferredPosition.clear();
            mtp.hasDeferredTargetHidden = false;
            mtp.targetCheckpointPrepared = false;
            // Keep checkpoint allocations and graph inputs at their captured
            // addresses. The first new checkpoint overwrites their contents.
        }
        state = std::move(fresh);
    }

    void Qwen4ExpModel::ReleaseDecodeServingSlot(
            std::unique_ptr<DecodeServingSlot> &slot) {
        if (!slot) return;
        Qwen4CudaDeviceGuard deviceGuard;
        for (int device : slot->devices) {
            Q4CudaSetDevice(device);
            ForceDeviceSync();
        }
        if (!slot->cache.empty()) {
            InvalidateServingBatchGraphs(&slot->cache.front().first);
            std::lock_guard<std::mutex> guard(stateMutex);
            const Data *key = &slot->cache.front().first;
            decodeCudaGraphStates.erase(key);
            requestStates.erase(key);
            if (requestStates.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
        }
        slot.reset();
    }

    void Qwen4ExpModel::RemoveDecodeServingRequest(const Data *key, bool reusable) {
        std::lock_guard<std::mutex> guard(decodeServingMutex);
        auto found = decodeServingSlots.find(key);
        if (found == decodeServingSlots.end()) {
            // TP retires rank-local owners in ReleaseCache. Multi-slot KVMem
            // on one device binds graphs directly to the scheduler request.
            if (kvMemConfig.enabled && maxBatch > 1 && !threadTpState)
                InvalidateServingBatchGraphs(key);
            return;
        }
        auto &slot = found->second;
        if (!slot) {
            decodeServingSlots.erase(found);
            return;
        }
        if (reusable && !slot->failed && idleDecodeServingSlots.size() < size_t(std::max(1, maxBatch))) {
            Qwen4CudaDeviceGuard deviceGuard;
            for (int device : slot->devices) {
                Q4CudaSetDevice(device);
                ForceDeviceSync();
            }
            // The scheduler checks free pages before calling ForwardBatch.
            // Release logical KV occupancy now, while keeping page tables and
            // graph-owned storage alive; an idle long request must not block
            // admission of the next request into this same bounded pool.
            {
                std::lock_guard<std::mutex> stateGuard(stateMutex);
                // Hybrid segments may be only partly captured
                // when a short generation ends. Preserve their storage and
                // let later requests finish capture instead of freezing that
                // partial topology forever. Other serving strategies retain
                // their existing first-request capture policy.
                const bool freezeGraphs = slot->devices.size() != 1 && !UseFullHybridGraph();
                ResetDecodeServingState(requestStates[&slot->cache.front().first], freezeGraphs);
            }
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (IsLinearAttentionLayer(layer)) continue;
                for (Data *tensor : {&slot->cache[layer].first, &slot->cache[layer].second}) {
                    if (!tensor->dataDeviceIds.empty()) Q4CudaSetDevice(tensor->dataDeviceIds.front());
                    if (!tensor->dims.empty()) Qwen4ResizeKVCache(*tensor, 0);
                }
            }
            idleDecodeServingSlots.push_back(std::move(slot));
        } else ReleaseDecodeServingSlot(slot);
        decodeServingSlots.erase(found);
        if (decodeServingSlots.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
    }

    std::vector<int> Qwen4ExpModel::ForwardBatch(
            int batch, const Data &inputIds, const Data &attentionMask,
            const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits) {
        return ForwardPrepared(batch, inputIds, attentionMask, positionIds, pastKeyValues,
            generationConfig, lastTokens, retLogits, nullptr);
    }

    std::vector<int> Qwen4ExpModel::ForwardPrepared(
            int batch, const Data &inputIds, const Data &attentionMask,
            const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits, const Data *embedding) {
        CudaPrefillReservationScope reservation(&prefillReservation);
        Q4Check(batch == 1 && inputIds.dims.size() == 2 &&
                        inputIds.dims[0] == 1,
                        "Qwen4-Exp currently runs one request per Forward call.");
        Q4Check((int)pastKeyValues.size() >= this->block_cnt,
                        "Qwen4-Exp received too few cache slots.");
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            requestStates[&pastKeyValues.front().first].cacheOwner = &pastKeyValues;
        }
        std::vector<int> result;
        WithDecodeServingCache(pastKeyValues, [&](auto &cache) {
            result = ForwardBatchInternal(batch, inputIds, attentionMask, positionIds,
                cache, generationConfig, lastTokens, retLogits, nullptr, embedding);
            return true;
        });
        return result;
    }

    // A bounded request that cannot evict a page can use the ordinary
    // device-only KV layout for its entire lifetime. The slot owns the page
    // tables and index. Only the payload aliases the retained hot allocation.
    static bool Qwen4BindResidentPlane(Data &tensor, const std::shared_ptr<Qwen4KvMem> &storage,
                                       bool value, int pages, int page, int ratio, int indexDim, DataType type) {
        auto pool = std::make_shared<Qwen4PagePool>();
        pool->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
        pool->pageLen = page;
        pool->dataType = type;
        pool->UpdateUnitSize();
        pool->dataDevice = CUDA;
        pool->dataDeviceIds = {Q4CudaGetDevice()};
        pool->Resize({pages, page, storage->heads, storage->dim});
        pool->cudaData = value ? storage->deviceValue : storage->deviceKey;
        pool->cudaDataBorrowed = true;
        pool->kvStorageOwner = storage;
        pool->SetMaxPages(pages);
        if (!value) {
            auto &aux = pool->auxiliaryPages;
            aux = std::make_unique<Data>(FLOAT32);
            aux->dataDevice = CUDA;
            aux->dataDeviceIds = pool->dataDeviceIds;
            aux->Resize({pages, page / ratio, indexDim});
            const auto result = Q4CudaTryMalloc(&aux->cudaData, aux->GetBytes());
            if (result == FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE) return false;
            Q4Check(result == FASTQ4_CUDA_TRY_MALLOC_SUCCESS, "Qwen4 resident index allocation failed.");
        }
        Qwen4AttachPagedCache(*pool, tensor);
        tensor.kvStorageOwner = pool;
        return true;
    }

    int Qwen4ExpModel::ResidentKvTokens(int requestTokens) const {
        if (!kvMemConfig.enabled || requestTokens <= 0 || maxBatch != 1 || PrefixCacheEnabled()) return 0;
        const int page = std::max(1, GetPageLen());
        const int resident = std::min(kvMemConfig.residentTokens, kvMemConfig.maxTokens) / page * page;
        if (!SupportsPagedQsaIndex(page) || resident < indexerBudget ||
            int64_t(requestTokens) + KvMemLookahead() > resident) return 0;

        // The reservation and draft lookahead are shared. Each rank owns its KV payload.
        auto ready = [](const Qwen4ExpModel &model) {
            return model.executionMode == ExecutionMode::Gpu && model.deviceMap.size() == 1 &&
                   model.servingCache && !model.servingCache->kvMemStorage.empty();
        };
        if (!threadTpState) return ready(*this) ? resident : 0;
        const auto &ranks = threadTpState->ranks;
        for (const auto &rank : ranks)
            if (!ready(*rank)) return 0;
        return ranks.empty() ? 0 : resident;
    }

    bool Qwen4ExpModel::BindResidentPages(std::vector<std::pair<Data, Data>> &cache,
                                          int device, int resident) const {
        Qwen4CudaDeviceGuard guard({device});
        const auto &stores = servingCache->kvMemStorage;
        const int page = std::max(1, GetPageLen());
        const int pages = resident / page;
        const int ratio = indexerCompressRatio, dim = indexerHeadDim;
        const int64_t bytes = stores.size() * (size_t(resident / ratio) * dim * sizeof(float) +
                                                2 * size_t(pages) * sizeof(int));
        if (bytes > Qwen4KvAvailableBytes(device)) return false;
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (IsLinearAttentionLayer(layer)) continue;
            auto it = stores.find(layer);
            auto storage = it == stores.end() ? nullptr : it->second;
            auto &kv = cache[layer];
            if (storage && storage->resident >= resident &&
                Qwen4BindResidentPlane(kv.first, storage, false, pages, page, ratio, dim, kvCacheDataType) &&
                Qwen4BindResidentPlane(kv.second, storage, true, pages, page, ratio, dim, kvCacheDataType)) continue;
            // The graph must see just one layout, even if allocation failed halfway through.
            for (auto &pair : cache) {
                if (Qwen4IsPagedKV(pair.first)) Qwen4ResetCacheTensor(pair.first, false);
                if (Qwen4IsPagedKV(pair.second)) Qwen4ResetCacheTensor(pair.second, false);
            }
            return false;
        }
        return true;
    }

    // Caller holds decodeServingMutex. The scheduler owns logical request
    // metadata; persistent slots own the addresses captured by CUDA graphs.
    std::vector<std::pair<Data, Data>> &Qwen4ExpModel::BindDecodeServingCache(
            std::vector<std::pair<Data, Data>> &cache) {
        bool reusable = false;
        int kvMemTokens = 0;
        if (!cache.empty() && threadTpRank < 0 && !threadTpState) {
            std::lock_guard<std::mutex> guard(stateMutex);
            auto state = requestStates.find(&cache.front().first);
            if (state != requestStates.end()) {
                if (state->second.servingSlot) return cache;
                reusable = state->second.reusableGraphRequest;
                kvMemTokens = state->second.kvMemTokens;
            }
        }
        if (reusable) {
            auto &slot = decodeServingSlots[&cache.front().first];
            if (!slot) {
                const int resident = ResidentKvTokens(kvMemTokens);
                // Direct graphs capture refill tables, paged graphs capture a
                // different layout. Retire the old slot before changing modes.
                if (kvMemConfig.enabled && maxBatch == 1 && !idleDecodeServingSlots.empty() &&
                    Qwen4IsPagedKV(idleDecodeServingSlots.front()->cache[kvCacheId].first) != (resident > 0)) {
                    if (resident) {
                        std::lock_guard<std::mutex> guard(stateMutex);
                        RecycleQsaHostMirrors(&idleDecodeServingSlots.front()->cache.front().first);
                    }
                    ReleaseDecodeServingSlot(idleDecodeServingSlots.front());
                    idleDecodeServingSlots.clear();
                }
                auto idle = std::min_element(idleDecodeServingSlots.begin(), idleDecodeServingSlots.end(),
                    [](const auto &a, const auto &b) { return a->id < b->id; });
                const bool reused = idle != idleDecodeServingSlots.end();
                if (reused) { slot = std::move(*idle); idleDecodeServingSlots.erase(idle); }
                else {
                    slot = std::make_unique<DecodeServingSlot>();
                    slot->id = nextDecodeServingSlot++;
                    slot->cache.reserve(block_cnt);
                    for (int layer = 0; layer < block_cnt; ++layer)
                        slot->cache.emplace_back(Data(cache[layer].first.dataType), Data(cache[layer].second.dataType));
                    std::set<int> devices;
                    for (const auto &layer : servingCache->layers)
                        for (const auto &pool : {layer.first, layer.second})
                            if (pool) devices.insert(pool->dataDeviceIds.front());
                    if (servingCache->mtp.first) devices.insert(servingCache->mtp.first->dataDeviceIds.front());
                    slot->devices.assign(devices.begin(), devices.end());
                    if (resident && slot->devices.size() == 1)
                        BindResidentPages(slot->cache, slot->devices.front(), resident);
                }
                Qwen4CudaDeviceGuard deviceGuard;
                for (int device : slot->devices) { Q4CudaSetDevice(device); if (reused) ForceDeviceSync(); }
                {
                    std::lock_guard<std::mutex> guard(stateMutex);
                    auto &state = requestStates[&slot->cache.front().first];
                    ResetDecodeServingState(state, reused && slot->devices.size() != 1 && !UseFullHybridGraph());
                    state.kvMemTokens = kvMemTokens;
                    state.servingSlot = slot.get();
                }
                std::map<int, std::pair<std::vector<void*>, std::vector<size_t>>> linearZeros;
                for (int layer = 0; reused && layer < block_cnt; ++layer)
                    for (Data *tensor : {&slot->cache[layer].first, &slot->cache[layer].second}) {
                        if (IsLinearAttentionLayer(layer)) {
                            if (tensor->dataDevice == DataDevice::CUDA && tensor->cudaData && tensor->expansionBytes > 0) {
                                const uint64_t bytes = tensor->expansionDims.empty() &&
                                    !tensor->isModelWeight && !tensor->isKVCache
                                    ? std::min(tensor->GetBytes(), tensor->expansionBytes)
                                    : tensor->expansionBytes;
                                const int dev = tensor->dataDeviceIds.empty() ? -1 : tensor->dataDeviceIds.front();
                                linearZeros[dev].first.push_back(tensor->cudaData);
                                linearZeros[dev].second.push_back((size_t)bytes);
                            } else {
                                if (!tensor->dataDeviceIds.empty()) Q4CudaSetDevice(tensor->dataDeviceIds.front());
                                tensor->Allocate(0.0f);
                            }
                        } else if (!tensor->dims.empty()) {
                            if (!tensor->dataDeviceIds.empty()) Q4CudaSetDevice(tensor->dataDeviceIds.front());
                            Qwen4ResizeKVCache(*tensor, 0);
                        }
                    }
                for (auto &kv : linearZeros) {
                    if (kv.first >= 0) Q4CudaSetDevice(kv.first);
                    qwen4::Memset0BatchAsync(kv.second.first.data(), kv.second.second.data(),
                                             (int)kv.second.first.size());
                }
            }
            if (slot->asyncReadyPending && slot->asyncReadyEvent) {
                Qwen4CudaDeviceGuard deviceGuard;
                if (slot->asyncReadyDevice >= 0) Q4CudaSetDevice(slot->asyncReadyDevice);
                Q4CudaCurrentThreadStreamWaitEvent(slot->asyncReadyEvent);
                if (slot->asyncTransfer) {
                    slot->asyncTransfer->WaitOnCurrentStream();
                    slot->asyncTransfer.reset();
                }
                slot->asyncReadyPending = false;
            }
            return slot->cache;
        }
        // Incompatible requests must still be able to allocate the bounded
        // page pool. Retire graph references before releasing idle storage.
        if (!threadTpState && threadTpRank < 0) {
            for (auto &slot : idleDecodeServingSlots) ReleaseDecodeServingSlot(slot);
            idleDecodeServingSlots.clear();
        }
        return cache;
    }

    void Qwen4ExpModel::PublishDecodeServingCache(std::vector<std::pair<Data, Data>> &cache,
                                                 std::vector<std::pair<Data, Data>> &source) {
        if (&cache == &source) return;
        auto &slot = *decodeServingSlots.at(&cache.front().first);
        std::shared_ptr<Qwen4RuntimeTensorTransfer> transfer;
        bool asyncDFlashInFlight = false;
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            auto request = requestStates.find(&source.front().first);
            if (request != requestStates.end() && request->second.mtpState) {
                transfer = request->second.mtpState->targetCheckpoint.transfer;
                if (dflash && request->second.mtpState->dflashSession && slot.devices.size() == 1) {
                    asyncDFlashInFlight = dflash->PendingProposal(*request->second.mtpState->dflashSession).pending;
                }
            }
        }
        if (asyncDFlashInFlight) {
            const int dev = slot.devices.front();
            Qwen4CudaDeviceGuard deviceGuard({dev});
            if (!slot.asyncReadyEvent) {
                slot.asyncReadyEvent = Q4CudaEventCreate();
                slot.asyncReadyDevice = dev;
            }
            Q4CudaEventRecordCurrentThread(slot.asyncReadyEvent);
            slot.asyncTransfer = transfer;
            slot.asyncReadyPending = true;
        } else {
            // Publish to the next scheduler worker only after the independent
            // target-state transfer and this worker's draft stream complete.
            if (transfer) transfer->Synchronize();
            for (int device : slot.devices) {
                Q4CudaSetDevice(device);
                Q4CudaSyncCurrentThreadStream();
            }
            slot.asyncTransfer.reset();
            slot.asyncReadyPending = false;
        }
        for (int layer = 0; layer < block_cnt; ++layer) {
            const bool linear = IsLinearAttentionLayer(layer);
            Q4Check(Qwen4BorrowCudaTensor(source[layer].first, cache[layer].first, linear, false) &&
                Qwen4BorrowCudaTensor(source[layer].second, cache[layer].second, linear, false),
                "Qwen4 reusable graph slot cannot publish cache metadata.");
        }
    }

    bool Qwen4ExpModel::WithDecodeServingCache(std::vector<std::pair<Data, Data>> &cache,
            const std::function<bool(std::vector<std::pair<Data, Data>> &)> &forward) {
        std::lock_guard<std::mutex> guard(decodeServingMutex);
        try {
            auto &bound = BindDecodeServingCache(cache);
            if (!forward(bound)) return false;
            PublishDecodeServingCache(cache, bound);
            return true;
        } catch (...) {
            if (!cache.empty()) {
                auto slot = decodeServingSlots.find(&cache.front().first);
                if (slot != decodeServingSlots.end() && slot->second) slot->second->failed = true;
            }
            throw;
        }
    }

    // A one-row prompt remainder is still prefill. The regular sampled
    // decode graph can use unordered reductions, even on a cold request.
    bool Qwen4ExpModel::IsSinglePrefillTail(const RequestState &state, const GenerationConfig &config) {
        const int prompt = config.input_token_length;
        if (prompt <= 1 || int(state.processedTokens.size()) != prompt - 1 ||
            !config.causalServingCache || state.hasMultimodalInput || threadTpRank >= 0 ||
            threadTpState || kvMemConfig.enabled || deviceMap.size() != 1) return false;
        const int chunk = GetChunkedPrefillSize();
        return chunk > 1 && (prefillTurnToken >= 0 || (prompt - 1) % chunk == 0) &&
            (alignedPrefix || !PrefixCacheEnabled());
    }

    // MTP pairs hidden[i] with token[i+1]. Consume only the known pairs,
    // then checkpoint the last hidden row before the next proposal advances
    // draft QSA. Prefill and committed decode use the same restore format.
    void Qwen4ExpModel::RecordMtpBoundary(std::vector<std::pair<Data, Data>> &cache,
            RequestState &state, const GenerationConfig &config, Data &hidden,
            std::vector<int> &tokens, std::vector<int> &positions, bool outputEnd) {
        auto &mtp = *state.mtpState;
        const int rows = int(tokens.size());
        Q4Check(rows > 0 && hidden.dims.size() == 3 && hidden.dims[1] == rows &&
            (positions.size() == tokens.size() || positions.size() == 3 * tokens.size()),
            "Qwen4-Exp MTP prefix snapshot boundary is misaligned.");
        const size_t axes = positions.size() / rows;
        mtp.proposals.clear();
        if (rows > 1) {
            Data prefix;
            Split(hidden, 1, 0, rows - 1, prefix);
            RunMtpDraft(mtp, prefix, std::vector<int>(tokens.begin(), tokens.end() - 1),
                        std::vector<int>(positions.begin(), positions.end() - axes), nullptr, false);
            Split(hidden, 1, rows - 1, rows, mtp.deferredTargetHidden);
            if (!outputEnd) hidden.CopyFrom(mtp.deferredTargetHidden);
            tokens.erase(tokens.begin(), tokens.end() - 1);
            positions.erase(positions.begin(), positions.end() - axes);
        } else {
            mtp.deferredTargetHidden.CopyFrom(hidden);
        }
        // Generated text has identical coordinates on all three media axes.
        mtp.deferredPosition = positions;
        if (state.UsesMediaPositions() && axes == 1)
            mtp.deferredPosition.assign(3, positions.back());
        mtp.hasDeferredTargetHidden = true;
        MaybeRecordPrefixSnapshot(cache, state, config.input_token_length, outputEnd);
        mtp.hasDeferredTargetHidden = false;
        mtp.deferredPosition.clear();
        mtp.deferredTargetHidden.FreeSpace();
        mtp.deferredTargetHidden = Data();
        // The snapshot can now share the partially filled draft page.
        if (servingCache && servingCache->mtp.first && !outputEnd) {
            Qwen4PagedAppendBatch pages;
            pages.Add(mtp.key, engineOptions.mtp);
            pages.Add(mtp.value, engineOptions.mtp);
            CommitServingPages(pages);
        }
    }

    void Qwen4ExpModel::PublishDSpineState(RequestState &state,
                                             std::vector<std::pair<Data, Data>> &pastKeyValues) {
        // Read the accepted prefix only. A deferred verifier may still own
        // the recurrent update on either rank, including on full acceptance.
        if (state.deferredLinearCommitted > 0)
            FlushDeferredLinearCommit(state, pastKeyValues);
        if (threadTpOwner) {
            if (threadTpRank == 1) threadTpOwner->spinePeerCache = &pastKeyValues;
            Q4CudaSyncCurrentThreadStream();
            threadTpOwner->Barrier();
        }
        if (dflash) {
            auto &s = *state.mtpState->dflashSession->spine;
            s.cache[0] = &pastKeyValues;
            s.cache[1] = threadTpOwner ? threadTpOwner->spinePeerCache : nullptr;
        }
    }

    std::vector<int> Qwen4ExpModel::ForwardBatchInternal(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            PrefillStageContext *prefill, const Data *precomputedEmbedding) {
        HybridExpertOrder expertOrder(Qwen4NeedsOrderedDecode(generationConfig));
        Q4Check(batch == 1 && inputIds.dims.size() == 2 &&
                        inputIds.dims[0] == 1,
                        "Qwen4-Exp currently runs one request per Forward call.");
        Q4Check((int)pastKeyValues.size() >= this->block_cnt,
                        "Qwen4-Exp received too few cache slots.");
        // Run all splits through the normal intermediate path so GDN, QSA,
        // PLE and the shifted draft state refer to the same token.
        const int rows = inputIds.dims[1];
        const int prompt = generationConfig.input_token_length;
        int boundary = rows > 1 && !prefill && !precomputedEmbedding &&
            generationConfig.causalServingCache ? StableTextPrefix(generationConfig) : 0;
#ifdef USE_CUDA
        MoeExchangeTailScope tail;
        // Keep the last token on its ordinary one-row forward. Only merge
        // the preceding page into the bulk when we have no reusable checkpoint.
        if (boundary && (rows == prompt || rows == prompt - 1) &&
            prompt <= 4096 && prompt - boundary == GetPageLen() &&
            executionMode == ExecutionMode::Hybrid && !PrefixCacheEnabled() && !engineOptions.mtp && !dflash &&
            nvfp4Prefill == Nvfp4PrefillMode::Fast && !weights.empty() &&
            tail.Enable(weights[0].data(), int(weights[0].size()), prompt - boundary - 1))
            boundary = prompt - 1;
#endif
        if (rows > 1 && prompt >= rows && threadTpRank < 0 && !prefill && !precomputedEmbedding &&
            generationConfig.causalServingCache && (boundary || (!alignedPrefix && CanRecordPrefixSnapshot())) &&
            inputIds.dataDevice == CPU && inputIds.cpuData && positionIds.dataDevice == CPU &&
            positionIds.dataType == FLOAT32 && positionIds.cpuData && positionIds.Count(0) == rows &&
            positionIds.dims.size() == 2 && positionIds.dims[1] == rows &&
            (boundary || ((const float *)positionIds.cpuData)[rows - 1] == prompt - 1) &&
            (attentionMask.dims.empty() || (attentionMask.dataDevice == CPU && attentionMask.cpuData &&
             attentionMask.dims.size() >= 2 && attentionMask.dims[attentionMask.dims.size() - 2] == rows &&
             attentionMask.dims.back() == prompt))) {
            const int stop = int(reinterpret_cast<const float *>(positionIds.cpuData)[rows - 1]) + 1;
            const int offset = stop - rows;
            auto run = [&](int start, int end, bool last) {
                Data ids, pos, mask;
                Qwen4SplitCpu(inputIds, 1, start, end, ids);
                Qwen4SplitCpu(positionIds, 1, start, end, pos);
                if (!attentionMask.dims.empty()) {
                    Data part;
                    Qwen4SplitCpu(attentionMask, -2, start, end, part);
                    const int keys = offset + end;
                    // A single visible query needs no explicit mask. Keep the same
                    // paged attention path as a chunk ending in a single token.
                    const bool unmasked = end == start + 1 && part.dims.size() == 2 &&
                        part.cpuData && (part.dataType == FLOAT16 || part.dataType == BFLOAT16 ||
                                         part.dataType == FLOAT32) &&
                        std::all_of(part.cpuData, part.cpuData + size_t(keys) * part.unitSize,
                                    [](uint8_t byte) { return byte == 0; });
                    if (!unmasked) Qwen4SplitCpu(part, -1, 0, keys, mask);
                }
                GenerationConfig step = generationConfig;
                if (!last) step.output_logits = false;
                return ForwardBatchInternal(1, ids, mask, pos, pastKeyValues, step, lastTokens,
                                            last ? retLogits : nullptr, nullptr, nullptr);
            };
            // A restored suffix can straddle the original chunk boundary.
            // Recreate that cut as well as the page cut in the cold pass.
            if (boundary && offset >= 0 && stop <= prompt) {
                if (offset < boundary && boundary < stop) {
                    run(0, boundary - offset, false);
                    return run(boundary - offset, rows, true);
                }
                const int chunk = GetChunkedPrefillSize();
                if (offset == boundary && chunk > 0 && chunk - offset % chunk < rows) {
                    const int cut = chunk - offset % chunk;
                    run(0, cut, false);
                    return run(cut, rows, true);
                }
            }
            if (stop == prompt) {
                // A recurrent state cannot be truncated at a divergence. If two
                // prompts share most of their first chunk, materialize one extra
                // checkpoint at a complete page, using the normal prefill path.
                // Never approximate a hit. Restore still compares every token.
                int split = 0;
                if (!boundary && !threadTpState && !kvMemConfig.enabled && prompt == rows && rows >= 512 &&
                    inputIds.dataType == FLOAT32 && deviceMap.size() == 1) {
                    const auto *ids = reinterpret_cast<const float *>(inputIds.cpuData);
                    const int page = std::max(1, GetPageLen());
                    std::lock_guard<std::mutex> guard(prefixCacheMutex);
                    int common = 0;
                    for (const auto &saved : prefixSnapshots) {
                        if (!saved || !saved->state.prefixImages.empty() || saved->cachedLen <= common) continue;
                        int limit = std::min(rows - 1, saved->cachedLen), i = 0;
                        while (i < limit && ids[i] == saved->tokens[i]) ++i;
                        if (i == rows - 1) { common = 0; break; }
                        common = std::max(common, i);
                    }
                    if (common >= std::max(512, rows / 2))
                        split = std::min(common, rows - 2) / page * page;
                }
                if (split) {
                    {
                        std::lock_guard<std::mutex> guard(stateMutex);
                        requestStates[&pastKeyValues.front().first].sharedPromptBoundary = split;
                    }
                    run(0, split, false);
                }
                run(split, rows - 1, false);
                return run(rows - 1, rows, true);
            }
        }
        qwen4::PrefillL2Scope prefillL2;
        if (inputIds.dims[1] > 1 && !prefill && threadTpRank < 0) {
            const auto &reserved = threadTpState && !threadTpState->ranks.empty()
                ? threadTpState->ranks.front()->servingCache : servingCache;
            if (reserved && reserved->prefillL2 && reserved->prefillL2->rows == inputIds.dims[1])
                prefillL2.Enter(*reserved->prefillL2);
        }
        if (threadTpState) {
            return ForwardThreadTp(batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits, precomputedEmbedding);
        }
        PrepareWeights();

        RequestState *requestState = prefill ? prefill->state : nullptr;
        if (!requestState) {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            requestState = &this->requestStates[&pastKeyValues[0].first];
        }
#if defined(USE_CUDA) && !defined(USE_ROCM) && defined(__linux__)
        // Start from the same expert placement on a fresh greedy prompt.
        // Restored prefixes and subsequent chunks retain their working set.
        if (executionMode == ExecutionMode::Hybrid && maxBatch == 1 && !prefill && rows > 0 &&
            HybridExpertOrder::Ordered() && !autoWarmupRunning.load() &&
            requestState->processedTokens.empty() && positionIds.dataDevice == CPU && positionIds.cpuData &&
            positionIds.dataType == FLOAT32 && positionIds.Count(0) == rows &&
            *reinterpret_cast<const float *>(positionIds.cpuData) == 0.f) {
            StartOrderedExperts(weights);
        }
#endif
        // Target verification may have advanced several accepted inputs at
        // once. The ordinary scheduler still consumes one output per call;
        // drain those already-verified outputs without touching model state.
        if (requestState->mtpState != nullptr &&
            !requestState->mtpState->pendingOutputTokens.empty()) {
            const int token =
                requestState->mtpState->pendingOutputTokens.front();
            requestState->mtpState->pendingOutputTokens.pop_front();
            return {token};
        }

#if defined(USE_CUDA) && !defined(USE_ROCM) && defined(__linux__)
        // Keep the whole MTP iteration on the same spare cores as ordinary
        // PP decode, including draft generation and recurrent-state replay.
        std::optional<HybridExecutionScope> hybridScope;
        if (executionMode == ExecutionMode::Hybrid && !prefill) hybridScope.emplace(*this, inputIds, false, true);
#endif

        // Resident decode shares the same graph, checkpoint and sampling
        // implementation as a scheduler batch. Unsupported contexts retain the
        // established scalar path, including prefill and tensor parallelism.
        int batchedToken;
        const bool singleTail = rows == 1 && !prefill && !precomputedEmbedding &&
            IsSinglePrefillTail(*requestState, generationConfig);
        if (!singleTail && !prefill && !precomputedEmbedding && TryForwardDecodeBatch(inputIds, attentionMask, positionIds,
                pastKeyValues, *requestState, generationConfig, lastTokens, retLogits, batchedToken))
            return {batchedToken};
        // With graph replay disabled, one-token decode bypasses ForwardMtpBatch.
        std::optional<qwen4::Sm75ReductionScope> reductions;
        if (!GetBackendOptions().cudaGraph && !prefill && !precomputedEmbedding && rows == 1 &&
            !pastKeyValues.front().first.dims.empty()) {
            reductions.emplace(Qwen4NeedsOrderedDecode(generationConfig));
        }
        if (requestState->deferredLinearCommitted > 0) {
            FlushDeferredLinearCommit(*requestState, pastKeyValues);
        }

        if (requestState->mtpDisabled ||
            !MtpSupportsGenerationConfig(generationConfig)) {
            if (requestState->mtpState != nullptr) {
                requestState->mtpState->proposals.clear();
                requestState->mtpState->targetCheckpointPrepared = false;
            }
            auto result = ForwardTarget(
                batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits,
                nullptr, nullptr, nullptr, nullptr,
                true, !singleTail && !requestState->UsesMediaPositions(), false, nullptr, false, precomputedEmbedding);
            return result;
        }

        if (requestState->mtpState == nullptr) {
            requestState->mtpState = std::make_shared<MtpRuntimeState>(engineOptions.mtp);
            requestState->mtpState->attentionState.kvMemTokens = requestState->kvMemTokens;
        }
        MtpRuntimeState &mtp = *requestState->mtpState;
        mtp.attentionState.hasMultimodalInput = requestState->hasMultimodalInput;
        mtp.attentionState.scalarMediaDecode = requestState->scalarMediaDecode;
        if (dflash && !mtp.dflashSession) {
            mtp.dflashSession = std::make_shared<QwenDFlashSession>(dflash->IsDSpine2());
        }
        auto dataToInts = [](const Data &source) {
            Data cpu;
            ToDataType(source, cpu, DataType::FLOAT32);
            cpu.ToDevice(DataDevice::CPU);
            const float *values =
                reinterpret_cast<const float *>(cpu.cpuData);
            std::vector<int> result(cpu.Count(0));
            for (size_t i = 0; i < result.size(); i++) {
                result[i] = (int)(values[i] + 0.01f);
            }
            return result;
        };

        auto prefixSnapshotDue = [&](bool outputEnd) {
            int cachedLen = 0;
            bool due = ShouldRecordPrefixSnapshot(
                pastKeyValues, *requestState, cachedLen, generationConfig.input_token_length, outputEnd);
            if (due && !outputEnd && cachedLen != generationConfig.input_token_length) {
                std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
                due = FindPrefixSnapshotLocked(
                    requestState->processedTokens, cachedLen, cachedLen, requestState->prefixImages) == nullptr;
            }
            // Splitting the MTP sequence at a snapshot boundary changes its
            // collective sequence. Independent rank eviction must never let
            // only some ranks enter this branch.
            return ThreadTpAllTrue(due);
        };

        if (threadTpRank >= 0 && !requestState->UsesMediaPositions() && GetBackendOptions().cudaGraph &&
            !mtp.proposals.empty() && inputIds.dims[1] == 1) {
            const int previous = pastKeyValues[this->kvCacheId].first.dims[1];
            const int remaining = std::min(requestState->denseGraphWidth,
                this->indexerBudget) - previous;
            // A dense verifier must not move earlier rows to the next padded
            // attention reduction width. Commit up to the same boundary as
            // single-token decode, then generate a fresh proposal chain.
            if (previous < this->indexerBudget && remaining > 0 &&
                remaining <= (int)mtp.proposals.size()) {
                mtp.proposals.resize(remaining - 1);
                if (mtp.proposals.empty()) mtp.targetCheckpointPrepared = false;
            }
        }
        if (mtp.proposals.empty()) {
            if (HasDFlashDraft()) {
                auto result = ForwardTarget(batch, inputIds, attentionMask, positionIds, pastKeyValues,
                    generationConfig, lastTokens, retLogits, nullptr, nullptr, nullptr, nullptr,
                    false, false, false, nullptr, false, precomputedEmbedding, prefill);
                if (engineOptions.dspine2) PublishDSpineState(*requestState, pastKeyValues);
                if (threadTpOwner && threadTpOwner->hasDFlash) {
                    if (threadTpRank == 0 && dflash) {
                        Qwen4DraftCaptureScope allowDraft;
                        const bool ready = prefill ? prefill->sampleOutput : generationConfig.input_token_length <= 0 ||
                            int(requestState->processedTokens.size()) >= generationConfig.input_token_length;
                        mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, inputIds.dims[1],
                            ready ? result.back() : -1, generationConfig);
                        threadTpOwner->sharedProposals = mtp.proposals;
                    }
                    threadTpOwner->Barrier();
                    if (threadTpRank > 0) {
                        mtp.proposals = threadTpOwner->sharedProposals;
                    }
                    threadTpOwner->Barrier();
                } else
                if (dflash) {
                    std::optional<Qwen4DraftCaptureScope> dpDraftCapture;
                    if (attentionDpRank >= 0) dpDraftCapture.emplace();
                    const bool ready = prefill ? prefill->sampleOutput : (!this->isIntermediateChunkedPrefill &&
                        (generationConfig.input_token_length <= 0 ||
                         int(requestState->processedTokens.size()) >= generationConfig.input_token_length));
                    mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, inputIds.dims[1],
                        ready ? result.back() : -1, generationConfig);
                }
                if (!prefill) MaybeRecordPrefixSnapshot(pastKeyValues, *requestState, generationConfig.input_token_length);
                return result;
            }
            Data targetHidden;
            std::vector<int> result = ForwardTarget(
                batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits,
                &targetHidden, nullptr, nullptr, nullptr,
                false, !singleTail && prefill == nullptr && !requestState->UsesMediaPositions(), false, nullptr, false, precomputedEmbedding, prefill);

            const std::vector<int> ids = dataToInts(inputIds);
            const std::vector<int> currentPositions =
                dataToInts(positionIds);
            const int sequence = inputIds.dims[1];
            const int axes = requestState->UsesMediaPositions() ? 3 : 1;
            Q4Check(currentPositions.size() == size_t(sequence) ||
                currentPositions.size() == size_t(sequence * axes), "Invalid MTP prompt positions.");
            auto appendPosition = [&](std::vector<int> &dst, int row) {
                for (int axis = 0; axis < axes; ++axis)
                    dst.push_back(currentPositions[(currentPositions.size() == size_t(sequence) ? 0 : axis * sequence) + row]);
            };
            // PLE history belongs to rank 0; use the replicated cache length
            // so every TP rank takes the same prompt/draft branch.
            const int processedLength = threadTpRank >= 0
                ? pastKeyValues[this->kvCacheId].first.dims[1]
                : (int)requestState->processedTokens.size();
            const bool finalPromptChunk =
                prefill ? prefill->sampleOutput :
                (generationConfig.input_token_length <= 0 ||
                 processedLength >= generationConfig.input_token_length);
            if (finalPromptChunk && threadTpOwner && !generationConfig.IsSimpleGreedy())
                result.back() = threadTpOwner->BroadcastToken(threadTpRank, result.back());
            std::vector<int> mtpTokens;
            std::vector<int> mtpPositions;
            const int pairedCurrentRows = sequence - (finalPromptChunk ? 0 : 1);
            Data pairedHidden;
            if (mtp.hasDeferredTargetHidden) {
                if (pairedCurrentRows > 0) {
                    // Pair the previous tail directly with the current rows. A
                    // contiguous single prompt needs no chunk-sized Split copy.
                    Data current;
                    if (Qwen4PackedPromptRows(targetHidden) && targetHidden.dims[1] == sequence) {
                        Qwen4BatchView(current, targetHidden, 0, pairedCurrentRows);
                    } else {
                        Split(targetHidden, 1, 0, pairedCurrentRows, current);
                    }
                    Cat(mtp.deferredTargetHidden, current, 1, pairedHidden);
                } else {
                    pairedHidden.CopyFrom(mtp.deferredTargetHidden);
                }
                mtpTokens.push_back(ids.front());
                mtpPositions.insert(mtpPositions.end(), mtp.deferredPosition.begin(), mtp.deferredPosition.end());
                mtp.hasDeferredTargetHidden = false;
                // Data assignment does not release the owned chunk-tail buffer.
                // Retire it after pairing, before resetting the metadata.
                mtp.deferredTargetHidden.FreeSpace();
                mtp.deferredTargetHidden = Data();
            } else if (pairedCurrentRows > 0) {
                if (Qwen4PackedPromptRows(targetHidden) && targetHidden.dims[1] == sequence)
                    Qwen4BatchView(pairedHidden, targetHidden, 0, pairedCurrentRows);
                else Split(targetHidden, 1, 0, pairedCurrentRows, pairedHidden);
            }

            for (int row = 0; row < pairedCurrentRows; row++) {
                mtpTokens.push_back(row + 1 < sequence ? ids[row + 1] : result.back());
                appendPosition(mtpPositions, row);
            }

            if (!finalPromptChunk) {
                Split(targetHidden, 1, sequence - 1, sequence,
                      mtp.deferredTargetHidden);
                mtp.deferredPosition.clear();
                appendPosition(mtp.deferredPosition, sequence - 1);
                mtp.hasDeferredTargetHidden = true;
            }
            // The row view borrows targetHidden through the draft forward.
            if (!pairedHidden.isFake) targetHidden.FreeSpace();
            if (!finalPromptChunk) {
                if (!mtpTokens.empty()) {
                    RunMtpDraft(
                        mtp, pairedHidden, mtpTokens, mtpPositions,
                        nullptr, false, nullptr, nullptr, nullptr, 0, nullptr,
                        prefill ? prefill->hostExpertMutex : nullptr);
                }
                // Prefix snapshot materialization can synchronize and
                // rematerialize target recurrent state.  Keep it after the
                // independent draft state has consumed this prompt chunk so
                // snapshot bookkeeping cannot perturb prompt alignment.
                if (!prefill) MaybeRecordPrefixSnapshot(pastKeyValues, *requestState, generationConfig.input_token_length);
                return result;
            }

            Q4Check(
                !pairedHidden.dims.empty() && !mtpTokens.empty(),
                "Qwen4-Exp MTP failed to align its prompt states.");
            const bool save = prefixSnapshotDue(false);
            if (save) {
                RecordMtpBoundary(pastKeyValues, *requestState, generationConfig,
                                  pairedHidden, mtpTokens, mtpPositions, false);
            }
            GenerateMtpProposals(mtp, generationConfig, pairedHidden, mtpTokens, mtpPositions);
            if (!save) {
                MaybeRecordPrefixSnapshot(
                    pastKeyValues, *requestState, generationConfig.input_token_length);
            }
            // Proposal state can be produced by executor workers with
            // different per-thread streams. Publish it before the scheduler
            // starts verification on a later host worker.
            ForceDeviceSync();
            return result;
        }

        // A proposal is created only after the final prompt token, so target
        // verification always starts from one scheduler-provided anchor.
        if (inputIds.dims[1] != 1) {
            if (dflash && mtp.dflashSession) dflash->ClearPendingProposal(*mtp.dflashSession);
            if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->Synchronize();
            mtp.proposals.clear();
            mtp.targetCheckpointPrepared = false;
            return ForwardTarget(
                batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits,
                nullptr, nullptr, nullptr, nullptr,
                true, !requestState->UsesMediaPositions(), false, nullptr, false, precomputedEmbedding);
        }

        const int anchor = dataToInts(inputIds).front();
        const int firstPosition = dataToInts(positionIds).front();
        bool adaptive;
        const float minP = DraftMinProbability(&adaptive);
        auto *window = adaptive && !generationConfig.IsSimpleGreedy() ? DraftWindow(1) : nullptr;
        const double verifyStart = window && threadTpRank <= 0 ? Qwen4DraftClock() : 0;
        const bool blockDraft = HasDFlashDraft();
        if (minP > 0.f || (window && blockDraft)) {
            int width = ConfidentDrafts(mtp, int(mtp.proposals.size()), minP, window ? &mtp.draftPeaks : nullptr);
            if (window && int(mtp.draftPeaks.size()) == width)
                width = window->BlockWidth(1, width, [&](int, int pos) { return mtp.draftPeaks[pos]; });
            if (threadTpOwner && threadTpOwner->hasDFlash && attentionDpRank < 0)
                width = threadTpOwner->BroadcastToken(threadTpRank, width);
            mtp.proposals.resize(width);
        }
        bool useAsyncDeviceProposal = false;
        DFlashDeviceProposalView asyncProposalView{};
        if (dflash && mtp.dflashSession) {
            asyncProposalView = dflash->PendingProposal(*mtp.dflashSession);
            if (asyncProposalView.pending) {
                const bool okAsync = HasDeviceEmbedding() && !generationConfig.IsSimpleGreedy() &&
                    pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) &&
                    asyncProposalView.tokensCuda != nullptr && asyncProposalView.hostTokens != nullptr &&
                    asyncProposalView.hostIds != nullptr && asyncProposalView.hostProbs != nullptr &&
                    asyncProposalView.slots >= int(mtp.proposals.size());
                if (okAsync) {
                    asyncProposalView.slots = int(mtp.proposals.size());
                    useAsyncDeviceProposal = true;
                    if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                } else {
                    if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->Synchronize();
                    dflash->MaterializePendingPrefix(*mtp.dflashSession, mtp.proposals);
                }
            }
        }
        std::vector<int> candidateTokens;
        candidateTokens.reserve(1 + mtp.proposals.size());
        candidateTokens.push_back(anchor);
        candidateTokens.insert(candidateTokens.end(),
                               mtp.proposals.begin(),
                               mtp.proposals.end());
        std::vector<int> candidatePositions(candidateTokens.size());
        for (int i = 0; i < (int)candidatePositions.size(); i++) {
            candidatePositions[i] = firstPosition + i;
        }
        std::vector<float> candidateTokenValues(candidateTokens.begin(),
                                                candidateTokens.end());
        const int positionAxes = requestState->UsesMediaPositions() ? 3 : 1;
        std::vector<float> candidatePositionValues;
        candidatePositionValues.reserve(positionAxes * candidatePositions.size());
        for (int axis = 0; axis < positionAxes; ++axis)
            candidatePositionValues.insert(candidatePositionValues.end(), candidatePositions.begin(), candidatePositions.end());
        Data candidateIds(DataType::FLOAT32,
                          {1, (int)candidateTokens.size()},
                          candidateTokenValues);
        Data candidatePositionIds(
            DataType::FLOAT32,
            {positionAxes, (int)candidatePositions.size()},
            candidatePositionValues);

        if (mtp.targetCheckpointPrepared) {
            // The preceding verifier captured this exact committed target
            // state before it started the independent MTP draft chain.
            mtp.targetCheckpointPrepared = false;
        } else {
            CaptureTargetRuntimeCheckpoint(
                pastKeyValues, *requestState, mtp.targetCheckpoint);
        }
        if (mtp.targetCheckpoint.deferredRecurrentStorage) {
            FlushDeferredLinearCommit(*requestState, pastKeyValues);
            EnsureTargetRecurrentStorage(pastKeyValues, mtp.targetCheckpoint);
        }
        Data candidateMask;
        Data targetHidden;
        std::vector<int> targetTokens;
        std::vector<unsigned char> verificationAccepted;
        mtp.targetCapture.runtimeCheckpoint = &mtp.targetCheckpoint;
        requestState->activeDeviceProposalTokens = useAsyncDeviceProposal ? asyncProposalView.tokensCuda : nullptr;
        requestState->activeDeviceProposalAnchor = anchor;
        requestState->deferredPinnedPleAdvance = false;
        ForwardTarget(
            1, candidateIds, candidateMask, candidatePositionIds,
            pastKeyValues, generationConfig, lastTokens, nullptr,
            blockDraft ? nullptr : &targetHidden, &targetTokens, &verificationAccepted,
            &mtp.targetCapture,
            false, !blockDraft && !requestState->UsesMediaPositions(), true, &candidateTokens, true);
        requestState->activeDeviceProposalTokens = nullptr;
        if (threadTpOwner && (threadTpOwner->hasDFlash || !generationConfig.IsSimpleGreedy()))
            threadTpOwner->ShareVerification(threadTpRank, targetTokens, verificationAccepted);
        if (useAsyncDeviceProposal) {
            mtp.proposals.assign(asyncProposalView.hostTokens,
                                 asyncProposalView.hostTokens + asyncProposalView.slots);
            auto *idFloats = reinterpret_cast<float *>(candidateIds.cpuData);
            for (int i = 0; i < asyncProposalView.slots; ++i) {
                candidateTokens[i + 1] = mtp.proposals[i];
                if (idFloats) idFloats[i + 1] = float(mtp.proposals[i]);
            }
            if (requestState->deferredPinnedPleAdvance) {
                int p1 = requestState->previousToken1 < 0 ? eosToken : requestState->previousToken1;
                int p2 = requestState->previousToken2 < 0 ? eosToken : requestState->previousToken2;
                for (int tok : candidateTokens) AdvancePLEHistory(tok, eosToken, p1, p2);
                requestState->previousToken1 = p1;
                requestState->previousToken2 = p2;
                requestState->processedTokens.insert(requestState->processedTokens.end(),
                    candidateTokens.begin(), candidateTokens.end());
                requestState->deferredPinnedPleAdvance = false;
            }
            dflash->ClearPendingProposal(*mtp.dflashSession);
        }

        const int verifiedWidth = int(mtp.proposals.size());
        if (window && threadTpRank <= 0 && !blockDraft)
            window->ObserveTime(verifiedWidth, Qwen4DraftClock() - verifyStart);
        std::vector<int> verifiedOutputs;
        const bool outputEnd = FinishVerifiedOutput(generationConfig, mtp, targetTokens,
            verificationAccepted, verifiedOutputs, threadTpRank <= 0 ? window : nullptr);
        const int committedInputs = int(verifiedOutputs.size());
        auto finishDFlash = [&] {
            MaybeRecordPrefixSnapshot(pastKeyValues, *requestState, generationConfig.input_token_length, outputEnd);
            mtp.pendingOutputTokens.assign(verifiedOutputs.begin() + 1, verifiedOutputs.end());
        };

        if (threadTpOwner && threadTpOwner->hasDFlash) {
            FinishTargetVerification(candidateIds, candidatePositionIds, candidateTokens, committedInputs,
                pastKeyValues, *requestState, engineOptions.dspine2 || (requestState->servingSlot == nullptr && !dflash));
            if (engineOptions.dspine2) PublishDSpineState(*requestState, pastKeyValues);
            if (threadTpRank == 0 && dflash) {
                Qwen4DraftCaptureScope allowDraft;
                mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committedInputs,
                    verifiedOutputs.back(), generationConfig, false);
                threadTpOwner->sharedProposals = mtp.proposals;
            }
            finishDFlash();
            threadTpOwner->Barrier();
            if (threadTpRank > 0) {
                mtp.proposals = threadTpOwner->sharedProposals;
            }
            if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
            threadTpOwner->Barrier();
            if (window && threadTpRank <= 0)
                window->ObserveTime(verifiedWidth, Qwen4DraftClock() - verifyStart);
            return {verifiedOutputs.front()};
        }
        if (engineOptions.dspine2) {
            FinishTargetVerification(candidateIds, candidatePositionIds, candidateTokens, committedInputs,
                pastKeyValues, *requestState, true);
            PublishDSpineState(*requestState, pastKeyValues);
            mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committedInputs,
                verifiedOutputs.back(), generationConfig, false);
            finishDFlash();
            return {verifiedOutputs.front()};
        }
        if (dflash) {
            bool allowAsyncDraft = false;
            allowAsyncDraft = pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && !generationConfig.IsSimpleGreedy() &&
                threadTpRank < 0 && !threadTpState && executionMode == ExecutionMode::Gpu &&
                !kvMemConfig.enabled && !GetKVCacheInCPU() && GetBackendOptions().cudaGraph &&
                HasDeviceEmbedding();
            if (!mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
            mtp.targetCheckpoint.transfer->MarkVerifyReady(Q4CudaGetDevice());
            mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committedInputs,
                verifiedOutputs.back(), generationConfig, allowAsyncDraft);
            FinishTargetVerification(candidateIds, candidatePositionIds, candidateTokens, committedInputs,
                pastKeyValues, *requestState, false);
            bool outgoingAsync = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const auto pv = dflash->PendingProposal(*mtp.dflashSession);
            if (pv.pending && pv.slots > 0) {
                mtp.proposals.assign(pv.slots, -1);
                outgoingAsync = true;
            } else if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
#elif defined(USE_CUDA)
            if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
#endif
            if (window && threadTpRank <= 0 && !(outgoingAsync && !useAsyncDeviceProposal))
                window->ObserveTime(verifiedWidth, Qwen4DraftClock() - verifyStart);
            finishDFlash();
            return {verifiedOutputs.front()};
        }
        FinishTargetVerification(candidateIds, candidatePositionIds, candidateTokens, committedInputs,
            pastKeyValues, *requestState, requestState->servingSlot == nullptr);
        Data committedTargetHidden;
        if (threadTpRank < 0 && targetHidden.dataDevice == DataDevice::CUDA &&
            targetHidden.cudaData != nullptr && !targetHidden.multiDeviceData) {
            // The committed prefix is contiguous and draft generation only
            // reads it. Keep it on the target's final device until the draft
            // completes, even if checkpoint restore selected an earlier GPU.
            Qwen4BorrowCudaStorage(committedTargetHidden, targetHidden);
            committedTargetHidden.Resize(
                {1, committedInputs, targetHidden.dims.back()});
        } else
        if (committedInputs == (int)candidateTokens.size()) {
            committedTargetHidden.CopyFrom(targetHidden);
        } else {
            Split(targetHidden, 1, 0, committedInputs,
                  committedTargetHidden);
        }
        candidatePositions.resize(committedInputs);
        std::vector<int> pairedTokens;
        const bool save = prefixSnapshotDue(outputEnd);
        if (save) {
            pairedTokens = verifiedOutputs;
            RecordMtpBoundary(pastKeyValues, *requestState, generationConfig, committedTargetHidden,
                              pairedTokens, candidatePositions, outputEnd);
        }
        if (!outputEnd) {
            GenerateMtpProposals(mtp, generationConfig, committedTargetHidden,
                                 save ? pairedTokens : verifiedOutputs, candidatePositions, window);
        }
        // Persistent serving slots publish target and draft state on every
        // participating device in PublishDecodeServingCache. It waits for the
        // checkpoint transfer event as well as the draft's per-thread streams.
        // A device-wide barrier here would additionally drain independent
        // expert-cache admission, preventing overlap with the next verifier.
        // Direct/non-serving callers retain their existing publication fence.
        if (requestState->servingSlot == nullptr) ForceDeviceSync();
        mtp.pendingOutputTokens.assign(verifiedOutputs.begin() + 1, verifiedOutputs.end());
        return {verifiedOutputs.front()};
    }

    bool Qwen4ExpModel::MtpRuntimeState::MatchesSampledPrefix(
            const std::vector<int> &inputTokens, int drafts, int vocab) const {
        // The dense-attention boundary can shorten the active chain after sampling.
        // Row i of each saved buffer still belongs to proposal i in the prefix.
        return sampleProposal && drafts > 0 && proposalCount >= drafts &&
            proposalLogits.dims.size() == 2 && proposalLogits.dims[0] >= proposalCount &&
            proposalLogits.dims[1] == vocab &&
            proposalLogsumexp.dims.size() == 1 && proposalLogsumexp.dims[0] >= proposalCount &&
            sampledTokenIds.dims.size() == 1 && sampledTokenIds.dims[0] >= proposalCount &&
            int(proposals.size()) == drafts && int(inputTokens.size()) == drafts + 1 &&
            std::equal(proposals.begin(), proposals.end(), inputTokens.begin() + 1);
    }

    std::vector<int> Qwen4ExpModel::ForwardTarget(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill) {
        PrepareWeights();
        if (executionMode == ExecutionMode::Gpu) return ForwardGpu(batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted, verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn, hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill);
        return ForwardHybrid(batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted, verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn, hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill);
    }

    void Qwen4ExpModel::DumpTensorIfRequested(const std::string &name,
                                               const Data &data) const {
        const char *directory = Qwen4TensorDumpDirectory();
        if (!directory) {
            return;
        }
        const char *only = ::q4core::Environment("FASTQ4_QWEN4_DUMP_ONLY");
        if (only != nullptr && only[0] != '\0' && name != only) {
            return;
        }
        Data cpu;
        ToDataType(data, cpu, DataType::FLOAT32);
        cpu.ToDevice(DataDevice::CPU);
        std::string path = std::string(directory) + "/" + name + ".f32";
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream.good()) {
            return;
        }
        const int32_t rank = (int32_t)cpu.dims.size();
        stream.write(reinterpret_cast<const char *>(&rank), sizeof(rank));
        for (int dimension : cpu.dims) {
            int32_t value = dimension;
            stream.write(reinterpret_cast<const char *>(&value), sizeof(value));
        }
        stream.write(reinterpret_cast<const char *>(cpu.cpuData),
                     (std::streamsize)cpu.Count(0) * sizeof(float));
    }
}
