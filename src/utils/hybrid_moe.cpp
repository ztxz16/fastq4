#include "utils/hybrid_moe.h"
#include "../../app/memory.h"
#include "utils.h"
#include "moe_cache_config.h"
#include "devices/cuda/cuda_common.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/cuda-graph-workspace.h"
#include "devices/multicuda/multicuda.cuh"
#include "devices/numas/numasdevice.h"
#include "devices/cuda/cuda-moe-policy.h"
#include "devices/cuda/moe-prefetch.h"

namespace q4core {
HybridMoeGraph::~HybridMoeGraph() { Reset(); }
void HybridMoeGraph::Reset() {
    const int previous = Q4CudaGetDevice();
    if (device >= 0) Q4CudaSetDevice(device);
    if (replay) Q4CudaGraphExecDestroy(replay);
    if (exec) Q4CudaGraphExecDestroy(exec);
    if (graph) Q4CudaGraphDestroy(graph);
    for (void *handle : handles) Q4CudaReleaseNativeMoeFullGraph(handle);
    handles.clear();
    graph = exec = replay = nullptr;
    launches = 0;
    device = -1;
    Q4CudaSetDevice(previous);
}
bool HybridMoeGraph::Compose(const std::vector<const void *> &children,
                            std::vector<void *> ownedHandles) {
    Reset();
    device = Q4CudaGetDevice();
    handles = std::move(ownedHandles);
    bool ok = !children.empty() &&
        Q4CudaGraphCompose(children.data(), children.size(), &graph, &exec);
    if (ok && !handles.empty())
        ok = Q4CudaCreateNativeMoeReplayGraph(graph, handles.data(), handles.size(), &replay);
    if (!ok) Reset();
    return ok;
}
bool HybridMoeGraph::Launch() {
    if (!exec) return false;
    const bool timed = launches < 8 || launches % 64 == 0;
    const bool ok = handles.empty() ? Q4CudaGraphLaunch(exec) :
        Q4CudaLaunchNativeMoeFullGraph(timed ? exec : replay,
            handles.data(), handles.size(), timed);
    if (ok) ++launches;
    return ok;
}

HybridMoeRemoteWorkspace::~HybridMoeRemoteWorkspace() {
    const int original = Q4CudaGetDevice();
    if (source >= 0) Q4CudaSyncDevice(source);
    if (device >= 0) Q4CudaSyncDevice(device);
    if (ready) Q4CudaEventDestroy(ready);
    if (done) Q4CudaEventDestroy(done);
    Q4CudaSetDevice(original);
}

void RunRemoteHybridMoe(HybridMoeRemoteWorkspace &remote,
    const Data &input, const Data &index, const Data &score, Data &output, int device,
    const std::function<void(HybridMoeRemoteWorkspace &)> &compute) {
    Q4Check(input.dataDevice == CUDA && input.dataDeviceIds.size() == 1 &&
        index.dataDevice == CUDA && score.dataDevice == CUDA &&
        index.dataDeviceIds == input.dataDeviceIds && score.dataDeviceIds == input.dataDeviceIds &&
        input.cudaData && index.cudaData && score.cudaData && device >= 0 &&
        device != input.dataDeviceIds.front(), "Invalid remote resident MoE placement.");
    const int source = input.dataDeviceIds.front();
    Q4CudaSetDevice(source);
    const bool capturing = Q4CudaGraphIsCapturingFast();
    if (!remote.ready) {
        Q4Check(!capturing, "Remote MoE must warm up before graph capture.");
        remote.source = source; remote.device = device;
        remote.ready = Q4CudaEventCreate();
        Q4CudaSetDevice(device);
        remote.done = Q4CudaEventCreate();
        Q4Check(Q4CudaGraphPrepareCaptureDevice(), "Remote MoE capture preparation failed.");
    }
    Q4Check(remote.source == source && remote.device == device,
        "Remote MoE graph owner changed.");
    auto allocate = [](Data &dst, DataType type, const std::vector<int> &dims, int owner) {
        if (dst.dataDevice != CUDA || dst.dataDeviceIds != std::vector<int>{owner} || dst.dataType != type) {
            dst.FreeSpace(); dst.dataType = type; dst.UpdateUnitSize();
            dst.dataDevice = CUDA; dst.dataDeviceIds = {owner};
        }
        dst.Resize(dims); dst.Allocate(false);
    };
    auto copy = [](Data &dst, const Data &src) {
        Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
            dst.cudaData, src.cudaData, src.GetBytes()), "Remote MoE async transfer failed.");
    };
    Q4CudaSetDevice(device);
    allocate(remote.input, input.dataType, input.dims, device);
    allocate(remote.index, index.dataType, index.dims, device);
    allocate(remote.score, score.dataType, score.dims, device);
    Q4CudaSetDevice(source);
    copy(remote.input, input); copy(remote.index, index); copy(remote.score, score);
    Q4CudaEventRecordCurrentThread(remote.ready);
    Q4CudaSetDevice(device);
    Q4CudaCurrentThreadStreamWaitEvent(remote.ready);
    if (capturing) Q4Check(Q4CudaGraphJoinCapture(), "Remote MoE capture join failed.");
    std::vector<size_t> allocations;
    {
        Q4CudaAllocationRecorder recorder(capturing ? nullptr : &allocations);
        compute(remote);
    }
    Q4CudaEventRecordCurrentThread(remote.done);
    if (!capturing) {
        Q4CudaEventSynchronize(remote.done);
        Q4Check(Q4CudaReserveGraphWorkspace(allocations), "Remote MoE scratch reservation failed.");
    }
    Q4CudaSetDevice(source);
    Q4CudaCurrentThreadStreamWaitEvent(remote.done);
    allocate(output, remote.output.dataType, remote.output.dims, source);
    copy(output, remote.output);
}

bool IsSharedHostMoeDevice(const std::string &device) {
    return device == "cpu" || device == "numa" || device == "numas" || device.rfind("numa:", 0) == 0;
}
bool MoeHasNativeFp32Output(const Data *weight, HybridMoeMath math) {
    return weight && weight->dataType == EXL3 && math == HybridMoeMath::DeepSeekV41;
}

bool HybridMoeMeasuredNativePrefill(const Data *gate, const Data *down, HybridMoeMath math) {
    if (!gate || !down || gate->dataType != down->dataType) return false;
    switch (gate->dataType) {
    case FP8_E4M3_BLOCK_128:
        return true;
    case FLOAT16: case BFLOAT16:
    case FP8_E4M3: case FP8_E4M3_PERCHANNEL:
        return math == HybridMoeMath::Standard;
    case NVFP4_BLOCK_16: case NVFP4_BLOCK_16_E4M3:
        return math == HybridMoeMath::Standard;
    case NVFP4_BLOCK_16_E4M3_PACKED:
        return math == HybridMoeMath::Standard || math == HybridMoeMath::Glm5;
    case NVFP4_BLOCK_32_E8M0:
        return math == HybridMoeMath::DeepSeekV41;
    default:
        return false;
    }
}

void HybridMoeCachePlan::Add(const std::vector<Data *> &weights,
                            const std::string &device, int cacheDevice) {
    const bool numa = device == "numa" || device.rfind("numa:", 0) == 0;
    if (device != "cpu" && !numa) return;
    layers.push_back({weights.data(), static_cast<int>(weights.size()), cacheDevice});
    allNuma = allNuma && numa;
    allCpu = allCpu && device == "cpu";
}
bool HybridMoeCachePlan::Prepare(const std::function<void()> &registerNumaWeights,
                                 bool allowStreaming) const {
    return Prepare(registerNumaWeights, allowStreaming, {}, false);
}
bool HybridMoeCachePlan::Prepare(const std::function<void()> &registerNumaWeights,
                                 bool allowStreaming, const std::map<int, uint64_t> &deviceBudgets,
                                 bool fullyResident) const {
    if (layers.empty()) return false;
    HostMoePlacementScope placement(allCpu);
    std::function<void()> registerWeights = allNuma ? registerNumaWeights : std::function<void()>{};
    if (allCpu) {
        // Registration belongs to the host backend, regardless of the model's
        // math profile. Keep the cache backend's snapshot/packing order intact.
        for (const auto &layer : layers)
            for (int i = 0; i < layer.count; ++i) {
                const auto *w = layer.weights[i];
                if (w && (w->isDiskWeight || !IsNumasLinearWeightSupported(w) ||
                    (!w->numasData.empty() && !w->hostMoeUnbound))) return false;
            }
        registerWeights = [&] {
            if (registerNumaWeights) registerNumaWeights();
            std::vector<std::pair<Data *, std::string>> pending;
            for (const auto &layer : layers)
                for (int i = 0; i < layer.count; ++i)
                    if (layer.weights[i] && !IsNumasLinearWeightRegistered(layer.weights[i]))
                        pending.push_back({layer.weights[i], i % 2 ? "linear" : "linearSwiglu"});
            if (!pending.empty()) RegisterHostMoeWeightBatch(pending, true);
        };
    }
    std::vector<Q4CudaMoeCacheLayer> cacheLayers;
    cacheLayers.reserve(layers.size());
    for (const auto &layer : layers) {
        cacheLayers.push_back({layer.weights, layer.count,
            math == HybridMoeMath::DeepSeekV41, swigluLimit, math == HybridMoeMath::Glm5,
            layer.cacheDevice, math == HybridMoeMath::Qwen38FlashNext, math == HybridMoeMath::Hy4Flash});
    }
    // One cache group owns one storage backend. Keep native FP4/FP8 kernels
    // when other layers use GGUF, rather than rejecting the whole model or
    // converting every layer to the least common representation.
    // GGUF goes first: backends that snapshot before NUMA registration retain
    // their original ordering. The V4.1 contract already registers first.
    std::map<std::pair<int, int>, std::vector<Q4CudaMoeCacheLayer>> groups;
    for (const auto &layer : cacheLayers) {
        if (!layer.weights || layer.weightsBatch < 4 || !layer.weights[2] || !layer.weights[3]) return false;
        const auto *gate = layer.weights[2], *down = layer.weights[3];
        const bool gguf = gate->dataType == DATA_GGUF_FORMAT || down->dataType == DATA_GGUF_FORMAT ||
            gate->isGGUFData || down->isGGUFData;
        const auto key = gguf ? std::make_pair(-1, -1) :
            std::make_pair(int(gate->dataType), int(down->dataType));
        groups[key].push_back(layer);
    }
    auto prepareGroup = [&](const std::vector<Q4CudaMoeCacheLayer> &group,
                            const std::map<int, uint64_t> &budgets) {
        const auto source = allCpu && !registerWeights ? Q4CompactHostWeights::BorrowImmutable
                                                       : Q4CompactHostWeights::Snapshot;
        return Q4CudaPrepareMoeCacheWithBudgets(group.data(), int(group.size()), registerWeights,
            allowStreaming, budgets, fullyResident, source);
    };
    if (groups.size() == 1) {
        // Preserve the original budget and registration behavior for uniform models.
        if (!prepareGroup(cacheLayers, deviceBudgets)) return false;
        return Q4CudaSetMoeCacheBudgetFraction(const_cast<Data **>(layers.front().weights),
            layers.front().count, budgetFraction);
    }
    if (math == HybridMoeMath::DeepSeekV41 && registerWeights) registerWeights();
    auto bytes = [](const std::vector<Q4CudaMoeCacheLayer> &selected, int device) {
        long double total = 0;
        for (const auto &layer : selected) {
            if (device >= 0 && layer.cacheDevice >= 0 && layer.cacheDevice != device) continue;
            for (int i = 2; i < layer.weightsBatch; ++i)
                if (layer.weights[i]) total += layer.weights[i]->GetBytes();
        }
        return total;
    };
    const long double total = bytes(cacheLayers, -1);
    if (!(total > 0)) return false;
    bool prepared = true;
    std::vector<const Data *> keys;
    for (const auto &entry : groups) {
        const auto &group = entry.second;
        // Divide, never duplicate, the existing per-device budget. Account for
        // PP ownership independently so uneven stage layouts do not waste slots.
        std::map<int, uint64_t> budgets;
        for (int device = 0; device < Q4CudaGetDeviceCount(); ++device) {
            const long double owned = bytes(cacheLayers, device), part = bytes(group, device);
            const auto explicitBudget = deviceBudgets.find(device);
            const uint64_t budget = explicitBudget == deviceBudgets.end()
                ? uint64_t(GetMoeCudaCacheDeviceBytes(device) * budgetFraction) : explicitBudget->second;
            budgets[device] = owned > 0 ? uint64_t(budget * (part / owned)) : 0;
        }
        const bool ok = prepareGroup(group, budgets) &&
            Q4CudaSetMoeCacheBudgetFraction(const_cast<Data **>(group.front().weights),
                group.front().weightsBatch, double(budgetFraction * (bytes(group, -1) / total)));
        prepared = prepared && ok;
        if (ok) keys.push_back(group.front().weights[2]);
        std::fprintf(stderr, "[fastq4] Expert cache storage group: %zu layers, %.3f GiB weights, %s.\n",
            group.size(), double(bytes(group, -1) / (1ULL << 30)), ok ? "ready" : "host fallback");
    }
    return prepared && Q4CudaLinkMoeCacheGroups(keys);
}

struct HybridMoeBatch::Impl {
    int device = -1;
    Data **weights = nullptr;
    int count = 0, layer = -1;
    void *owner = nullptr;
    Data input, index, score, output;
    HybridMoeGraph graph; // Destroy before the storage and cache handle it uses.
    ~Impl() {
        const int previous = Q4CudaGetDevice();
        if (device >= 0) Q4CudaSetDevice(device);
        if (graph) Q4CudaSyncCurrentThreadStream();
        graph.Reset();
        Q4CudaSetDevice(previous);
    }
};
HybridMoeBatch::HybridMoeBatch() = default;
HybridMoeBatch::~HybridMoeBatch() = default;
bool HybridMoeBatch::Run(const Data &input, const Data &index, const Data &score,
                        Data &output, Data **weights, int count, int layer,
                        const std::function<void()> &launchParallel) {
    if (Q4CudaGraphIsCapturingFast() || input.dims.size() != 2 || input.dims[0] < 1 ||
        input.dataDevice != CUDA || input.dataDeviceIds.size() != 1 ||
        index.dataDevice != CUDA || score.dataDevice != CUDA ||
        index.dataDeviceIds != input.dataDeviceIds || score.dataDeviceIds != input.dataDeviceIds ||
        index.dims.size() != 2 || index.dims[0] != input.dims[0] || score.dims != index.dims ||
        index.dataType != INT32 || score.dataType != FLOAT32) return false;
    const int device = input.dataDeviceIds.front();
    if (Q4CudaGetDevice() != device) return false;
    auto *owner = Q4CudaNativeMoeGraphOwner(weights, count, input.dims[0]);
    if (!owner) return false;
    HostMoePlacementScope placement(weights && count >= 4 ? weights[2] : nullptr);
    if (!impl || impl->owner != owner || impl->device != device || impl->weights != weights ||
        impl->count != count || impl->layer != layer || impl->input.dims != input.dims ||
        impl->index.dims != index.dims || impl->input.dataType != input.dataType) {
        // A different width needs fresh mapped mailboxes. Keep the prepared
        // width intact and let the caller use the existing grouped MoE path.
        if (fastq4::memory::sealed()) return false;
        impl.reset();
        auto next = std::make_unique<Impl>();
        next->device = device; next->weights = weights; next->count = count;
        next->owner = owner; next->layer = layer;
        next->input.CopyFrom(input); next->index.CopyFrom(index); next->score.CopyFrom(score);
        void *child = nullptr;
        void *handle = Q4CudaCreateNativeMoeFullGraph(next->input, next->index, next->score,
            next->output, weights, count, layer, nullptr, &child);
        if (!handle || !child) {
            if (handle) Q4CudaReleaseNativeMoeFullGraph(handle);
            return false;
        }
        if (!next->graph.Compose({child}, {handle})) return false;
        impl = std::move(next);
    } else {
        for (auto pair : {std::make_pair(&impl->input, &input),
                          std::make_pair(&impl->index, &index),
                          std::make_pair(&impl->score, &score)})
            Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                pair.first->cudaData, pair.second->cudaData, pair.second->GetBytes()),
                "Hybrid batch input transfer failed");
    }
    // The caller's branch is submitted once, only after eligibility succeeds.
    // The mailbox graph owns the routed CPU/GPU join and any staged uploads.
    if (launchParallel) launchParallel();
    Q4Check(impl->graph.Launch(), "Hybrid batch expert replay failed");
    output.CopyFrom(impl->output);
    return true;
}

HybridMoeDecodeStep::~HybridMoeDecodeStep() { Finish(); }
void HybridMoeDecodeStep::Begin(Data **weights, int count, int topk,
                               const std::vector<int> *devices) {
    Finish();
    policy = Q4CudaBeginMoeDecode(weights, count, topk, devices);
}
void HybridMoeDecodeStep::WaitCpu() {
    Q4CudaWaitMoeDecodeCpu(policy);
}
void HybridMoeDecodeStep::Finish() {
    if (!policy) return;
    void *current = policy;
    policy = nullptr;
    if (deviceLocal) Q4CudaEndMoeDecodeOnDevice(current);
    else Q4CudaEndMoeDecode(current);
}
HybridMoeDecodeGroup::~HybridMoeDecodeGroup() {
    // Preserve deterministic device order. Individual destructors become no-ops.
    for (auto &entry : steps) entry.second.Finish();
}
bool HybridMoeDecodeGroup::Begin(int device, Data **weights, int count, int topk,
                                 const std::vector<int> *devices) {
    const auto found = steps.find(device);
    if (found != steps.end()) return bool(found->second);
    HybridMoeDecodeStep step;
    step.Begin(weights, count, topk, devices);
    if (!step) return false;
    steps.emplace(device, std::move(step));
    return true;
}
void HybridMoeDecodeGroup::Finish(int device) {
    const auto found = steps.find(device);
    if (found != steps.end()) found->second.Finish();
}
void HybridMoePrefetch(std::vector<std::vector<Data *>> &weights,
                       int layer, int endLayer, bool pipelinedPrefill,
                       int rows, const std::string &expertDevice) {
    if (!pipelinedPrefill || rows < 1024 || layer < 0 || layer >= endLayer ||
        layer >= int(weights.size()) ||
        !IsSharedHostMoeDevice(expertDevice)) return;
    auto &table = weights[layer];
    if (table.size() <= 2) return;
    HostMoePlacementScope placement(table[2]);
    Q4CudaPrefetchMoeGGUFHost(table.data(), int(table.size()) / 2 - 1);
}
bool RunHybridMoe(const Data &input, const Data &index, const Data &score,
                  Data &output, Data **weights, int count, int layer,
                  const std::function<void()> &launchParallel) {
    HostMoePlacementScope placement(weights && count >= 4 ? weights[2] : nullptr);
    return Q4CudaMergeMOEHybrid(input, index, score, output, weights, count,
                                   layer, launchParallel);
}
bool RunHybridMoeOnDevices(const Data &input, const Data &index, const Data &score,
                          Data &output, Data **weights, int count, int layer,
                          const std::vector<int> &devices,
                          const std::function<void()> &launchParallel) {
    HostMoePlacementScope placement(weights && count >= 4 ? weights[2] : nullptr);
    return Q4CudaMergeMOEHybridOnDevices(input, index, score, output,
        weights, count, layer, devices, launchParallel);
}
}
