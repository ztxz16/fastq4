#pragma once

#include "nvfp4-exchange-gemm.cuh"
#include "exchange-block-fp8.cuh"
#include "devices/numas/numasdevice.h"

namespace {
bool InitExchangeUpload(ExpertExchange &x, int buffers) {
    if (!x.prefillCopyStream &&
        cudaStreamCreateWithFlags(&x.prefillCopyStream, cudaStreamNonBlocking) != cudaSuccess) return false;
    for (int i = 0; i < buffers; ++i) {
        if (!x.prefillStageReady[i] &&
            cudaEventCreateWithFlags(&x.prefillStageReady[i], cudaEventDisableTiming) != cudaSuccess) return false;
        if (!x.prefillComputeDone[i] &&
            cudaEventCreateWithFlags(&x.prefillComputeDone[i], cudaEventDisableTiming) != cudaSuccess) return false;
    }
    return true;
}

bool TryGroupedExchangeFp8(ExpertExchange &x, DeviceCache &cache, const OffloadLayout &l,
        const q4core::Data &in, const q4core::Data &scores, q4core::Data &out,
        const std::vector<std::vector<int>> &byExpert, const std::unordered_set<int> &selected) {
    using namespace q4core;
    // Match the resident block FP8 crossover. Keep decode, draft and
    // verification on their existing operators, even for large batches.
    if (l.weightType != FP8_E4M3 || in.dims[0] <= 64 ||
        (routePhase != Q4MoeRoutePhase::Unspecified && routePhase != Q4MoeRoutePhase::SmallPrefill) ||
        l.gateBlockK != 128 || l.gateBlockM != 128 ||
        l.downBlockK != 128 || l.downBlockM != 128 || l.swigluLimit != 0 ||
        !cache.pageableSource || !cache.pageableSource->compact.blockScales ||
        Q4CudaRuntimeArch() < 70 || !cache.prefillWorkspace.expired())
        return false;
    if (!InitExchangeUpload(x, 2)) {
        cudaGetLastError();
        return false;
    }
    std::vector<exchange_fp8::Expert> order;
    order.reserve(selected.size());
    int resident = 0;
    for (bool local : {true, false}) {
        for (int e = 0; e < l.experts; ++e) {
            if ((x.prefillHomes[e] < 0) != local || !selected.count(e + 1)) continue;
            order.push_back({&x.prefillViews[2 * e], &x.prefillViews[2 * e + 1], &byExpert[e]});
        }
        if (local) resident = int(order.size());
    }
    return exchange_fp8::run(in, scores, out, order, resident, x.prefillCopyStream, x.prefillStageReady, x.prefillComputeDone,
        [&](void *dst, const void *src, size_t bytes, cudaStream_t stream) {
            return cache.pageableSource->compact.CopyToDeviceAsync(dst, src, bytes, stream);
        });
}

template<typename T>
__global__ void MergeExchangePartial(T *output, const float *cpu, size_t elements) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) output[i] = ActivationTraits<T>::FromFloat(ActivationTraits<T>::ToFloat(output[i]) + cpu[i]);
}

// Snapshot physical ownership before a bulk prompt. The existing grouped
// operator borrows GPU homes and stages CPU homes in bounded groups. Decode
// cannot change ownership until the operator's readers have finished.
void RunCanonicalExchangePrefill(OffloadGroup &group, DeviceCache &cache, int table,
        const q4core::Data &input, const q4core::Data &ids, const q4core::Data &scores, q4core::Data &output) {
    using namespace q4core;
    auto &x = *group.exchange;
    const auto &l = group.LayerLayout(table);
    const int experts = l.experts, base = table * experts;
    Data index(q4core::INT32, ids.dims), score(FLOAT32, scores.dims);
    index.Allocate(false); score.Allocate(false);
    x.prefillHomes.resize(experts);
    const auto stream = cudaStreamPerThread;
    checkCudaErrors("exchange prefill homes", cudaMemcpyAsync(x.prefillHomes.data(), x.view.homes + base,
        experts * sizeof(int), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors("exchange prefill routes", cudaMemcpyAsync(index.cpuData, ids.cudaData, ids.GetBytes(), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors("exchange prefill scores", cudaMemcpyAsync(score.cpuData, scores.cudaData, scores.GetBytes(), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors("exchange prefill route ready", cudaStreamSynchronize(stream));
    std::unordered_set<int> selected;
    std::vector<std::vector<int>> byExpert(experts);
    const auto *routes = reinterpret_cast<const int *>(index.cpuData);
    for (int r = 0; r < ids.Count(0); ++r) {
        if (routes[r] == -1) continue; // A different EP rank owns this route.
        if (unsigned(routes[r]) >= unsigned(experts)) throw std::runtime_error("Invalid exchange prefill route");
        if (byExpert[routes[r]].empty()) selected.insert(routes[r] + 1);
        byExpert[routes[r]].push_back(r);
    }
    if (x.prefillViews.empty()) {
        x.prefillViews.resize(2 * experts);
        x.prefillWeights.resize(2 * (experts + 1));
        for (int i = 0; i < 2 * experts; ++i) {
            auto &view = x.prefillViews[i];
            view.isFake = true;
            view.isModelWeight = true;
            x.prefillWeights[i + 2] = &view;
        }
    }
    for (int expert = 0; expert < experts; ++expert) for (int part : {0, 1}) {
        auto &v = x.prefillViews[expert * 2 + part];
        auto &w = *x.tensors[2 * (base + expert) + part];
        v.dataType = w.dataType; v.ggmlType = w.ggmlType; v.ggmlTensor = w.ggmlTensor;
        v.blockK = w.blockK; v.blockM = w.blockM;
        v.dims = w.dims; v.strides = w.strides; v.UpdateUnitSize();
        v.expansionBytes = w.GetBytes(); v.expansionSize = w.Count(0);
        v.dataDeviceIds = {x.device}; v.disableGGUFRepack = true;
        const int home = x.prefillHomes[expert];
        v.cpuData = home < 0 ? nullptr : x.payloads[size_t(home)*2+part].get();
        v.cudaData = home < 0 ? cache.records + size_t(~home)*l.recordStride + (part ? l.downOffset : 0) : nullptr;
        v.dataDevice = home < 0 ? CUDA : CPU;
        v.cudaDataBorrowed = home < 0;
        if (w.dataType == FP8_E4M3) {
            const size_t offset = size_t(base + expert) * (l.gateScaleBytes + l.downScaleBytes) + (part ? l.gateScaleBytes : 0);
            v.extraCudaData = {cache.pageableSource->compact.blockScales + offset / sizeof(float), nullptr};
            v.extraCudaHalfData = {nullptr};
        }
    }
    Data in, out, w1, w2, w3;
    in.FakeFrom(input, 0); in.Resize(input.dims);
    out.FakeFrom(output, 0); out.Resize(output.dims);
    const int rows = input.dims[0];
    const bool small = rows <= FASTQ4_CUDA_MOE_CACHE_MAX_BATCH;
    auto &cost = small ? x.verifyCost : x.bulkCost;
    const int topk = ids.dims[1], hidden = l.hidden;
    auto submitGpu = [&] {
        if (selected.empty()) {
            checkCudaErrors("empty exchange subset", cudaMemsetAsync(out.cudaData, 0, out.GetBytes(), stream));
        } else if (TryGroupedExchangeFp8(x, cache, l, in, scores, out, byExpert, selected)) {
            return;
        } else {
            DoCudaMergeMOEFromCPU(in, out, index, score, w1, w2, w3, x.prefillWeights.data(), nullptr,
                0, true, selected, false, MoeGateSwiglu, false, 0, 0, false, false);
        }
        checkCudaErrors("exchange prefill readers", cudaStreamSynchronize(stream));
    };
    const auto &weight = *x.tensors[2*base];
    if (!NVFP4CpuSplitEnabled() || !HostNVFP4DecodeSupported(input.dataType) ||
        !HostExchangeProjectionSupported(weight) || !HostExchangeProjectionSupported(*x.tensors[2*base+1])) {
        submitGpu();
        return;
    }
    std::vector<int> cold;
    for (int e = 0; e < experts; ++e) if (x.prefillHomes[e] >= 0 && !byExpert[e].empty()) cold.push_back(e);
    if (cold.empty()) { submitGpu(); return; }
    // Each cold upload costs one record independently of the number of rows.
    // Keep high-reuse experts on GPU and balance the two observed critical paths.
    std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return byExpert[a].size() < byExpert[b].size(); });
    const double totalGpuUnits = cold.size() + .01*size_t(rows)*topk;
    int split = std::max(1, int(cold.size()*3/4));
    double cpuUnits = 0, gpuUnits = totalGpuUnits;
    if (cost.cpu > 0 && cost.gpu > 0) {
        double best = cost.gpu * totalGpuUnits;
        split = 0;
        for (size_t i = 0; i < cold.size(); ++i) {
            const auto n = byExpert[cold[i]].size();
            cpuUnits += 8 + n; gpuUnits -= 1 + .01*n;
            const double elapsed = std::max(cpuUnits*cost.cpu, gpuUnits*cost.gpu);
            if (elapsed < best) { best = elapsed; split = int(i)+1; }
        }
    }
    if (!split) { submitGpu(); return; }
    const size_t elements = size_t(rows)*hidden, packed = input.dataType == FLOAT16 ? input.GetBytes() : 0;
    const size_t hostBytes = 2*elements*sizeof(float) + packed;
    if (x.prefillBytes < hostBytes) {
        if (x.prefillHost.Allocate(hostBytes) != cudaSuccess || !x.prefillHost.Device()) {
            cudaGetLastError(); x.prefillBytes = 0;
            submitGpu(); return;
        }
        x.prefillBytes = hostBytes;
    }
    if (x.numa && x.prefillNumaWorkers.empty()) x.prefillNumaWorkers = GetNumasExpertWorkerIds();
    auto *hostInput = static_cast<float *>(x.prefillHost.Host());
    auto *hostOutput = hostInput + elements;
    void *raw = packed ? static_cast<void *>(hostOutput + elements) : hostInput;
    checkCudaErrors("exchange host expert inputs", cudaMemcpyAsync(raw, input.cudaData, input.GetBytes(), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors("exchange host inputs ready", cudaStreamSynchronize(stream));
    if (packed) HostNVFP4HalfToFloat(static_cast<const uint16_t *>(raw), hostInput, elements);
    std::vector<HostNVFP4PrefillTask> tasks;
    cpuUnits = 0; gpuUnits = totalGpuUnits;
    for (int i = 0; i < split; ++i) {
        const int e = cold[i], home = x.prefillHomes[e], n = int(byExpert[e].size());
        selected.erase(e+1);
        cpuUnits += 8+n; gpuUnits -= 1+.01*n;
        for (int first = 0; first < n; first += 16)
            tasks.push_back({x.tensors[2*(base+e)], x.tensors[2*(base+e)+1], x.payloads[2*home].get(),
                x.payloads[2*home+1].get(), byExpert[e].data()+first, std::min(16,n-first),
                home % std::max(1, x.prefillNumaNodes)});
    }
    using Clock = std::chrono::steady_clock;
    double cpuUs = 0.0, gpuUs = 0.0;
    std::unique_lock<std::mutex> guard(HostMoePoolMutex());
    HostNVFP4PrefillGrouped(tasks, hostInput, reinterpret_cast<const float *>(score.cpuData), hostOutput,
        rows, topk, hidden, l.inter, input.dataType, x.prefillNumaWorkers, [&] {
            auto start = Clock::now();
            submitGpu();
            gpuUs = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
        }, &cpuUs);
    guard.unlock();
    auto update = [](double &average, double value) { average = average > 0 ? .75*average + .25*value : value; };
    if (cpuUs > 0) update(cost.cpu, cpuUs / cpuUnits);
    if (gpuUnits > .01 && gpuUs > 0) update(cost.gpu, gpuUs / gpuUnits);
    auto *partial = static_cast<const float *>(x.prefillHost.Device()) + elements;
    const int blocks = int((elements+255)/256);
    if (input.dataType == FLOAT32)
        MergeExchangePartial<float><<<blocks,256,0,stream>>>(static_cast<float *>(output.cudaData), partial, elements);
    else
        MergeExchangePartial<half><<<blocks,256,0,stream>>>(static_cast<half *>(output.cudaData), partial, elements);
    checkCudaErrors("exchange merge host experts", cudaGetLastError());
    checkCudaErrors("exchange release host partial", cudaStreamSynchronize(stream));
    if (small) return;
    ++cache.prefillStats[0];
    const size_t weightBytes = l.gateBytes + l.downBytes;
    for (int id : selected) {
        const int e = id-1;
        ++cache.prefillStats[1];
        cache.prefillStats[2] += byExpert[e].size();
        if (x.prefillHomes[e] < 0) {
            ++cache.prefillStats[3];
            cache.prefillStats[4] += byExpert[e].size();
            cache.prefillStats[5] += weightBytes;
        } else cache.prefillStats[6] += weightBytes;
    }
}

struct ExchangeCpuWork {
    const int *ids, *routes, *homes;
    float *vectors;
    int table;
    q4core::DataType type;
};

void ProjectExchangeCpu(DeviceCache &cache, ExpertExchange &exchange, const ExchangeCpuWork &work, int count,
                        int experts, int hidden, int inter, float *mid);

// The replaceable tail never holds the only copy. Unpublish it before borrowing
// its bytes. Logical owners and their (possibly permuted) host homes stay put.
__global__ void BorrowExchangeTail(int first, int count, int *keys, int *slots, int *mappedSlots,
                                   unsigned long long *lastUsed, int *previous = nullptr, int tag = -1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int slot = first + i, key = keys[slot];
    if (key >= 0 && slots[key] == slot) {
        slots[key] = -1;
        if (mappedSlots) mappedSlots[key] = -1;
    }
    if (previous) previous[i] = key;
    keys[slot] = tag;
    lastUsed[slot] = 0;
}

// Bulk GEMMs read the three global NVFP4 scales from the expert table.
// The single-row GEMV expects them in the record, including temporary slots.
__global__ void BindExchangeSuffix(const int *slots, int *routeSlots, const int *experts,
                                   const MappedNVFP4Expert *table, uint8_t *records,
                                   size_t stride, size_t scalesOffset, int firstSlot, int topk) {
    const int i = threadIdx.x;
    if (i >= topk) return;
    const int slot = routeSlots[i] = slots[i];
    if (slot < firstSlot) return;
    for (int j = 0; j < i; ++j)
        if (slots[j] == slot) return;
    float *scale = reinterpret_cast<float *>(records + size_t(slot) * stride + scalesOffset);
    for (int j = 0; j < 3; ++j) scale[j] = table[experts[i]].scale[j];
}

// This pass never publishes a temporary slot as an owner. Admission remains
// responsible for the actual exchange, including the final decode row.
void UploadNextExchangeTable(ExpertExchange &x, DeviceCache &cache, const OffloadLayout &l) {
    auto &ahead = x.ahead;
    if (ahead.entries.empty()) return;
    const auto copyStream = x.prefillCopyStream;
    const auto d2hStream = x.prefillD2hStream;
    const int count = int(ahead.entries.size());
    checkCudaErrors("exchange lookahead wait", cudaStreamWaitEvent(copyStream, x.prefillSuffixEnd, 0));
    BorrowExchangeTail<<<1, count, 0, copyStream>>>(
        ahead.entries.back().slot, count, cache.slotKeys, cache.keyToSlot,
        cache.mappedKeyToSlot, cache.lastUsed, nullptr, ExchangeLookahead::tag);
    checkCudaErrors("exchange lookahead slots", cudaGetLastError());
    if (ahead.staged) {
        // Bulk compute and the suffix have released both staging banks.
        // The next layer waits on admissionDone before reusing their events.
        checkCudaErrors("exchange gather wait", cudaStreamWaitEvent(d2hStream, x.prefillSuffixEnd, 0));
    }
    for (int i = ahead.staged; i < count; ++i) {
        const auto &v = ahead.entries[i];
        auto *dst = cache.records + size_t(v.slot) * l.recordStride;
        const auto &mapped = cache.pageableSource->compact;
        checkCudaErrors("exchange lookahead gate", mapped.CopyToDeviceAsync(
            dst, v.gate, l.gateBytes, copyStream));
        checkCudaErrors("exchange lookahead down", mapped.CopyToDeviceAsync(
            dst + l.downOffset, v.down, l.downBytes, copyStream));
    }
    if (ahead.staged) {
        // Fill bank N+1 on the metadata stream while the copy engine uploads
        // bank N. The callback cursor advances in metadata-stream order.
        for (int i = 0, batch = 0; i < ahead.staged; i += ahead.capacity, ++batch) {
            const int bank = batch & 1;
            if (batch >= 2)
                checkCudaErrors("exchange reuse staging bank",
                    cudaStreamWaitEvent(d2hStream, x.prefillComputeDone[bank], 0));
            checkCudaErrors("exchange gather", cudaLaunchHostFunc(d2hStream,
                ExchangeLookahead::Gather, &ahead));
            checkCudaErrors("exchange gather ready", cudaEventRecord(x.prefillStageReady[bank], d2hStream));
            checkCudaErrors("exchange gather readers", cudaStreamWaitEvent(copyStream, x.prefillStageReady[bank], 0));
            const int end = std::min(i + ahead.capacity, ahead.staged);
            auto *dst = cache.records + size_t(ahead.entries[end - 1].slot) * l.recordStride;
            checkCudaErrors("exchange gathered upload", cudaMemcpyAsync(dst, ahead.Bank(i),
                size_t(end - i) * l.recordStride, cudaMemcpyHostToDevice, copyStream));
            checkCudaErrors("exchange release staging bank", cudaEventRecord(x.prefillComputeDone[bank], copyStream));
        }
    }
    checkCudaErrors("exchange lookahead done", cudaEventRecord(cache.admissionDone, copyStream));
}

template <class T>
int RunTypedExchangePrefill(OffloadGroup &group, DeviceCache &cache, int table, const q4core::Data &input,
                            const int *ids, const float *scores, q4core::Data &output, int rows,
                            const std::function<void()> &runSuffix) {
    auto &x = *group.exchange;
    const auto &l = group.layout;
    const int experts = l.experts, topk = x.topk, hidden = l.hidden, inter = l.inter;
    if (!SupportsNVFP4WideDecode(l) || l.swigluLimit != 0 || (uintptr_t(input.cudaData) & 15) ||
        !cache.pageableSource || !cache.pageableSource->compact.deviceTable || cache.slotOffsets ||
        x.managed.size() * sizeof(void *) < 4096 ||
        (inter % kExchangeGateN) != 0 || (hidden % kExchangeDownN) != 0)
        return 0;
    if (!x.prefillChecked) {
        x.prefillChecked = true;
        cudaFuncAttributes attr{};
        unsigned metaFlags = cudaEventDisableTiming;
        // This fence can span a full layer of attention. Let the submitting
        // thread sleep while the driver runs the prefetch callback.
        if (cache.pageableSource->PartialMapping()) metaFlags |= cudaEventBlockingSync;
        const bool ready = cudaFuncGetAttributes(&attr, ExchangePrefillGemm<T, true>) == cudaSuccess &&
            (x.prefillArch = std::min(attr.binaryVersion, attr.ptxVersion)) >= 70 &&
            InitExchangeUpload(x, 4) &&
            cudaStreamCreateWithFlags(&x.prefillD2hStream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreate(&x.prefillStart) == cudaSuccess &&
            cudaEventCreate(&x.prefillEnd) == cudaSuccess &&
            cudaEventCreate(&x.prefillSuffixEnd) == cudaSuccess &&
            cudaEventCreate(&x.prefillResEnd) == cudaSuccess &&
            cudaEventCreateWithFlags(&x.prefillInputReady, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&x.prefillMetaDone, metaFlags) == cudaSuccess &&
            cudaEventCreateWithFlags(&x.prefillInputDone, cudaEventDisableTiming) == cudaSuccess;
        if (!ready) {
            cudaGetLastError();
            x.prefillArch = 0;
        }
    }
    if (x.prefillArch < 70 || !x.prefillCopyStream || !x.prefillD2hStream) return 0;
    if (std::is_same<T, float>::value && (CUDART_VERSION < 11000 || x.prefillArch < 80)) return 0;
    constexpr bool isWide = std::is_same<T, float>::value;
#ifdef FASTQ4_ENABLE_NVFP4_TMA_MOE_SM120
    namespace native = q4core::cuda::nvfp4_tma_moe;
    const bool wantNative = isWide && hidden == 2048 && inter == 512 && topk == 8 &&
        rows >= native::MinW4A4Rows && x.prefillArch >= 120 &&
        native::GetPrefillMode() == q4core::Nvfp4PrefillMode::Fast;
#else
    constexpr bool wantNative = false;
#endif
    const int tail = std::min(cache.slots - x.view.exclusive, wantNative ? 94 : topk);
    if (!tail || x.view.exclusive < 1 || size_t(rows) * topk > INT_MAX || !cache.prefillWorkspace.expired())
        return 0;

    // Choose ping-pong staging buffers (numStageBufs x slotsPerBuf) out of the
    // replaceable tail slots so staged cold experts launch in multi-expert waves
    // that saturate GPU SMs while overlapping H2D copies.
    const int maxChunkRows = std::min(rows, wantNative ? 4096 : 512);
    int numStageBufs = 0, slotsPerBuf = 0, numStageSlots = 0;
    int capacity = 0;
    bool useHalfPartial = false;
    struct StageCand { int bufs, perBuf; size_t minGateRoutes; };
    // Include one tail tile per expert during warmup as well. Otherwise the
    // first real prompt can reallocate both pinned banks for just a few KiB.
    const size_t extraTiles = wantNative ? std::min(experts, 128 * topk) : 0;
    const StageCand cands[] = {
        // Leave 16 slots for the quantized input and a 16K-route wave.
        {2, 39, 0},
        {2, 32, 0}, {2, 16, 0}, {2, 8, 0},
        {2, 3, 1024}, // 6 stage slots (2x3 ping-pong), 2 scratch slots (~1700 FP32 gate routes)
        {2, 2, 512},  // 4 stage slots (2x2 ping-pong)
        {2, 1, 32},   // 2 stage slots (2x1 ping-pong)
        {1, 1, 32},   // 1 stage slot
        {0, 0, 32}    // mapped host fallback
    };
    for (const auto &sc : cands) {
        const int cand = sc.bufs * sc.perBuf;
        if (sc.perBuf > 32 && (!wantNative || rows < 2048 || !cache.pageableSource->PartialMapping())) continue;
        if (cand >= tail && cand > 0) continue;
        if (wantNative && cand && tail >= 8) {
            // Leave room for one quantized input and at least one 512-route wave.
            const size_t needed = size_t(maxChunkRows) * (hidden * 9 / 16 + 4 + topk * 5) + (1u << 20);
            if (size_t(tail - cand) * l.recordStride < needed) continue;
        }
        if (!cand && cache.pageableSource->PartialMapping()) continue;
        const size_t scratchBytes = size_t(tail - cand) * l.recordStride;
        int cap = maxChunkRows;
        bool halfPartial = false;
        if (!isWide) {
            const size_t perRowPartial = size_t(topk) * hidden * sizeof(T) + size_t(topk) * sizeof(int) * 2;
            const size_t perRowAccum = size_t(hidden) * sizeof(float) + size_t(topk) * sizeof(int) * 2;
            const size_t minGate = size_t(kExchangeTileRows) * inter * sizeof(T) +
                                   size_t(experts + 16) * sizeof(ExchangeTile) + 256;
            if (scratchBytes > minGate + size_t(cap) * perRowPartial) {
                halfPartial = true;
            } else if (scratchBytes > minGate + perRowAccum) {
                cap = int(std::min<size_t>(cap, (scratchBytes - minGate) / perRowAccum));
            } else {
                continue;
            }
        }
        if (cap < 1) continue;
        const size_t maxRoutesCap = size_t(cap) * topk;
        const size_t maxTilesCap = size_t(experts) + extraTiles + maxRoutesCap / kExchangeTileRows + 2;
        const size_t metaBytes = AlignUp(maxRoutesCap * sizeof(int) + maxTilesCap * sizeof(ExchangeTile) + 128, 128);
        const size_t accumBytes = isWide ? 0 : AlignUp(
            halfPartial ? size_t(maxRoutesCap) * hidden * sizeof(T) : size_t(cap) * hidden * sizeof(float), 128);
        if (scratchBytes <= metaBytes + accumBytes) continue;
        const size_t gateAvail = scratchBytes - metaBytes - accumBytes;
        const size_t maxGateRoutes = gateAvail / (size_t(inter) * sizeof(T));
        if (maxGateRoutes < sc.minGateRoutes) continue;
        numStageBufs = sc.bufs;
        slotsPerBuf = sc.perBuf;
        numStageSlots = cand;
        capacity = cap;
        useHalfPartial = halfPartial;
        break;
    }
    if (!capacity) return 0;

    // Pinned input/output also provide upload banks on the GPU-only native path.
    const size_t capRoutes = size_t(capacity) * topk;
    const size_t capIds = capRoutes + size_t(topk);
    const size_t maxTiles = size_t(experts) + extraTiles + capRoutes / kExchangeTileRows + 2;
    const size_t metaHostBytes = AlignUp(
        (size_t(experts) * 3 + capIds + capRoutes * 3) * sizeof(int) +
        capRoutes * sizeof(float) +
        maxTiles * sizeof(ExchangeTile), 64);
    const size_t inputFloatBytes = AlignUp(size_t(capacity) * hidden * sizeof(float), 64);
    const size_t inputRawBytes = isWide ? 0 : AlignUp(size_t(capacity) * hidden * sizeof(T), 64);
    const size_t outputFloatBytes = AlignUp(size_t(capacity) * hidden * sizeof(float), 64);
    const size_t neededHostBytes = metaHostBytes + inputFloatBytes + inputRawBytes + outputFloatBytes;
    if (x.prefillBytes < neededHostBytes) {
        if (x.prefillPendingTiming) {
            checkCudaErrors("exchange prefill realloc sync", cudaStreamSynchronize(cudaStreamPerThread));
            if (cache.admissionDone && !x.ahead.entries.empty())
                checkCudaErrors("exchange release lookahead", cudaEventSynchronize(cache.admissionDone));
        }
        if (x.prefillHost.Allocate(neededHostBytes) != cudaSuccess || !x.prefillHost.Device()) {
            cudaGetLastError();
            return 0;
        }
        x.prefillBytes = neededHostBytes;
    }

    auto *baseHost = static_cast<uint8_t *>(x.prefillHost.Host());
    auto *baseDev = static_cast<uint8_t *>(x.prefillHost.Device());
    auto aliasPtr = [&](const void *p) -> void * {
        return baseDev + (static_cast<const uint8_t *>(p) - baseHost);
    };

    int *hostHomes = reinterpret_cast<int *>(baseHost);
    int *hostResSlots = hostHomes + experts;
    int *hostIds = hostResSlots + experts;
    int *hostOrder = hostIds + capIds;
    int *hostStageOrder = hostOrder + capRoutes; // previous staging tags, then suffix slots
    int *hostCounts = hostStageOrder + capRoutes;
    float *hostScores = reinterpret_cast<float *>(hostCounts + experts);
    auto *hostTiles = reinterpret_cast<ExchangeTile *>(hostScores + capRoutes);
    float *hostInputFloat = reinterpret_cast<float *>(baseHost + metaHostBytes);
    T *hostInputRaw = isWide ? reinterpret_cast<T *>(hostInputFloat)
                             : reinterpret_cast<T *>(baseHost + metaHostBytes + inputFloatBytes);
    float *hostOutput = reinterpret_cast<float *>(baseHost + metaHostBytes + inputFloatBytes + inputRawBytes);
    const float *mappedCpuOut = static_cast<const float *>(aliasPtr(hostOutput));
    const int *mappedResSlots = static_cast<const int *>(aliasPtr(hostResSlots));

    const int firstSlot = cache.slots - tail;
    const int scratchSlot = firstSlot + numStageSlots;
    const size_t scratchBytes = size_t(tail - numStageSlots) * l.recordStride;
    uint8_t *scratch = cache.records + size_t(scratchSlot) * l.recordStride;
    int *deviceOrder = reinterpret_cast<int *>(scratch);
    auto *deviceTiles = reinterpret_cast<ExchangeTile *>(deviceOrder + capRoutes);
    const size_t devMetaBytes = AlignUp(reinterpret_cast<uint8_t *>(deviceTiles + maxTiles) - scratch, 128);
    T *devicePartial = (!isWide && useHalfPartial) ? reinterpret_cast<T *>(scratch + devMetaBytes) : nullptr;
    float *deviceAccum = (!isWide && !useHalfPartial) ? reinterpret_cast<float *>(scratch + devMetaBytes) : nullptr;
    const size_t accumBytes = isWide ? 0 : AlignUp(
        useHalfPartial ? size_t(capRoutes) * hidden * sizeof(T) : size_t(capacity) * hidden * sizeof(float), 128);
    T *deviceGate = reinterpret_cast<T *>(scratch + devMetaBytes + accumBytes);
    int maxGateRoutes = int(((scratchBytes - devMetaBytes - accumBytes) / (size_t(inter) * sizeof(T))) / kExchangeTileRows * kExchangeTileRows);

    int tileRows = kExchangeTileRows;
#ifdef FASTQ4_ENABLE_NVFP4_TMA_MOE_SM120
    native::ExchangeW4A4 nativeWave{};
    // Keep short page tails on the regular path, where most 128-row tiles would be sparse.
    const bool useNative = wantNative && rows >= 256 && numStageSlots && native::PrepareExchangeW4A4(
        nativeWave, cache.device, hidden, inter, topk, cache.records, cache.slots, l.recordStride,
        l.downOffset, scratch + devMetaBytes, scratchBytes - devMetaBytes, capacity, int(capRoutes));
    if (useNative) {
        maxGateRoutes = nativeWave.capacity;
        tileRows = 128;
        // The wide wave follows the native wave on the same stream. Its gate
        // scratch may overwrite the gathered rows, never the shared token codes.
        deviceGate = reinterpret_cast<T *>(nativeWave.inputCodes);
        if (!table) x.fastRoutes = maxGateRoutes;
    }
#else
    constexpr bool useNative = false;
#endif
    // W4A4 has no CPU routes. Reuse its two idle pinned activation buffers
    // to keep pageable weight uploads from synchronizing the copy stream.
    const auto &pinnedHomes = cache.pageableSource->compact.pinnedHomes;
    const bool stagePageable = useNative && !pinnedHomes.empty() && numStageBufs == 2 &&
        l.downOffset == l.gateBytes && inputFloatBytes / l.recordStride >= 8;
    if (stagePageable)
        slotsPerBuf = std::min(slotsPerBuf, int(inputFloatBytes / l.recordStride));
    // A sequential pass can prefetch into the staging slots during attention.
    // Both reusable banks are consumed first, before enqueuing other misses.
    const bool sequential = useNative && rows >= 2048 && rows == capacity && runSuffix &&
        cache.admissionDone && !x.numa && numStageBufs == 2 && capRoutes >= size_t(tail);
    auto *previousKeys = sequential ? static_cast<int *>(aliasPtr(hostStageOrder)) : nullptr;
    const bool hasNext = sequential && table + 1 < int(group.tableKeys.size());
    auto &ahead = x.ahead;
    if (useNative && !table && !x.nativeReported) {
        x.nativeReported = true;
        std::fprintf(stderr, "[fastq4] Exchange W4A4 SM120, rows=%d routes=%d stage=%dx%d.\n",
                     capacity, maxGateRoutes, numStageBufs, slotsPerBuf);
    }
    const int base = table * experts;
    const auto *tablePtr = cache.pageableSource->compact.deviceTable;
    auto stream = cudaStreamPerThread;
    auto copyStream = x.prefillCopyStream;
    auto d2hStream = x.prefillD2hStream;
    // CPU experts use unquantized activations. Do not let measured latencies decide
    // which routes are quantized in an explicit W4A4 wave. Suffix/decode still split.
    const bool hostCompute = !useNative && NVFP4CpuSplitEnabled() &&
                             q4core::HostNVFP4DecodeSupported(input.dataType);

    if (hostCompute && x.numa && x.prefillNumaWorkers.empty()) {
        x.prefillNumaWorkers = q4core::GetNumasExpertWorkerIds();
        if (x.prefillNumaNodes <= 0) x.prefillNumaNodes = int(x.prefillNumaWorkers.size());
    }

    int ccMajor = 0;
    cudaDeviceGetAttribute(&ccMajor, cudaDevAttrComputeCapabilityMajor, cache.device);
    const bool useTcGemm = ccMajor >= 8 && (hidden % 64) == 0 && (inter % 64) == 0;

    static thread_local std::vector<int> ends, activeRes, activeCold, orderByExpert;
    static thread_local std::vector<uint8_t> isSuffixExpert;
    static thread_local std::vector<q4core::HostNVFP4PrefillTask> cpuTasks;
    ends.resize(experts);
    isSuffixExpert.resize(experts);
    activeRes.reserve(experts);
    activeCold.reserve(experts);
    cpuTasks.reserve(experts * 3);

    using Clock = std::chrono::steady_clock;
    bool suffixExecuted = false;

    for (int first = 0; first < rows; first += capacity) {
        const int n = std::min(capacity, rows - first);
        const int routes = n * topk;
        const bool isLastChunk = (first + n == rows);
        // For FP32 (isWide), output lives directly in outDev (no scratch partial/accum),
        // so the 1-row decode suffix swap & compute can safely overlap with bulk CPU work
        // inside whileRunning right after stageBatches finish on stream!
        const bool overlapSuffix = isWide && isLastChunk && bool(runSuffix);
        const auto *inDev = static_cast<const T *>(input.cudaData) + size_t(first) * hidden;
        auto *outDev = static_cast<T *>(output.cudaData) + size_t(first) * hidden;
        float *accumDev = isWide ? reinterpret_cast<float *>(outDev) : deviceAccum;
        const float *scoresDev = scores + size_t(first) * topk;

        if (first == 0) {
            if (cache.admissionDone) {
                checkCudaErrors("exchange prefill wait admission",
                                cudaStreamWaitEvent(stream, cache.admissionDone, 0));
            }
            BorrowExchangeTail<<<(tail + 127) / 128, 128, 0, stream>>>(
                firstSlot, tail, cache.slotKeys, cache.keyToSlot, cache.mappedKeyToSlot, cache.lastUsed,
                previousKeys);
        }
        checkCudaErrors("exchange prefill input ready", cudaEventRecord(x.prefillInputReady, stream));
        if (devicePartial) {
            checkCudaErrors("exchange prefill zero partial",
                            cudaMemsetAsync(devicePartial, 0, size_t(routes) * hidden * sizeof(T), stream));
        } else {
            checkCudaErrors("exchange prefill zero output",
                            cudaMemsetAsync(accumDev, 0, size_t(n) * hidden * sizeof(float), stream));
        }

        // Separate D2H stream: small metadata (homes+ids+scores) finishes in ~2 us while
        // input D2H (4 MiB) overlaps full-duplex with resWaves & stage H2D on copyStream!
        checkCudaErrors("exchange d2h wait input", cudaStreamWaitEvent(d2hStream, x.prefillInputReady, 0));
        if (first == 0) {
            checkCudaErrors("exchange prefill homes D2H",
                            cudaMemcpyAsync(hostHomes, x.view.homes + base, size_t(experts) * sizeof(int),
                                            cudaMemcpyDeviceToHost, d2hStream));
            if (hasNext)
                checkCudaErrors("exchange next homes", cudaMemcpyAsync(hostResSlots, x.view.homes + base + experts,
                    size_t(experts) * sizeof(int), cudaMemcpyDeviceToHost, d2hStream));
        }
        const int idsCopyCount = routes + (overlapSuffix ? topk : 0);
        checkCudaErrors("exchange prefill ids D2H",
                        cudaMemcpyAsync(hostIds, ids + size_t(first) * topk, size_t(idsCopyCount) * sizeof(int),
                                        cudaMemcpyDeviceToHost, d2hStream));
        if (hostCompute)
            checkCudaErrors("exchange prefill scores D2H",
                            cudaMemcpyAsync(hostScores, scoresDev, size_t(routes) * sizeof(float),
                                            cudaMemcpyDeviceToHost, d2hStream));
        checkCudaErrors("exchange prefill meta done", cudaEventRecord(x.prefillMetaDone, d2hStream));
        if (hostCompute) {
            checkCudaErrors("exchange prefill input D2H",
                            cudaMemcpyAsync(hostInputRaw, inDev, size_t(n) * hidden * sizeof(T),
                                            cudaMemcpyDeviceToHost, d2hStream));
            checkCudaErrors("exchange prefill input done", cudaEventRecord(x.prefillInputDone, d2hStream));
        }

#ifdef FASTQ4_ENABLE_NVFP4_TMA_MOE_SM120
        if (useNative)
            checkCudaErrors("exchange quantize input", native::QuantizeExchangeInput(
                nativeWave, reinterpret_cast<const float *>(inDev), n, stream));
#endif
        checkCudaErrors("exchange prefill meta sync", cudaEventSynchronize(x.prefillMetaDone));
        const auto metaDoneWall = Clock::now();
        const bool protectAhead = sequential && ahead.Consume(table, hostHomes, hostStageOrder,
            firstSlot, numStageSlots, numStageBufs * slotsPerBuf, hostIds + routes, topk);
        ahead.entries.clear();
        if (hasNext)
            ahead.Plan(table + 1, firstSlot, numStageSlots, experts, hostResSlots, pinnedHomes,
                       x.payloads, l, stagePageable ? reinterpret_cast<uint8_t *>(hostInputFloat) : nullptr,
                       inputFloatBytes);

        // Harvest previous layer/chunk GPU timings with 0 us wait (completed before inputReady -> metaDone).
        auto updateEma = [](double &avg, int &samples, double sample) {
            avg = samples == 0 ? sample : 0.7 * avg + 0.3 * sample;
            ++samples;
        };
        float prevResMs = 0.f, prevStageMs = 0.f, prevSuffixMs = 0.f;
        if (x.prefillPendingTiming) {
            if (x.prefillPendingHasRes) {
                checkCudaErrors("exchange prev res time", cudaEventElapsedTime(&prevResMs, x.prefillStart, x.prefillResEnd));
                if (prevResMs > 0.f && x.prefillPendingResUnits > 0.0)
                    updateEma(x.prefillGpuResUnitUs, x.prefillGpuResSamples, double(prevResMs) * 1000.0 / x.prefillPendingResUnits);
            }
            if (x.prefillPendingHasStage) {
                checkCudaErrors("exchange prev stage time", cudaEventElapsedTime(&prevStageMs, x.prefillResEnd, x.prefillEnd));
                if (prevStageMs > 0.f && x.prefillPendingStageUnits > 0.0)
                    updateEma(x.prefillGpuStageUnitUs, x.prefillGpuStageSamples, double(prevStageMs) * 1000.0 / x.prefillPendingStageUnits);
            }
            if (x.prefillPendingHasSuffix) {
                checkCudaErrors("exchange prev suffix time", cudaEventElapsedTime(&prevSuffixMs, x.prefillEnd, x.prefillSuffixEnd));
                if (prevSuffixMs > 0.f)
                    updateEma(x.prefillSuffixUs, x.prefillSuffixSamples, double(prevSuffixMs) * 1000.0);
            }
            x.prefillPendingTiming = false;
        }

        // Build histogram and grouped route order on host (~15 us)
        std::fill_n(hostCounts, experts, 0);
        int activeRoutes = 0;
        for (int r = 0; r < routes; ++r) {
            const int e = hostIds[r];
            if (e < 0) continue;
            if (unsigned(e) >= unsigned(experts))
                throw std::runtime_error("Invalid exchange expert ID");
            ++hostCounts[e];
            ++activeRoutes;
        }
        std::fill_n(isSuffixExpert.data(), experts, uint8_t(0));
        if (overlapSuffix) {
            for (int k = 0; k < topk; ++k) {
                const int e = hostIds[routes + k];
                if (e < 0) continue;
                if (unsigned(e) >= unsigned(experts))
                    throw std::runtime_error("Invalid exchange suffix expert ID");
                isSuffixExpert[e] = 1;
            }
        }
        orderByExpert.resize(routes);
        activeRes.clear();
        activeCold.clear();
        int totalPos = 0, residentRoutes = 0, numResSlots = 0;
        for (int e = 0; e < experts; ++e) {
            ends[e] = totalPos;
            const int c = hostCounts[e];
            if (!c) continue;
            totalPos += c;
            if (hostHomes[e] < 0) {
                activeRes.push_back(e);
                if (~hostHomes[e] < firstSlot) {
                    hostResSlots[numResSlots++] = ~hostHomes[e];
                    residentRoutes += c;
                }
            } else {
                activeCold.push_back(e);
            }
        }
        for (int r = 0; r < routes; ++r) {
            const int e = hostIds[r];
            if (e >= 0) orderByExpert[ends[e]++] = r;
        }

        // Account residency and touch LRU ages for resident hits
        TouchExchangeResidents<<<1, 256, 0, stream>>>(
            mappedResSlots, numResSlots, residentRoutes, activeRoutes, n,
            cache.lastUsed, cache.step, cache.hitCount, cache.totalMissCount);

        // Partition activeCold so any expert referenced by the overlapped decode suffix row
        // stays strictly on the GPU side (CPU never reads a host home that CopyMappedNVFP4Experts may swap).
        auto suffixIt = std::stable_partition(activeCold.begin(), activeCold.end(), [&](int e) {
            return !isSuffixExpert[e];
        });
        const int mCpuElig = int(suffixIt - activeCold.begin());
        const int mCold = int(activeCold.size());
        std::sort(activeCold.begin(), suffixIt, [&](int a, int b) {
            return hostCounts[a] != hostCounts[b] ? hostCounts[a] < hostCounts[b] : a < b;
        });

        // Dynamic measured CPU / GPU partition minimizing max(T_cpu, T_gpu) including suffix overlap!
        constexpr double kCpuWeightRows = 10.0;
        constexpr double kGpuResWeightRows = 2.0;
        constexpr double kGpuStageRouteWeight = 0.01;
        int split = 0;
        if (hostCompute && mCpuElig > 0) {
            if (x.prefillCpuSamples == 0 || (x.prefillGpuStageSamples == 0 && mCold >= 2)) {
                const int initGpu = std::min(mCold - 1, std::max(6, mCold / 5));
                split = std::min(mCpuElig, std::max(1, mCold - initGpu));
            } else {
                const double cpuUnit = x.prefillCpuUnitUs;
                const double resUnit = x.prefillGpuResSamples > 0 ? x.prefillGpuResUnitUs : (cpuUnit * 0.15);
                const double stageUnit = x.prefillGpuStageSamples > 0 ? x.prefillGpuStageUnitUs : 45.0;
                const double tRes = resUnit * (double(activeRes.size()) * kGpuResWeightRows + residentRoutes);
                const double tSuffix = overlapSuffix ? x.prefillSuffixUs : 0.0;
                const int totalColdRoutes = activeRoutes - residentRoutes;
                int prefixRoutes = 0;
                double bestMakespan = 1e30;
                int bestSplit = mCpuElig;
                for (int s = 0; s <= mCpuElig; ++s) {
                    const int cpuE = s;
                    const int gpuE = mCold - s;
                    const int gpuR = totalColdRoutes - prefixRoutes;
                    const double tCpu = cpuE > 0 ? (x.prefillCpuOverheadUs + cpuUnit * (double(cpuE) * kCpuWeightRows + prefixRoutes)) : 0.0;
                    const double tGpu = tRes + tSuffix + (gpuE > 0 ? stageUnit * (double(gpuE) + kGpuStageRouteWeight * gpuR) : 0.0);
                    const double makespan = std::max(tCpu, tGpu);
                    if (makespan < bestMakespan) {
                        bestMakespan = makespan;
                        bestSplit = s;
                    }
                    if (s < mCpuElig) prefixRoutes += hostCounts[activeCold[s]];
                }
                split = bestSplit;
                if (split == 0 && mCpuElig >= 1 && (x.prefillGpuStageSamples % 64) == 63) split = 1;
            }
        }

        // Pack & immediately launch ONLY resident GPU waves (0 PCIe!) before CPU wait
        struct Wave { int tileBegin, tileCount, orderBase; bool wide; };
        struct StageCopyItem { int home, slot; };
        struct StageBatch {
            int bufIdx;
            std::vector<StageCopyItem> copies;
            std::vector<Wave> waves;
        };
        // Keep the final rows at higher precision without a second transformer
        // pass or a second set of expert uploads. Routes are in token order.
        // The previous chunk also ended with a high-precision decode row.
        // Retain that row and the page tail. runSuffix owns the very last row.
        const int wideRoutes = useNative && overlapSuffix && x.wideTail > 1 && n >= x.wideTail
            ? x.wideTail * topk : 0;
        int gpuOrderCount = 0, gpuTileCount = 0;
        auto packWaves = [&](std::vector<Wave> &waves, const int *ids, int count, int firstTarget) {
            for (int wide = 0; wide < (wideRoutes ? 2 : 1); ++wide) {
                int begin = gpuTileCount, baseOrder = gpuOrderCount;
                auto flush = [&]() {
                    if (begin < gpuTileCount) waves.push_back({begin, gpuTileCount - begin, baseOrder, wide != 0});
                    begin = gpuTileCount;
                    baseOrder = gpuOrderCount;
                };
                const int tile = wide ? kExchangeTileRows : tileRows;
                // Each gathered FP4 row holds 1024 bytes. A wide gate row needs 2048.
                const int limit = wide ? maxGateRoutes / 2 : maxGateRoutes;
                for (int i = 0; i < count; ++i) {
                    const int e = ids[i], home = hostHomes[e];
                    const int slot = firstTarget < 0 ? ~home : firstTarget + i;
                    int lo = ends[e] - hostCounts[e], hi = ends[e];
                    if (wideRoutes && orderByExpert[hi - 1] >= routes - wideRoutes) {
                        int mid = hi;
                        while (mid > lo && orderByExpert[mid - 1] >= routes - wideRoutes) --mid;
                        if (wide) lo = mid;
                        else hi = mid;
                    } else if (wide) continue;
                    for (int off = lo; off < hi; off += limit) {
                        const int chunk = std::min(limit, hi - off);
                        if (gpuOrderCount - baseOrder + chunk > limit) flush();
                        const int dst = gpuOrderCount;
                        std::memcpy(hostOrder + dst, orderByExpert.data() + off, size_t(chunk) * sizeof(int));
                        gpuOrderCount += chunk;
                        for (int t = 0; t < chunk; t += tile)
                            hostTiles[gpuTileCount++] = ExchangeTile{e, slot, dst + t, dst + std::min(t + tile, chunk)};
                    }
                }
                flush();
            }
        };
        std::vector<Wave> resWaves;
        std::sort(activeRes.begin(), activeRes.end(), [&](int a, int b) {
            return hostCounts[a] > hostCounts[b];
        });
        size_t releaseAfter = 0;
        int early = 0;
        if (protectAhead && mCold > split) {
            auto cut = std::partition(activeRes.begin(), activeRes.end(), [&](int e) {
                const int slot = ~hostHomes[e] - firstSlot;
                return slot >= 0 && slot < numStageBufs * slotsPerBuf;
            });
            early = int(cut - activeRes.begin());
            packWaves(resWaves, activeRes.data(), early, -1);
            releaseAfter = resWaves.size();
        }
        if (early < int(activeRes.size()))
            packWaves(resWaves, activeRes.data() + early, int(activeRes.size()) - early, -1);
        const int resOrderCount = gpuOrderCount, resTileCount = gpuTileCount;

        auto launchWave = [&](const Wave &w) {
#ifdef FASTQ4_ENABLE_NVFP4_TMA_MOE_SM120
            if (useNative && !w.wide) {
                const int count = hostTiles[w.tileBegin + w.tileCount - 1].end - w.orderBase;
                checkCudaErrors("exchange W4A4 wave", native::RunExchangeW4A4(nativeWave,
                    deviceTiles + w.tileBegin, w.tileCount, deviceOrder, w.orderBase, count,
                    scoresDev, tablePtr[base].scale, sizeof(*tablePtr), accumDev, stream));
                return;
            }
#endif
            if (useTcGemm) {
                ExchangePrefillGemmTC<T, true, isWide, false><<<dim3(inter / 32, w.tileCount), 128, 0, stream>>>(
                    inDev, deviceGate, nullptr, nullptr, nullptr, deviceOrder, deviceTiles + w.tileBegin, w.orderBase,
                    tablePtr, base, cache.records, l.recordStride, l.downOffset, l.scalesOffset, topk, hidden, inter);
                ExchangePrefillGemmTC<T, false, isWide, false><<<dim3(hidden / 64, w.tileCount), 128, 0, stream>>>(
                    deviceGate, nullptr, devicePartial, accumDev, scoresDev, deviceOrder, deviceTiles + w.tileBegin, w.orderBase,
                    tablePtr, base, cache.records, l.recordStride, l.downOffset, l.scalesOffset, topk, hidden, inter);
            } else {
                ExchangePrefillGemm<T, true><<<dim3(inter / kExchangeGateN, w.tileCount), 128, 0, stream>>>(
                    inDev, deviceGate, nullptr, nullptr, nullptr, deviceOrder, deviceTiles + w.tileBegin, w.orderBase,
                    tablePtr, base, cache.records, l.recordStride, l.downOffset, topk, hidden, inter);
                ExchangePrefillGemm<T, false><<<dim3(hidden / kExchangeDownN, w.tileCount), 128, 0, stream>>>(
                    deviceGate, nullptr, devicePartial, accumDev, scoresDev, deviceOrder, deviceTiles + w.tileBegin, w.orderBase,
                    tablePtr, base, cache.records, l.recordStride, l.downOffset, topk, hidden, inter);
            }
        };

        if (resOrderCount > 0) {
            checkCudaErrors("exchange res order H2D",
                            cudaMemcpyAsync(deviceOrder, hostOrder, size_t(resOrderCount) * sizeof(int),
                                            cudaMemcpyHostToDevice, stream));
            checkCudaErrors("exchange res tiles H2D",
                            cudaMemcpyAsync(deviceTiles, hostTiles, size_t(resTileCount) * sizeof(ExchangeTile),
                                            cudaMemcpyHostToDevice, stream));
        }
        checkCudaErrors("exchange prefill start event", cudaEventRecord(x.prefillStart, stream));
        for (size_t i = 0; i < resWaves.size(); ++i) {
            launchWave(resWaves[i]);
            if (i + 1 == releaseAfter) {
                checkCudaErrors("exchange release banks", cudaEventRecord(x.prefillComputeDone[0], stream));
                checkCudaErrors("exchange reuse banks", cudaStreamWaitEvent(copyStream, x.prefillComputeDone[0], 0));
            }
        }
        checkCudaErrors("exchange prefill res end", cudaEventRecord(x.prefillResEnd, stream));

        // The staging tags have been consumed. Reuse this pinned scratch for the
        // suffix route list without making any borrowed slot a cache owner.
        int *suffixSlots = sequential ? hostStageOrder : nullptr;
        if (suffixSlots) {
            for (int k = 0; k < topk; ++k) {
                const int e = hostIds[routes + k];
                suffixSlots[k] = e < 0 ? -1 : ~hostHomes[e];
            }
        }
        const int numColdGpu = mCold - split;
        int coldGpuRoutes = 0;

        // Defer cold GPU stage batch building, H2D staging, and overlapped decode suffix into whileRunning
        // so 64 CPU threads launch immediately upon inputDone while resWaves runs on GPU!
        auto launchStageAndSuffix = [&]() {
            if (numColdGpu > 0) {
                std::sort(activeCold.begin() + split, activeCold.end(), [&](int a, int b) {
                    if (suffixSlots && numColdGpu > numStageBufs * slotsPerBuf && isSuffixExpert[a] != isSuffixExpert[b])
                        return isSuffixExpert[a] < isSuffixExpert[b];
                    return hostCounts[a] != hostCounts[b] ? hostCounts[a] > hostCounts[b] : a < b;
                });
                const int perBatch = numStageSlots > 0 ? slotsPerBuf : numColdGpu;
                const int numBatches = (numColdGpu + perBatch - 1) / perBatch;
                std::vector<StageBatch> stageBatches;
                stageBatches.reserve(numBatches);
                int curIdx = split;
                for (int b = 0; b < numBatches; ++b) {
                    StageBatch sb;
                    sb.bufIdx = numStageSlots > 0 ? (b % numStageBufs) : -1;
                    const int count = std::min(perBatch, mCold - curIdx);
                    const int target = numStageSlots ? firstSlot + sb.bufIdx * slotsPerBuf : -1;
                    packWaves(sb.waves, activeCold.data() + curIdx, count, target);
                    for (int j = 0; j < count; ++j) {
                        const int e = activeCold[curIdx++];
                        coldGpuRoutes += hostCounts[e];
                        if (target >= 0) sb.copies.push_back({hostHomes[e], target + j});
                        if (suffixSlots) {
                            for (int k = 0; k < topk; ++k) {
                                if (suffixSlots[k] == target + j) suffixSlots[k] = -1;
                                if (hostIds[routes + k] == e) suffixSlots[k] = target + j;
                            }
                        }
                    }
                    stageBatches.push_back(std::move(sb));
                }

                checkCudaErrors("exchange stage wait tail", cudaStreamWaitEvent(copyStream, x.prefillInputReady, 0));
                if (gpuOrderCount > resOrderCount) {
                    cudaStream_t metaStream = numStageSlots > 0 ? copyStream : stream;
                    checkCudaErrors("exchange stage order H2D",
                                    cudaMemcpyAsync(deviceOrder + resOrderCount, hostOrder + resOrderCount,
                                                    size_t(gpuOrderCount - resOrderCount) * sizeof(int),
                                                    cudaMemcpyHostToDevice, metaStream));
                    checkCudaErrors("exchange stage tiles H2D",
                                    cudaMemcpyAsync(deviceTiles + resTileCount, hostTiles + resTileCount,
                                                    size_t(gpuTileCount - resTileCount) * sizeof(ExchangeTile),
                                                    cudaMemcpyHostToDevice, metaStream));
                }
                for (int b = 0; b < int(stageBatches.size()); ++b) {
                    const auto &sb = stageBatches[b];
                    if (numStageSlots > 0) {
                        const int buf = sb.bufIdx;
                        if (b >= numStageBufs) {
                            checkCudaErrors("exchange stage reuse wait",
                                            cudaStreamWaitEvent(copyStream, x.prefillComputeDone[buf], 0));
                        }
                        ExchangeBatchEdgePatches batchEdges{};
                        auto enqueueAlignedH2D = [&](uint8_t *dst, const uint8_t *src, size_t bytes) {
                            const size_t rem = size_t(reinterpret_cast<uintptr_t>(src) & 127u);
                            if (rem == 0u || (bytes & 127u) != 0u || bytes < 4096u || bytes > UINT32_MAX ||
                                batchEdges.count >= ExchangeBatchEdgePatches::kMax) {
                                checkCudaErrors("exchange stage H2D",
                                                cache.pageableSource->compact.CopyToDeviceAsync(dst, src, bytes, copyStream));
                                return;
                            }
                            // PCIe Gen5 H2D DMA reaches ~52.6 GB/s only when host src & len are 128B aligned
                            // (vs ~39.5 GB/s when 16B misaligned). Keep copyStream 100% pure DMA and patch
                            // the exact 128B (lead + tail) via inline kernel params on stream right after stageReady!
                            const size_t lead = 128u - rem;
                            const size_t body = bytes - 128u;
                            const size_t tailOff = lead + body;
                            const size_t tailLen = rem;
                            const int idx = batchEdges.count++;
                            batchEdges.dst[idx] = dst;
                            batchEdges.tailOff[idx] = uint32_t(tailOff);
                            batchEdges.lead[idx] = uint8_t(lead);
                            batchEdges.tail[idx] = uint8_t(tailLen);
                            std::memcpy(batchEdges.data[idx], src, lead);
                            std::memcpy(batchEdges.data[idx] + lead, src + tailOff, tailLen);
                            checkCudaErrors("exchange stage body H2D",
                                            cache.pageableSource->compact.CopyToDeviceAsync(dst + lead, src + lead, body, copyStream));
                        };
                        for (const auto &cp : sb.copies) {
                            if (stagePageable && !pinnedHomes[cp.home]) continue;
                            uint8_t *dst = cache.records + size_t(cp.slot) * l.recordStride;
                            const uint8_t *srcGate = x.payloads[2 * size_t(cp.home)].get();
                            const uint8_t *srcDown = x.payloads[2 * size_t(cp.home) + 1].get();
                            enqueueAlignedH2D(dst, srcGate, l.gateBytes);
                            enqueueAlignedH2D(dst + l.downOffset, srcDown, l.downBytes);
                        }
                        if (stagePageable) {
                            auto *host = reinterpret_cast<uint8_t *>(buf ? hostOutput : hostInputFloat);
                            // The stream wait protects the device slots. Before the CPU
                            // overwrites a bank, its previous DMA must also be finished.
                            bool reuse = b >= numStageBufs;
                            for (const auto &cp : sb.copies) {
                                if (pinnedHomes[cp.home]) continue;
                                if (reuse) {
                                    checkCudaErrors("exchange host bank", cudaEventSynchronize(x.prefillStageReady[buf]));
                                    reuse = false;
                                }
                                std::memcpy(host, x.payloads[2 * size_t(cp.home)].get(), l.gateBytes);
                                std::memcpy(host + l.downOffset, x.payloads[2 * size_t(cp.home) + 1].get(), l.downBytes);
                                auto *dst = cache.records + size_t(cp.slot) * l.recordStride;
                                checkCudaErrors("exchange pinned upload", cudaMemcpyAsync(dst, host,
                                    l.gateBytes + l.downBytes, cudaMemcpyHostToDevice, copyStream));
                                host += l.recordStride;
                            }
                        }
                        checkCudaErrors("exchange stage ready", cudaEventRecord(x.prefillStageReady[buf], copyStream));
                        checkCudaErrors("exchange compute wait stage",
                                        cudaStreamWaitEvent(stream, x.prefillStageReady[buf], 0));
                        if (batchEdges.count > 0) {
                            PatchExchangeStageEdges<<<batchEdges.count, 128, 0, stream>>>(batchEdges);
                            checkCudaErrors("exchange stage patch edges", cudaGetLastError());
                        }
                    }
                    for (const auto &w : sb.waves) launchWave(w);
                    if (numStageSlots > 0) {
                        checkCudaErrors("exchange stage compute done",
                                        cudaEventRecord(x.prefillComputeDone[sb.bufIdx], stream));
                    }
                }
            }
            checkCudaErrors("exchange prefill end event", cudaEventRecord(x.prefillEnd, stream));
            if (overlapSuffix) {
                // Safe: resWaves & stageBatches have completed on stream, output[rows] is disjoint
                // from bulk output[0..rows-1], and CPU never reads any host home of suffix experts!
                // All waves are ordered before this row. Use the regular, wide
                // single-row kernels if every route still has a live GPU copy.
                if (suffixSlots && std::all_of(suffixSlots, suffixSlots + topk,
                                               [&](int slot) { return slot >= 0 && slot < scratchSlot; })) {
                    BindExchangeSuffix<<<1, 32, 0, stream>>>(previousKeys, cache.routeSlots,
                        ids + size_t(rows) * topk, tablePtr + base, cache.records,
                        l.recordStride, l.scalesOffset, firstSlot, topk);
                    checkCudaErrors("exchange suffix slots", cudaGetLastError());
                    const size_t offset = size_t(rows) * hidden * sizeof(T);
                    q4core::Data inRow, outRow, gate(q4core::FLOAT32, {topk, inter}, q4core::CUDA, deviceGate);
                    inRow.FakeFrom(input, offset);
                    outRow.FakeFrom(output, offset);
                    if (!LaunchNVFP4Cache<float>(inRow, gate, outRow, l, cache, scores + size_t(rows) * topk, topk))
                        throw std::runtime_error("Exchange suffix compute failed");
                } else {
                    runSuffix();
                }
                suffixExecuted = true;
                checkCudaErrors("exchange prefill suffix end", cudaEventRecord(x.prefillSuffixEnd, stream));
                UploadNextExchangeTable(x, cache, l);
            }
        };

        // Group host routes by expert while the GPU executes its resident routes.
        int cpuRoutes = 0;
        double cpuElapsedUs = 0.0, cpuOverheadSampleUs = 0.0;
        if (split > 0) {
            cpuTasks.clear();
            const int nodes = x.prefillNumaNodes > 0 ? x.prefillNumaNodes : 1;
            for (int idx = 0; idx < split; ++idx) {
                const int e = activeCold[idx];
                const int c = hostCounts[e], srcBegin = ends[e] - c;
                const int home = hostHomes[e];
                cpuRoutes += c;
                const size_t wi = 2 * (size_t(base) + e), pi = 2 * size_t(home);
                for (int off = 0; off < c; off += 9) {
                    const int cnt = std::min(9, c - off);
                    cpuTasks.push_back({
                        x.tensors[wi], x.tensors[wi + 1],
                        x.payloads[pi].get(), x.payloads[pi + 1].get(),
                        orderByExpert.data() + srcBegin + off, cnt,
                        x.numa ? (home % nodes) : 0
                    });
                }
            }
            checkCudaErrors("exchange wait input D2H", cudaEventSynchronize(x.prefillInputDone));
            if constexpr (!isWide) {
                q4core::HostNVFP4HalfToFloat(reinterpret_cast<const uint16_t *>(hostInputRaw),
                                              hostInputFloat, size_t(n) * hidden);
            }
            std::unique_lock<std::mutex> cpuPoolLock(HostMoePoolMutex(), std::try_to_lock);
            bool stageLaunched = false;
            if (!cpuPoolLock.owns_lock()) {
                launchStageAndSuffix();
                stageLaunched = true;
                cpuPoolLock.lock();
            }
            const auto cpuStart = Clock::now();
            cpuOverheadSampleUs = std::chrono::duration<double, std::micro>(cpuStart - metaDoneWall).count();
            q4core::HostNVFP4PrefillGrouped(
                cpuTasks, hostInputFloat, hostScores, hostOutput,
                n, topk, hidden, inter, input.dataType,
                x.numa ? x.prefillNumaWorkers : std::vector<std::vector<int>>{},
                stageLaunched ? std::function<void()>{} : std::function<void()>(launchStageAndSuffix));
            const auto cpuEnd = Clock::now();
            cpuElapsedUs = std::chrono::duration<double, std::micro>(cpuEnd - cpuStart).count();
        } else {
            launchStageAndSuffix();
            if (hostCompute) {
                checkCudaErrors("exchange stream wait input D2H", cudaStreamWaitEvent(stream, x.prefillInputDone, 0));
            }
        }

        // Merge the host contribution on the compute stream.
        if (devicePartial) {
            ReduceHalfExchangeRows<T><<<dim3((hidden + 255) / 256, n), 256, 0, stream>>>(
                devicePartial, mappedCpuOut, scoresDev, outDev, topk, hidden, split > 0);
            checkCudaErrors("exchange prefill reduce half", cudaGetLastError());
        } else if (split > 0 || !isWide) {
            AddExchangeCpuOutput<T><<<dim3((hidden + 255) / 256, n), 256, 0, stream>>>(
                accumDev, mappedCpuOut, outDev, hidden, split > 0);
            checkCudaErrors("exchange prefill merge CPU", cudaGetLastError());
        }

        // Read GPU timings after the next metadata transfer completes.
        if (split > 0 && cpuElapsedUs > 0.0) {
            const double units = double(split) * kCpuWeightRows + cpuRoutes;
            updateEma(x.prefillCpuUnitUs, x.prefillCpuSamples, cpuElapsedUs / units);
            x.prefillCpuOverheadUs = 0.7 * x.prefillCpuOverheadUs + 0.3 * std::min(cpuOverheadSampleUs, 400.0);
        }
        x.prefillPendingTiming = true;
        x.prefillPendingHasRes = !activeRes.empty();
        x.prefillPendingHasStage = numColdGpu > 0;
        x.prefillPendingHasSuffix = overlapSuffix;
        x.prefillPendingResUnits = double(activeRes.size()) * kGpuResWeightRows + residentRoutes;
        x.prefillPendingStageUnits = double(numColdGpu) + kGpuStageRouteWeight * coldGpuRoutes;

    }
    if (suffixExecuted) cache.frequencyResidencyDirty = true;
    return suffixExecuted ? (rows + 1) : rows;
}

int RunExchangePrefill(OffloadGroup &group, DeviceCache &cache, int table, const q4core::Data &input,
                       const int *ids, const float *scores, q4core::Data &output, int rows,
                       const std::function<void()> &runSuffix = {}) {
    if (input.dataType == q4core::FLOAT32)
        return RunTypedExchangePrefill<float>(group, cache, table, input, ids, scores, output, rows, runSuffix);
    if (input.dataType == q4core::FLOAT16)
        return RunTypedExchangePrefill<half>(group, cache, table, input, ids, scores, output, rows, runSuffix);
    return 0;
}
} // namespace

bool q4core::MoeExchangeTailScope::Enable(Data *const *weights, int count, int tail) {
    if (rows || tail < 2 || tail > 128) return false;
    auto *group = FindGroup(weights, count);
    if (!group || !group->exchange || !group->exchange->active) return false;
    auto &x = *group->exchange;
    // The recursive bulk forward can join its caller's scope. Only the
    // outermost owner clears the request when the final row finishes.
    if (x.wideTail) return x.wideTail == tail;
    if (x.fastRoutes < tail * x.topk * 2) return false;
    rows = &x.wideTail;
    *rows = tail;
    return true;
}
