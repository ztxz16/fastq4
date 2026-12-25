#pragma once

using flrt::moe::ExchangeView;
using flrt::moe::CommitExpertExchange;
using NVFP4PromptTable = flrt::moe::NVFP4PromptTable<kMaxTopK>;
using flrt::moe::RecordNVFP4Prompt;
using flrt::moe::SeedNVFP4Reuse;

bool HostExchangeProjectionSupported(const q4core::Data &weight) {
    using namespace q4core;
    return weight.dataType == FLOAT16 || weight.dataType == FP8_E4M3 ||
           (weight.dataType == DATA_GGUF_FORMAT && ggml_type_to_float(static_cast<ggml_type>(weight.ggmlType)));
}

#include "moe-exchange-lookahead.cuh"

struct ExpertExchange {
    int device, topk, limit;
    bool numa, seeded = false, active = false, discard = false, nativeReported = false;
    q4core::MoeExchangePlan plan;
    q4core::MoeExchangeLoad *load = nullptr; // valid only until Seed commits
    ExchangeView view;
    q4core::NVFP4Reuse *history = nullptr;
    NVFP4PromptTable *prompt = nullptr;
    unsigned long long *step = nullptr;
    std::vector<q4core::Data *> tensors;
    std::vector<const q4core::Data *> managed;
    q4core::cuda::MappedHostBuffer prefillHost;
    size_t prefillBytes = 0;
    bool prefillChecked = false;
    int prefillArch = 0;
    double prefillCpuUnitUs = 0, prefillGpuResUnitUs = 0, prefillGpuStageUnitUs = 0;
    double prefillCpuOverheadUs = 75.0, prefillSuffixUs = 190.0;
    int prefillCpuSamples = 0, prefillGpuResSamples = 0, prefillGpuStageSamples = 0, prefillSuffixSamples = 0;
    bool prefillPendingTiming = false;
    bool prefillPendingHasRes = false, prefillPendingHasStage = false, prefillPendingHasSuffix = false;
    double prefillPendingResUnits = 0.0, prefillPendingStageUnits = 0.0;
    int prefillNumaNodes = 0;
    std::vector<std::vector<int>> prefillNumaWorkers;
    cudaStream_t prefillCopyStream = nullptr, prefillD2hStream = nullptr;
    cudaEvent_t prefillStart = nullptr, prefillEnd = nullptr, prefillSuffixEnd = nullptr;
    cudaEvent_t prefillInputReady = nullptr, prefillMetaDone = nullptr, prefillInputDone = nullptr;
    cudaEvent_t prefillResEnd = nullptr;
    cudaEvent_t prefillStageReady[4]{}, prefillComputeDone[4]{};
    int wideTail = 0, fastRoutes = 0;
    ExchangeLookahead ahead;
#ifdef _WIN32
    std::shared_ptr<q4core::ExchangeHostStore> store;
    struct ReleasePayload {
        bool mapped = false;
        void operator()(uint8_t *p) const { if (!mapped) delete[] p; }
    };
    std::vector<std::unique_ptr<uint8_t[], ReleasePayload>> payloads;
#else
    std::vector<std::unique_ptr<uint8_t[]>> payloads;
#endif
    std::vector<q4core::Data> prefillViews;
    std::vector<q4core::Data *> prefillWeights;
    std::vector<int> prefillHomes;
    struct CanonicalCost { double cpu = 0, gpu = 0; };
    CanonicalCost bulkCost, verifyCost;

    ExpertExchange(int d, int k, int n, bool placement)
        : device(d), topk(k), limit(n), numa(placement) {}
    ~ExpertExchange() {
        int prev = -1;
        cudaGetDevice(&prev);
        if (device >= 0) cudaSetDevice(device);
        if (prefillPendingTiming || prefillCopyStream || prefillD2hStream) {
            cudaStreamSynchronize(cudaStreamPerThread);
            prefillPendingTiming = false;
        }
        if (prefillCopyStream) {
            cudaStreamSynchronize(prefillCopyStream);
            cudaStreamDestroy(prefillCopyStream);
        }
        if (prefillD2hStream) {
            cudaStreamSynchronize(prefillD2hStream);
            cudaStreamDestroy(prefillD2hStream);
        }
        for (int i = 0; i < 4; ++i) {
            if (prefillStageReady[i]) cudaEventDestroy(prefillStageReady[i]);
            if (prefillComputeDone[i]) cudaEventDestroy(prefillComputeDone[i]);
        }
        if (prefillResEnd) cudaEventDestroy(prefillResEnd);
        if (prefillInputReady) cudaEventDestroy(prefillInputReady);
        if (prefillMetaDone) cudaEventDestroy(prefillMetaDone);
        if (prefillInputDone) cudaEventDestroy(prefillInputDone);
        if (prefillStart) cudaEventDestroy(prefillStart);
        if (prefillEnd) cudaEventDestroy(prefillEnd);
        if (prefillSuffixEnd) cudaEventDestroy(prefillSuffixEnd);
        if (history) cudaFree(history);
        if (view.homes) cudaFree(view.homes);
        if (view.owners) cudaFree(view.owners);
        if (prev >= 0) cudaSetDevice(prev);
    }

    void ObservePrompt(int table, const int32_t *ids, int rows, int experts, int layers, bool borrowed = false) const {
        RecordNVFP4Prompt<<<1, 256, 0, cudaStreamPerThread>>>(prompt + table, step, ids, rows, topk, borrowed);
        checkCudaErrors("NVFP4 prompt routes", cudaGetLastError());
        if (table + 1 != layers) return;
        const dim3 grid(layers, (experts + 255) / 256);
        SeedNVFP4Reuse<<<grid, 256, 0, cudaStreamPerThread>>>(prompt, history, layers, experts, topk);
        checkCudaErrors("NVFP4 prompt history", cudaGetLastError());
    }

    bool Plan(const OffloadGroup &group, DeviceCache &cache) {
        if (cache.slotOffsets ||
            !plan.Init(int(group.tableKeys.size()), group.layout.experts, cache.slots, topk, limit))
            return false;
        view.exclusive = int(plan.owners.size());
        if (load && (load->plan.homes != plan.homes || load->plan.owners != plan.owners)) return false;
        payloads.resize(tensors.size());
        if (numa) {
            const int nodes = q4core::GetNumasMoeShardCount();
            prefillNumaNodes = nodes;
            for (size_t i = 0; i < tensors.size(); ++i) {
                const int home = plan.homes[i/2];
                if (home >= 0 && !q4core::PlaceMoeExchangePages(
                        tensors[i]->cpuData, tensors[i]->GetBytes(),
                        nodes > 0 ? home % nodes : -1)) return false;
            }
        }
        return true;
    }

    // Free the verified GPU seeds BEFORE asking the OS for its pinning budget.
    // Until every copy is complete Data still owns the full source. Afterwards
    // Restore can recover the seeds if even one remaining mapping fails.
    bool Seed(const OffloadGroup &group, DeviceCache &cache) {
        const auto &l = group.layout;
        const size_t keyBytes = plan.homes.size() * sizeof(int32_t);
        const size_t slotBytes = plan.owners.size() * sizeof(int32_t);
        std::vector<int32_t> slots(plan.homes.size(), -1);
        if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
            cudaMalloc(&view.homes, keyBytes) != cudaSuccess ||
            cudaMalloc(&view.owners, slotBytes + sizeof(unsigned)) != cudaSuccess ||
            cudaMemset(view.Arrivals(), 0, sizeof(unsigned)) != cudaSuccess) return false;
        InitHistory(group, cache);
        for (int slot = 0; slot < view.exclusive; ++slot) {
            int key = plan.owners[slot];
            auto *dst = cache.records + size_t(slot) * l.recordStride;
            const auto &gate = *tensors[2 * key], &down = *tensors[2 * key + 1];

            if ((gate.cpuData && cudaMemcpy(dst, gate.cpuData, l.gateBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                (down.cpuData && cudaMemcpy(dst + l.downOffset, down.cpuData, l.downBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                (l.gateScaleBytes && cudaMemcpy(dst + l.scalesOffset, gate.scales.data(), l.gateScaleBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                (l.downScaleBytes && cudaMemcpy(dst + l.scalesOffset + l.gateScaleBytes, down.scales.data(), l.downScaleBytes, cudaMemcpyHostToDevice) != cudaSuccess))
                return false;
            slots[key] = slot;
        }
        if (cudaMemcpy(view.homes, plan.homes.data(), keyBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(view.owners, plan.owners.data(), slotBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(cache.slotKeys, plan.owners.data(), slotBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(cache.keyToSlot, slots.data(), keyBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return false;
        if (cache.hostKeyToSlot) std::copy(slots.begin(), slots.end(), cache.hostKeyToSlot);
        if (load) {
            cache.borrowedRecords = false;
            load->records = nullptr;
            load->offsets.clear();
            load->disabled = true;
            load = nullptr;
        }
        for (int key : plan.owners) {
            for (int part : {0, 1}) {
                auto *w = tensors[2 * size_t(key) + part];
                delete[] w->cpuData;
                w->cpuData = nullptr;
            }
        }
#ifdef __GLIBC__
        // Large GGUF matrices may be allocated in separate heap arenas.
        // Return freed seed pages before sizing the remaining CPU mappings.
        if (l.weightType == q4core::DATA_GGUF_FORMAT && view.exclusive) malloc_trim(0);
#endif
        seeded = true;
        return true;
    }

    void InitHistory(const OffloadGroup &group, const DeviceCache &cache) {
        // Prefill may precede graph construction. Keep this optional state
        // with the exchange so captured and eager calls see the same history.
        if (topk > 1 && cache.slots >= 2 * topk && NVFP4CpuSplitEnabled()) {
            const size_t bytes = group.totalRecords * sizeof(*history) + group.tableKeys.size() * sizeof(*prompt);
            if (cudaMalloc(&history, bytes) == cudaSuccess &&
                cudaMemsetAsync(history, 0, bytes, cudaStreamPerThread) == cudaSuccess) {
                prompt = reinterpret_cast<NVFP4PromptTable *>(history + group.totalRecords);
                step = cache.step;
            } else {
                cudaGetLastError();
                if (history) cudaFree(history);
                history = nullptr;
            }
        }
    }

    void Publish(const OffloadGroup &group, const DeviceCache &cache) {
        const auto &l = group.layout;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (plan.homes[i/2] < 0) continue;
#ifdef _WIN32
            payloads[i].get_deleter().mapped = store && store->parts.count(tensors[i]);
#endif
            payloads[i].reset(tensors[i]->cpuData);
            tensors[i]->cpuData = nullptr;
        }
        active = true;
        std::fprintf(stderr, "[fastq4] Expert exchange cuda:%d: %d exclusive, %d replaceable, "
            "%zu %s homes, released %.2f MiB of host payload.\n", device, view.exclusive,
            cache.slots - view.exclusive, plan.homes.size() - view.exclusive,
            numa ? "NUMA" : "CPU", double(view.exclusive) * (l.gateBytes + l.downBytes) / (1u << 20));
    }

    // Explicit cache release can be followed by CPU reuse. Model destruction
    // instead drops the pool without allocating the missing host payloads.
    void Restore(const OffloadGroup &group, const DeviceCache &cache) {
        if (!seeded || discard) return;
        if (prefillPendingTiming) {
            cudaStreamSynchronize(cudaStreamPerThread);
            prefillPendingTiming = false;
        }
        if (cache.admissionDone) {
            checkCudaErrors("expert exchange admission sync", cudaEventSynchronize(cache.admissionDone));
        }
        std::vector<int32_t> homes(plan.homes.size()), owners(plan.owners.size());
        checkCudaErrors("expert exchange homes", cudaMemcpy(homes.data(), view.homes,
            homes.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        checkCudaErrors("expert exchange owners", cudaMemcpy(owners.data(), view.owners,
            owners.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (!plan.Valid(homes, owners)) throw std::runtime_error("Invalid expert exchange ownership");
        std::vector<std::unique_ptr<uint8_t[]>> restored(tensors.size());
        const auto &l = group.layout;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const int home = homes[i/2];
            auto *w = tensors[i];
            if (home >= 0) {
#ifdef _WIN32
                if (active && store) {
                    const auto &src = payloads[2 * size_t(home) + i%2];
                    if (src.get_deleter().mapped) {
                        restored[i].reset(new uint8_t[w->expansionBytes]);
                        std::memcpy(restored[i].get(), src.get(), w->GetBytes());
                    }
                }
#endif
                continue;
            }
            restored[i].reset(new uint8_t[std::max<uint64_t>(w->expansionBytes, w->GetBytes())]);
            auto *src = cache.records + size_t(~home) * l.recordStride + (i % 2 ? l.downOffset : 0);
            checkCudaErrors("restore GPU-only expert", cudaMemcpy(restored[i].get(), src,
                w->GetBytes(), cudaMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            int home = homes[i/2];
            if (restored[i]) tensors[i]->cpuData = restored[i].release();
            else if (active) tensors[i]->cpuData = payloads[2 * size_t(home) + i%2].release();
        }
        seeded = active = false;
    }

};
