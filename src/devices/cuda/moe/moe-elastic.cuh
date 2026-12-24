#include "core/pages.h"
#include "core/weights.h"
#include "devices/cuda/nvfp4-tma-moe-sm120.h"

// A KV pool is backed in full. Its low page IDs have a second mapping at
// the end of the expert allocation. KV takes pages from high IDs downwards.
// Interleave equal-size blocks across layers so one growing layer revokes
// one round, not the entire cache. Ownership changes only at a stream fence.
namespace {
using ExpertStorage = q4core::cuda::MoeCacheStorage;

struct ElasticExpertCache {
    OffloadGroup &group;
    DeviceCache &cache;
    flrt::moe::PageLoans loans;
    std::vector<uint8_t> occupancy;
    std::vector<int> nextSlot;
    std::vector<q4core::MoeFrequencyPolicy::Admission> transfers;
    void PrepareScratch(int slots) {
        occupancy.resize(slots);
        nextSlot.resize(slots);
        transfers.reserve(slots);
    }
    ElasticExpertCache(OffloadGroup &group, DeviceCache &cache)
        : group(group), cache(cache), loans(cache.recordBytes) {}

    // The model's CPU tensors stay untouched. Only the complete-cache
    // view may use a resident backend's in-place layout.
    using Table = std::vector<q4core::Data *>;
    uint64_t generation = 0;
    std::vector<Table> tables;
    std::vector<std::unique_ptr<q4core::Data>> views;
    std::vector<ggml_tensor> descriptors;
    bool complete = false;

    bool SupportsResidentView() const {
        const auto &layout = group.layout;
        const int owned = cache.OwnedExperts(layout.experts);
        if (group.tensorParallelRequested || !group.expertDevices.empty() ||
            layout.deepSeekV41 || layout.glm5 || layout.swigluLimit != 0 ||
            !owned || size_t(cache.LiveCount()) < group.tableKeys.size() * owned) return false;
        // Borrowed NVFP4 records have no dense Linear fallback. Unsupported
        // shapes may still borrow KV pages for the ordinary hybrid cache.
        if (layout.weightType == q4core::NVFP4_BLOCK_16_E4M3)
            return layout.gateBlockK == 1 && layout.downBlockK == 1 &&
                layout.gateBlockM == 16 && layout.downBlockM == 16 &&
                q4core::cuda::nvfp4_tma_moe::SupportsResident(cache.device, layout.hidden, layout.inter, owned);
        return layout.weightType == q4core::DATA_GGUF_FORMAT ||
               layout.weightType == q4core::FP8_E4M3_BLOCK_128 ||
               layout.weightType == q4core::FP8_E4M3;
    }

    ~ElasticExpertCache() { ClearViews(); }

    void ClearViews() {
        generation = 0;
        for (auto &table : tables) {
            if (table.size() <= 2 || !table[2]) continue;
            const auto type = table[2]->dataType;
            if (type == q4core::FP8_E4M3 || type == q4core::FP8_E4M3_BLOCK_128 || type == q4core::FP8_E4M3_MARLIN)
                q4core::ReleaseCudaIndexedMoeWeights(table.data());
        }
        tables.clear();
        // NVFP4 Data destructors retire the non-owning backend entries.
        views.clear();
        descriptors.clear();
    }

    void RetireViews() {
        if (tables.empty()) return;
        ClearViews();
        // Native NVFP4 readers leave codes, scales and slot ownership intact.
        if (group.layout.weightType == q4core::NVFP4_BLOCK_16_E4M3) return;
        // Some GPU kernels transform weights in place. Restore only live
        // slots, once on the full -> partial transition. Original NUMA
        // buffers are authoritative and no second GPU model is retained.
        auto &restore = transfers;
        restore.clear();
        for (int key = 0; key < int(group.totalRecords); ++key) {
            const int slot = cache.hostKeyToSlot[key];
            if (slot >= 0 && slot < cache.LiveEnd(cache.layerSlots[key / group.layout.experts]))
                restore.push_back({key, slot});
        }
        if (!restore.empty()) {
            UploadCacheAdmissions(group, cache, restore, nullptr);
            checkCudaErrors("elastic expert restore", cudaEventSynchronize(cache.admissionDone));
        }
        cache.frequencyResidencyDirty = true;
    }

    bool BindViews(const std::vector<Table *> &sources, int topk) {
        const bool nvfp4 = group.layout.weightType == q4core::NVFP4_BLOCK_16_E4M3;
        if (nvfp4 && topk != 8) return false;
        if (generation) return true;
        if (!complete || !CacheStorageAvailable(cache)) return false;
        // While a peer was short on slots the ordinary shared-table
        // prefill path could evict some of this rank's experts. Reconcile
        // once on re-entry, before changing any record layout in place.
        if (cache.prefillOwnerCount > 1) {
            WaitCacheAdmission(cache);
            checkCudaErrors("resident expert re-entry", cudaStreamSynchronize(cudaStreamPerThread));
            FillCompleteRank();
            if (!complete) return false;
        }
        const bool native = NativeStandardGGUFRecords(group);
        if (native) {
            auto &tmp = cache.frequencyUpload;
            if (tmp.expansionBytes < group.layout.recordStride) {
                tmp.dataType = q4core::INT8;
                tmp.Resize({int(group.layout.recordStride)});
                tmp.ToDevice(q4core::CUDA, {cache.device}, false);
                tmp.Allocate(false);
            }
        }
        tables.resize(sources.size());
        if (group.layout.weightType == q4core::DATA_GGUF_FORMAT)
            descriptors.resize(2 * sources.size());
        const auto stream = cudaStreamPerThread;
        for (int t = 0; t < int(sources.size()); ++t) {
            const auto &l = group.LayerLayout(t);
            auto &table = tables[t];
            // Shared TP tables use global keys in the cache, but only the
            // local expert pairs are exposed to ordinary GPU kernels.
            table.resize(2 * (cache.OwnedExperts(l.experts) + 1));
            for (int e = cache.prefillOwnerRank; e < l.experts; e += cache.prefillOwnerCount) {
                const int slot = cache.hostKeyToSlot[t*l.experts + e];
                if (slot < 0 || slot >= cache.slots) { complete = false; RetireViews(); return false; }
                auto *record = cache.records + cache.hostSlotOffsets[slot];
                if (nvfp4 && cache.hostSlotOffsets[slot] != size_t(slot) * l.recordStride) {
                    RetireViews();
                    return false;
                }
                if (native) {
                    auto *raw = static_cast<uint8_t *>(cache.frequencyUpload.cudaData);
                    checkCudaErrors("elastic packed source", cudaMemcpyAsync(raw, record,
                        l.recordStride, cudaMemcpyDeviceToDevice, stream));
                    checkCudaErrors("elastic canonical expert", q4_gguf_restore::CopyRecords(
                        group.ggufSources[t], nullptr, record, stream, nullptr, nullptr, nullptr,
                        nullptr, 0, nullptr, -1, raw));
                }
                for (int part = 0; part < 2; ++part) {
                    const int at = 2*(e+1) + part;
                    const auto &src = *(*sources[t])[at];
                    const bool gguf = l.weightType == q4core::DATA_GGUF_FORMAT;
                    auto v = std::make_unique<q4core::Data>(gguf ? src.dataType : l.weightType);
                    v->isModelWeight = true;
                    v->dataDevice = q4core::CUDA;
                    v->dataDeviceIds = {cache.device};
                    v->cudaData = record + (part ? l.downOffset : 0);
                    v->cudaDataBorrowed = true;
                    v->blockK = part ? l.downBlockK : l.gateBlockK;
                    v->blockM = part ? l.downBlockM : l.gateBlockM;
                    if (v->dataType == q4core::DATA_GGUF_FORMAT) {
                        v->isGGUFData = true;
                        v->ggmlType = part ? l.downGgmlType : l.gateGgmlType;
                        v->ggmlTensor = &descriptors[2*t + part];
                        v->disableGGUFRepack = true;
                        v->forceGGUFFp32Dequant = src.forceGGUFFp32Dequant;
                    }
                    v->Resize(src.dims);
                    v->expansionSize = v->Count(0);
                    v->expansionBytes = part ? l.downBytes : l.gateBytes;
                    if (l.weightType == q4core::FP8_E4M3) {
                        const size_t scales = part ? l.downScaleBytes : l.gateScaleBytes;
                        const size_t offset = part ? l.gateScaleBytes : 0;
                        if (group.hostRecords) {
                            const auto *host = group.hostRecords + group.layerHostOffsets[t];
                            host += group.sharedLayout.shards ? e * group.sharedLayout.auxiliaryBytes
                                                             : e * l.recordStride + l.scalesOffset;
                            v->scales.resize(scales / sizeof(float));
                            std::memcpy(v->scales.data(), host + offset, scales);
                        } else {
                            v->scales = src.scales;
                        }
                        v->extraCudaData = {record + l.scalesOffset + offset, nullptr};
                    }
                    if (v->GetBytes() != v->expansionBytes) { RetireViews(); return false; }
                    table[2 * (e / cache.prefillOwnerCount + 1) + part] = v.get();
                    views.push_back(std::move(v));
                }
            }
            if (nvfp4) {
                // Admissions publish both the records and the GPU slot map.
                // KV reclamation fences readers before invalidating either.
                const auto *gate = cache.records, *down = gate + l.downOffset;
                const auto *globals = reinterpret_cast<const float *>(gate + l.scalesOffset);
                const int *slots = cache.keyToSlot + t * l.experts + cache.prefillOwnerRank;
                if (!q4core::cuda::nvfp4_tma_moe::BindResident(*table[2], {
                        gate, gate + q4core::GetNVFP4WeightBytes(2 * l.inter, l.hidden), globals, globals + 1,
                        down, down + q4core::GetNVFP4WeightBytes(l.hidden, l.inter), globals + 2,
                        cache.OwnedExperts(l.experts), l.hidden, l.inter,
                        {slots, l.recordStride, cache.slots, cache.prefillOwnerCount}})) {
                    RetireViews();
                    return false;
                }
            }
            if (table[2]->dataType == q4core::DATA_GGUF_FORMAT &&
                !Q4CudaPrepareResidentGGUF(table.data(), table.size(), topk)) {
                RetireViews();
                return false;
            }
        }
        checkCudaErrors("elastic resident views", cudaStreamSynchronize(stream));
        static std::atomic<uint64_t> serial{0};
        generation = ++serial;
        std::fprintf(stderr, "[fastq4] Elastic KV cuda:%d: %zu resident expert tables, %d slots.\n",
                     cache.device, tables.size(), cache.slots);
        return true;
    }

    // Seed only a complete rank. Partial caches must still choose their
    // residents by demand. Preserve all hits when pages are lent again.
    void FillCompleteRank() {
        complete = false;
        if (!SupportsResidentView() || !CacheStorageAvailable(cache) || cache.LiveCount() != cache.slots) return;
        const int experts = group.layout.experts;
        auto &used = occupancy;
        std::fill(used.begin(), used.end(), 0);
        for (size_t key = 0; key < group.totalRecords; ++key) {
            const int slot = cache.hostKeyToSlot[key];
            if (slot < 0) continue;
            // Warmup may admit experts before EP ownership is known. The
            // assignment restarts at each layer even for uneven shards.
            const auto span = cache.layerSlots[key / experts];
            if ((key % experts) % cache.prefillOwnerCount != size_t(cache.prefillOwnerRank) ||
                slot < span.begin || slot >= span.begin + span.count || used[slot]) {
                ResetEpResidency(cache);
                ResetExpertSlots(cache, group.totalRecords, cache.slots);
                cache.frequencyResidencyDirty = true;
                std::fill(used.begin(), used.end(), false);
                break;
            }
            used[slot] = true;
        }
        auto &pending = transfers;
        pending.clear();
        std::fill(nextSlot.begin(), nextSlot.end(), 0);
        for (int table = 0; table < int(cache.layerSlots.size()); ++table) {
            const auto span = cache.layerSlots[table];
            if (!span.count) continue;
            int &i = nextSlot[span.begin];
            for (int e = cache.prefillOwnerRank; e < experts; e += cache.prefillOwnerCount) {
                const int key = table * experts + e;
                if (cache.hostKeyToSlot[key] >= 0) continue;
                while (i < span.count && used[span.begin + i]) ++i;
                if (i == span.count) return;
                pending.push_back({key, span.begin + i++});
            }
        }
        if (!pending.empty()) {
            UploadCacheAdmissions(group, cache, pending, nullptr);
            checkCudaErrors("elastic expert preload", cudaEventSynchronize(cache.admissionDone));
            cache.frequencyResidencyDirty = true;
        }
        complete = true;
    }

    void Resize(size_t next) {
        if (next == loans.live) return;
        q4core::CudaDeviceScope device;
        if (Q4CudaGetDevice() != cache.device) Q4CudaSetDevice(cache.device);
        // A slot may have been read by a replay, or written on the async
        // admission stream. Do not publish a KV page until both retire.
        checkCudaErrors("elastic KV readers", cudaDeviceSynchronize());
        ResetEpResidency(cache);
        const auto priorBytes = cache.activeBytes;
        loans.resize(next, cache.storage->Committed(), cache.storage->Mapped(),
            cache.hostSlotOffsets, cache.activeEnds, cache.activeSlots, cache.activeBytes,
            [&](int first, int n) {
                InvalidateWorkspaceSlots<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    first, n, cache.slotKeys, cache.keyToSlot, cache.mappedKeyToSlot, cache.lastUsed);
                checkCudaErrors("elastic KV eviction", cudaGetLastError());
            }, [&](int old, int end) {
                if (cache.frequency) cache.frequency->SetAvailableRange(old, end);
            });
        cache.PublishSpans();
        if (next < loans.live) {
            complete = false;
            RetireViews();
        } else FillCompleteRank();
        loans.live = next;
        flrt::paths::loan(priorBytes, cache.activeBytes);
    }
};

struct ExpertPageLoan final : q4core::PagedCacheManager::PageLoan {
    ExpertStorage storage;
    size_t pageBytes = 0, blockBytes = 0, index = 0, free = 0;
    std::weak_ptr<ElasticExpertCache> owner;
    void Update(int pages, bool grow) {
        size_t blocks = flrt::memory::KvLoan::wholeBlocks(pages, pageBytes, blockBytes);
        if (grow ? blocks <= free : blocks >= free) return;
        if (auto state = owner.lock()) {
            std::lock_guard<std::mutex> lock(state->group.mutex);
            state->loans.lenders.update(index, blocks, state->loans.rounds,
                [&](size_t next) { state->Resize(next); });
        }
        free = blocks;
    }
    void Reclaim(int page) override { Update(page, false); }
    void Relend(int pages) override { Update(pages, true); }
};

constexpr size_t kKvBlock = ExpertStorage::kvBlockBytes;
} // namespace

bool Q4CudaAllocateMoePages(q4core::PagedCacheManager &pool) {
    if (pool.dataDeviceIds.size() != 1 || pool.dims.size() != 4 ||
        Q4CudaGraphIsCapturingFast() || Q4CudaGraphMemoryPoolActive()) return false;
    uint64_t reserve;
    const int device = pool.dataDeviceIds.front();
    const size_t bytes = pool.GetBytes();
    int current;
    if (pool.dims[0] <= 0 || bytes < 2 * kKvBlock || bytes % pool.dims[0] ||
        !q4core::GetMoeCudaCacheReserve(device, reserve) || q4core::HasCudaReservation(device) ||
        cudaGetDevice(&current) != cudaSuccess || current != device) return false;
    auto loan = std::make_unique<ExpertPageLoan>();
    auto ptr = loan->storage.Init(device, bytes, bytes, kKvBlock);
    if (!ptr) return false;
    Q4CudaMemset0(ptr, bytes);
    loan->pageBytes = bytes / pool.dims[0];
    loan->blockBytes = loan->storage.BlockBytes();
    pool.cudaData = ptr;
    pool.cudaDataBorrowed = true;
    pool.expansionSize = pool.Count(0);
    pool.expansionBytes = bytes;
    pool.pageLoan = std::move(loan);
    return true;
}

namespace {
using ExpertPagePools = std::map<q4core::PagedCacheManager *, ExpertPageLoan *>;

bool CanBindExpertCache(const OffloadGroup &group, const DeviceCache &cache) {
    return cache.ready && !cache.elastic && CacheStorageAvailable(cache) &&
        cache.layerSlots.size() == group.tableKeys.size();
}

// Fixed and borrowed storage share the same slot validation, backend views
// and generation lifetime. A full rank needs no KV pools or VMM aliases.
bool BindFixedExperts(OffloadGroup &group, DeviceCache &cache) {
    auto state = std::make_shared<ElasticExpertCache>(group, cache);
    if (!state->SupportsResidentView()) return false;
    q4core::CudaDeviceScope device(std::vector<int>{cache.device});
    checkCudaErrors("resident expert startup fence", cudaDeviceSynchronize());
    state->PrepareScratch(cache.slots);
    state->FillCompleteRank();
    if (!state->complete) return false;
    cache.activeSlots = cache.slots;
    cache.activeBytes = cache.recordBytes;
    cache.fixedLayerSlots = cache.layerSlots;
    for (auto span : cache.layerSlots)
        cache.activeEnds[span.begin] = span.begin + span.count;
    cache.elastic = std::move(state);
    return true;
}

// Preserve each format's original physical offsets. Group the extra records
// by slot ID, but distribute their payload across rounds in proportion to
// layer ownership so that shrinking also works for mixed GGUF layouts.
void BindExpertPages(OffloadGroup &group, DeviceCache &cache, const ExpertPagePools &pools) {
    if (!CanBindExpertCache(group, cache) || !cache.storage || !cache.liveSpans ||
        cache.storage->Mapped() != cache.storage->Committed()) return;
    // A rank may already fit all its experts after warmup. It still
    // participates in the collective choice of resident vs hybrid MoE,
    // even if only its peers need to borrow physical pages.
    const int owned = cache.OwnedExperts(group.layout.experts);
    if (!owned) return;
    if (size_t(cache.slots) >= owned * group.tableKeys.size()) {
        if (cache.prefillOwnerCount > 1) BindFixedExperts(group, cache);
        return;
    }
    if (cache.slots >= cache.metadataSlots) return;
    std::vector<ExpertPageLoan *> loans;
    for (auto [pool, loan] : pools) {
        if (pool->dataDeviceIds.front() != cache.device || !loan->owner.expired() ||
            pool->maxPages != pool->dims[0]) continue;
        const size_t available = size_t(pool->FreePagePrefixLocked()) * loan->pageBytes;
        const size_t block = loan->blockBytes;
        // Leave at least one full block of headroom per pool for KV.
        if (available < 2 * block) continue;
        loan->free = available / block;
        loans.push_back(loan);
    }
    if (loans.empty()) return;
    q4core::CudaDeviceScope device(std::vector<int>{cache.device});
    auto state = std::make_shared<ElasticExpertCache>(group, cache);
    auto plan = state->loans.bind(*cache.storage, loans, cache.layerSlots, cache.hostSlotOffsets,
                                  owned, cache.metadataSlots, cache.slotOffsets != nullptr);
    if (plan.offsets.empty()) return;
    const int slots = int(plan.offsets.size());
    checkCudaErrors("elastic cache startup fence", cudaDeviceSynchronize());
    for (const auto &p : state->loans.parts) cache.activeEnds.emplace(p.begin, p.begin + p.minimum);
    if (state->loans.parts.size() > 1) ResetExpertSlots(cache, group.totalRecords, slots);
    if (cache.slotOffsets) checkCudaErrors("elastic offsets", cudaMemcpy(cache.slotOffsets,
        plan.offsets.data(), slots * sizeof(uint64_t), cudaMemcpyHostToDevice));
    cache.fixedLayerSlots = cache.layerSlots;
    cache.layerSlots = std::move(plan.layers);
    for (size_t i = 0; i < cache.layerSlots.size(); ++i)
        cache.fixedLayerSlots[i].begin = cache.layerSlots[i].begin;
    cache.slots = slots;
    cache.recordBytes = plan.bytes;
    cache.hostSlotOffsets = std::move(plan.offsets);
    cache.frequency.reset();
    cache.frequencyResidencyDirty = true;
    cache.decode.reset();
    for (size_t i = 0; i < loans.size(); ++i) {
        loans[i]->owner = state;
        loans[i]->index = i;
    }
    state->PrepareScratch(cache.slots);
    cache.elastic = state;
    state->Resize(state->loans.rounds);
    std::fprintf(stderr, "[fastq4] Elastic KV cuda:%d: %zu pools, %zu rounds, %.1f -> %.1f MiB expert cache (%d slots).\n",
        cache.device, loans.size(), state->loans.rounds, state->loans.fixedBytes / 1048576., plan.bytes / 1048576., slots);
}
} // namespace

void Q4CudaShareMoePages(const q4core::WeightMap &weights,
                             const std::vector<q4core::PagedCacheManager *> &pools) {
    // A page claim takes pageIndexLocker before the expert group lock.
    // Bind under the same ordering, before the scheduler starts serving.
    ExpertPagePools unique;
    for (auto *pool : pools) {
        if (!pool || pool->dataDeviceIds.size() != 1) continue;
        auto *loan = dynamic_cast<ExpertPageLoan *>(pool->pageLoan.get());
        if (loan) unique.emplace(pool, loan);
    }
    std::vector<std::unique_lock<std::mutex>> pageLocks;
    for (auto entry : unique) pageLocks.emplace_back(entry.first->pageIndexLocker);
    if (pageLocks.empty()) return;
    std::lock_guard<std::mutex> registry(RegistryMutex());
    std::unordered_set<OffloadGroup *> owned;
    for (const auto &item : weights.weight) {
        auto it = TableRegistry().find(&item.second);
        if (it != TableRegistry().end()) owned.insert(it->second.group);
    }
    for (auto *group : owned) {
        std::lock_guard<std::mutex> guard(group->mutex);
        if (!CanShareExpertStorage(*group) || (group->layout.deepSeekV41 && Dsv41GpuCacheRequested())) continue;
        // TP ranks sharing a host table own disjoint, whole experts. Each
        // cache borrows only local KV pages and publishes its own slot bounds.
        for (auto &entry : group->deviceCaches) {
            auto *cache = entry.second.get();
            if (!cache || (group->deviceCaches.size() > 1 && cache->prefillOwnerCount == 1)) continue;
            BindExpertPages(*group, *cache, unique);
        }
    }
}

namespace {
OffloadGroup *FirstHostGroup(const std::vector<std::vector<q4core::Data *>> &layers, int count) {
    if (count < 1 || count > int(layers.size())) return nullptr;
    for (int i = 0; i < count; ++i) {
        const auto &layer = layers[i];
        if (layer.size() < 4 || !layer[2]) return nullptr;
        if (layer[2]->dataDevice != q4core::CUDA)
            return FindGroup(layer.data(), int(layer.size()));
    }
    return nullptr;
}

// The caller holds group.mutex. A probe must never allocate a new cache.
DeviceCache *FindResidentCache(OffloadGroup &group) {
    auto it = group.deviceCaches.find(Q4CudaGetDevice());
    return it == group.deviceCaches.end() ? nullptr : it->second.get();
}
} // namespace

bool Q4CudaPrepareFixedExperts(const std::vector<std::vector<q4core::Data *>> &layers, int count) {
    auto *group = FirstHostGroup(layers, count);
    if (!group) return false;
    std::lock_guard<std::mutex> guard(group->mutex);
    if (!CanShareExpertStorage(*group)) return false;
    auto *cache = FindResidentCache(*group);
    if (!cache) return false;
    if (cache->elastic) return !cache->elastic->loans.rounds && cache->elastic->complete;
    return CanBindExpertCache(*group, *cache) && BindFixedExperts(*group, *cache);
}

bool Q4CudaResidentExpertsReady(const std::vector<std::vector<q4core::Data *>> &layers, int count) {
    auto *group = FirstHostGroup(layers, count);
    if (!group) return false;
    std::lock_guard<std::mutex> guard(group->mutex);
    const auto *cache = FindResidentCache(*group);
    return cache && cache->elastic && cache->elastic->complete;
}

void Q4CudaRestoreHybridExperts(const std::vector<std::vector<q4core::Data *>> &layers, int count) {
    auto *group = FirstHostGroup(layers, count);
    if (!group) return;
    std::lock_guard<std::mutex> guard(group->mutex);
    for (auto &entry : group->deviceCaches) {
        auto &cache = entry.second;
        if (cache && cache->elastic && cache->elastic->generation) {
            q4core::CudaDeviceScope guard(std::vector<int>{entry.first});
            checkCudaErrors("elastic expert readers", cudaDeviceSynchronize());
            cache->elastic->RetireViews();
        }
    }
}

bool Q4CudaGetResidentExperts(std::vector<std::vector<q4core::Data *>> &layers,
                                  int count, int topk, Q4CudaResidentExperts &result, int rank, int world) {
    // A failed lookup must never leave a previous generation available to the caller.
    result.generation = 0;
    result.layers.clear();
    if (count < 1 || count > int(layers.size()) || Q4CudaGraphIsCapturingFast()) return false;
    const int device = Q4CudaGetDevice();
    OffloadGroup *owner = nullptr;
    std::vector<std::vector<q4core::Data *> *> sources;
    result.layers.resize(count);
    {
        std::lock_guard<std::mutex> lock(RegistryMutex());
        for (int i = 0; i < count; ++i) {
            auto &layer = layers[i];
            if (layer.size() < 4 || !layer[2]) return false;
            if (layer[2]->dataDevice == q4core::CUDA) {
                if (!layer[2]->cudaData || layer[2]->dataDeviceIds.size() != 1 ||
                    layer[2]->dataDeviceIds[0] != device) return false;
                result.layers[i] = &layer;
                continue;
            }
            auto it = TableRegistry().find(layer[2]);
            if (it == TableRegistry().end()) return false;
            auto *group = it->second.group;
            if (owner && owner != group) return false;
            if (!owner) { owner = group; sources.resize(group->tableKeys.size()); }
            if (layer.size() != 2 * size_t(group->layout.experts + 1)) return false;
            sources[it->second.layer] = &layer;
        }
    }
    if (!owner || std::find(sources.begin(), sources.end(), nullptr) != sources.end()) return false;
    std::lock_guard<std::mutex> lock(owner->mutex);
    auto *cache = FindResidentCache(*owner);
    if (!cache || !cache->elastic) return false;
    auto &state = *cache->elastic;
    if (state.cache.prefillOwnerRank != rank || state.cache.prefillOwnerCount != world ||
        !state.BindViews(sources, topk)) return false;
    for (int t = 0; t < int(sources.size()); ++t)
        result.layers[sources[t] - layers.data()] = &state.tables[t];
    result.generation = state.generation;
    return true;
}
