#include "core/environment.h"
#include "core/generation.h"
#include "core/pages.h"
#include "core/weights.h"
#include "qwen4_ple_history.h"
#include "../../app/memory.h"
#include "qwen_dflash_runtime.h"
#include <climits>
#include "qwen4_exp.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_tp.h"
#include "qwen4_exp_hybrid.h"
#include "models/qwen4_paged_cache.h"
#include "executor.h"
#include "utils.h"
#include "moe_cache_config.h"
#include "utils/cuda_cache_budget.h"
#include "utils/recurrent_prefix_cache.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include "devices/cuda/cudaworkspace.h"
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/cuda-graph-workspace.h"
#include "devices/cuda/prefill-workspace.h"
#include "devices/cuda/cuda-device-scope.h"
#include "multicuda.cuh"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "qwen4_exp_helpers.h"
#include "qwen4_exp_transfer.h"
#include "qwen4_exp_decode_scope.h"

#include "utils/adaptive_draft.h"

namespace q4core {

    namespace {
        void Qwen4CopyRuntimeTensor(
                const std::shared_ptr<Data> &source,
                std::shared_ptr<Data> &destination,
                Qwen4RuntimeTensorCopies *copies = nullptr) {
            if (source == nullptr || source->dims.empty()) {
                destination.reset();
                return;
            }
            const bool expandedSource =
                !source->expansionDims.empty() &&
                std::all_of(
                    source->expansionDims.begin(),
                    source->expansionDims.end(),
                    [](int dimension) { return dimension > 0; });
            const bool reusableExpansion =
                expandedSource && destination && destination->expansionBytes > 0 &&
                destination->dataType == source->dataType &&
                destination->dataDevice == source->dataDevice &&
                destination->dataDeviceIds == source->dataDeviceIds &&
                destination->expansionDims == source->expansionDims;
            if (reusableExpansion) {
                // Data::CopyFrom normally rebuilds whenever logical dims
                // differ. Resize first so an append/truncate cycle keeps the
                // existing cache allocation and its padded strides.
                destination->Resize(source->dims);
            } else if (expandedSource) {
                // Preserve capacity even when the source currently fills its
                // complete expansion. CopyFrom treats dims == expansionDims
                // as a compact tensor, which would force a new allocation on
                // the next truncate.
                // Allocate on the source device even when a different pipeline stage is current.
                Qwen4CudaDeviceGuard deviceGuard(
                    source->dataDevice == DataDevice::CUDA
                        ? source->dataDeviceIds : std::vector<int>());
                destination = std::make_shared<Data>();
                destination->dataType = source->dataType;
                destination->UpdateUnitSize();
                destination->ToDevice(
                    source->dataDevice, source->dataDeviceIds, false);
                // Expansion on an empty tensor forces a direct allocation.
                // Keep the padded strides but let checkpoint copies reuse the pool.
                destination->Resize(source->expansionDims);
                destination->Allocate();
                destination->expansionDims = source->expansionDims;
                destination->Resize(source->dims);
            } else if (!destination) {
                destination = std::make_shared<Data>();
            }
            if (copies == nullptr || !copies->Add(*destination, *source)) {
                destination->CopyFrom(*source);
            }
        }

        void Qwen4CopyRuntimeTensorMap(
                const std::map<int, std::shared_ptr<Data>> &source,
                std::map<int, std::shared_ptr<Data>> &destination,
                Qwen4RuntimeTensorCopies *copies = nullptr) {
            for (auto item = destination.begin();
                 item != destination.end();) {
                auto sourceItem = source.find(item->first);
                if (sourceItem == source.end() ||
                    sourceItem->second == nullptr ||
                    sourceItem->second->dims.empty()) {
                    item = destination.erase(item);
                } else {
                    ++item;
                }
            }
            for (const auto &item : source) {
                Qwen4CopyRuntimeTensor(
                    item.second, destination[item.first], copies);
            }
        }

        uint64_t Qwen4SnapshotKVBytes(const Data &data, bool deferredTable = false) {
            if (data.dims.empty() || data.kvMemCache) return 0;
            if (Qwen4IsPagedKV(data)) {
                // The fixed KV pool owns the payload. A snapshot copies page IDs
                // and, for a standalone CUDA cache, owns its device page table.
                uint64_t entries = data.pageIndex.size();
                if (!deferredTable && data.dataDevice == CUDA)
                    entries += data.pagedKVCacheData->maxPages;
                return entries * sizeof(int);
            }
            uint64_t elements = 1;
            for (int dim : data.dims) {
                elements *= (uint64_t)dim;
            }
            return (elements * data.unitSize + data.unitSizeDiv - 1) /
                   data.unitSizeDiv;
        }

        bool Qwen4CopyCompactCacheTensor(
                const Data &source, Data &destination,
                bool allowEmpty = false, bool deferredTable = false) {
            if (source.dims.empty() || source.Count(0) == 0) {
                destination = Data();
                return allowEmpty;
            }
            // Tiered KV is checkpointed by KvMemPrefix, never as a dense tensor.
            if (source.kvMemCache) return false;
            if (Qwen4IsPagedKV(source)) {
                Qwen4SharePagedCache(source, destination, !deferredTable);
                return true;
            }
            if (source.multiDeviceData ||
                (source.dataDevice == DataDevice::CUDA &&
                 source.cudaData == nullptr) ||
                (source.dataDevice == DataDevice::CPU &&
                 source.cpuData == nullptr)) {
                return false;
            }
            Qwen4CudaDeviceGuard deviceGuard(
                source.dataDevice == DataDevice::CUDA
                    ? source.dataDeviceIds : std::vector<int>());
            if (!source.isLinearAttention && source.dims.size() >= 2) {
                // Growing K/V caches may retain spare token capacity. Copy
                // only their logical rows into independently owned storage.
                q4core::Split(
                    source, 1, 0, source.dims[1], destination);
            } else {
                destination.CopyFrom(source);
            }
            destination.dataDeviceIds = source.dataDeviceIds;
            destination.isKVCache = true;
            destination.isLinearAttention = source.isLinearAttention;
            destination.isLinearAttentionTransposed =
                source.isLinearAttentionTransposed;
            destination.isPagedKVCache = false;
            destination.pagedKVCacheData = nullptr;
            destination.pageIndex.clear();
            destination.lastPageLen = 0;
            destination.multiDeviceData = false;
            destination.multiDeviceDatas.clear();
            destination.ClearTensorParallelLayout();
            return (destination.dataDevice == DataDevice::CUDA &&
                    destination.cudaData != nullptr) ||
                   (destination.dataDevice == DataDevice::CPU &&
                    destination.cpuData != nullptr);
        }

        bool Qwen4CopyCompactQsaTensor(
                const Data &source, Data &destination) {
            if (source.dims.empty() || source.dims[0] <= 0 ||
                source.multiDeviceData ||
                (source.dataDevice == DataDevice::CUDA &&
                 source.cudaData == nullptr) ||
                (source.dataDevice == DataDevice::CPU &&
                 source.cpuData == nullptr)) {
                return false;
            }
            // Only the first axis grows. Copy the live rows on the source
            // device, independently of the current vision executor or TP rank.
            destination.dataType = source.dataType;
            destination.UpdateUnitSize();
            destination.dataDevice = source.dataDevice;
            destination.dataDeviceIds = source.dataDeviceIds;
            destination.Resize(source.dims);
            if (source.dataDevice == CUDA) {
                Qwen4CudaDeviceGuard guard(source.dataDeviceIds);
                destination.Allocate();
                Q4CudaCopyFromDeviceToDevice(destination.cudaData, source.cudaData, destination.GetBytes());
                return true;
            }
            if (source.dataDevice != CPU) return false;
            destination.Allocate();
            std::memcpy(destination.cpuData, source.cpuData, destination.GetBytes());
            return true;
        }

        bool Qwen4CopyCompactQsaTensorMap(
                const std::map<int, std::shared_ptr<Data>> &source,
                std::map<int, std::shared_ptr<Data>> &destination) {
            destination.clear();
            for (const auto &item : source) {
                if (item.second == nullptr || item.second->dims.empty() ||
                    item.second->Count(0) == 0) {
                    continue;
                }
                std::shared_ptr<Data> copied = std::make_shared<Data>();
                if (!Qwen4CopyCompactQsaTensor(
                        *item.second, *copied)) {
                    destination.clear();
                    return false;
                }
                destination[item.first] = std::move(copied);
            }
            return true;
        }

        uint64_t Qwen4RuntimeTensorMapBytes(
                const std::map<int, std::shared_ptr<Data>> &tensors) {
            uint64_t bytes = 0;
            for (const auto &item : tensors) {
                if (item.second != nullptr) {
                    bytes += item.second->GetBytes();
                }
            }
            return bytes;
        }

        uint64_t Qwen4FloatVectorMapBytes(
                const std::map<int, std::vector<float>> &values) {
            uint64_t bytes = 0;
            for (const auto &item : values) {
                bytes += (uint64_t)item.second.size() * sizeof(float);
            }
            return bytes;
        }

    }

    // A shared pool cannot afford maxTokens per slot. Reserve one extra
    // append chunk for the KV planes and long QSA indices.
    int Qwen4ExpModel::KvMemBackingSlack(const KvMemConfig &config) const {
        if (maxBatch <= 1 || !PrefixCacheEnabled() || executionMode != ExecutionMode::Gpu) return 0;
        // A single GPU with a full pool already reserves exclusive lanes.
        if (engineOptions.tp <= 1 && !threadTpOwner &&
            KvMemPoolTokens(config) == int64_t(maxBatch) * config.maxTokens) return 0;
        return std::min({2048, config.prefillTokens, config.maxTokens / maxBatch});
    }

    int Qwen4ExpModel::KvMemBackingTokens(int tokens) const {
        const int slack = KvMemBackingSlack(kvMemConfig);
        if (tokens <= 0 || !slack)
            return KvMemPrefixCapacity(tokens);
        return int(std::min<int64_t>(kvMemConfig.maxTokens, int64_t(tokens) + slack));
    }

    // Keep headroom across nearby agent turns without reserving the whole
    // logical context for a short request. One quantum is 4 MiB of QSA index.
    int Qwen4ExpModel::KvMemPrefixCapacity(int tokens) const {
        constexpr int quantum = Qwen4KvMem::deviceIndexTokens;
        // A single request already owns full-size backing. Exclusive lanes
        // allocate on admission, so even the first short turn needs room to
        // append. Shared pools must not round beyond the admitted reservation.
        if (tokens <= 0 || (maxBatch == 1 && tokens <= quantum) || !PrefixCacheEnabled() ||
            (maxBatch != 1 && (!servingCache || servingCache->kvPrefixOwners.empty()))) return tokens;
        return std::min(kvMemConfig.maxTokens, Qwen4RoundUpCacheCapacity(tokens, quantum));
    }

    int Qwen4ExpModel::KvMemIndexBlocks(int tokens) const {
        return (KvMemPrefixCapacity(tokens) + KvMemLookahead() + indexerCompressRatio - 1) / indexerCompressRatio;
    }

    // Each lane rounds its own page tail and carries its own lookup tables.
    // Use the same upper bound at admission and when reserving QSA indices.
    Qwen4ExpModel::KvMemServingBudget Qwen4ExpModel::KvMemServingBytes() const {
        if (!kvMemConfig.enabled) return {};
        const int64_t capacity = KvMemPoolTokens(kvMemConfig);
        const int lookahead = KvMemLookahead() + KvMemBackingSlack(kvMemConfig);
        const uint64_t tokens = capacity + int64_t(maxBatch) * (lookahead + Qwen4KvMem::pageTokens - 1);
        uint64_t layers = 1; // Include the optional MTP layer, as in CheckKvMemBudget.
        for (int i = 0; i < block_cnt; ++i) layers += !IsLinearAttentionLayer(i);
        const uint64_t index = tokens / indexerCompressRatio * layers * indexerHeadDim * sizeof(float);
        const uint64_t padding = 4096 * layers * maxBatch; // per-layer alignment and pool headers
        KvMemServingBudget bytes;
        // The pool is sized before TP workers exist. KV is sharded, but
        // each rank can spill its entire compressed index to host memory.
        const size_t world = std::max(1, engineOptions.tp);
        bytes.pinned = (index + padding) * world;
        // A single lane retains its warmup KV, but long requests can still
        // need mapped QSA indices on every rank after the pool is sealed.
        if (maxBatch == 1) return bytes;
        const uint64_t backing = CheckKvMemBudget(kvMemConfig);
        const Qwen4KvPoolBudget pool(capacity, maxBatch, lookahead, kvMemConfig.residentTokens);
        bytes.pinned += backing;
        bytes.device = (backing / tokens / world) * pool.hotTokens + layers * pool.mapBytes + padding;
        if (PrefixCacheEnabled()) {
            // Shared lanes copy prefixes to pageable memory. A new snapshot
            // is built before eviction and the host pool uses power-of-two bins.
            const auto records = std::min(2 * maxBatch, RecurrentPrefixMaxRecords(maxBatch));
            bytes.snapshots = 4 * std::min<uint64_t>(Qwen4PrefixSnapshotByteLimit(1),
                                                    records * (backing + index));
        }
        return bytes;
    }

    void Qwen4ExpModel::ReserveKvMemIndices() {
        const auto &tp = threadTpState;
        if (tp) {
            tp->replicatedIndexTokens = 0;
            tp->indexOwners.clear();
            tp->indexArenas.clear();
        }
        const int world = tp ? int(tp->ranks.size()) : 1;
        if (!world || indexerHeadDim <= 0 || indexerCompressRatio <= 0) return;
        const auto local = [&](int r) -> Qwen4ExpModel & { return tp ? *tp->ranks[r] : *this; };
        if (maxBatch > 1) {
            // Slots allocate their own storage on admission. Decide ownership once
            // for the shared token pool, never from rank-local free space at replay.
            if (tp && (tp->attentionDp2 || tp->hybrid.hostMoe)) return;
            const int64_t pool = KvMemPoolTokens(kvMemConfig);
            const int64_t slots = maxBatch;
            const int lookahead = KvMemLookahead();
            const int extra = lookahead + KvMemBackingSlack(kvMemConfig);
            const Qwen4KvPoolBudget budget(pool, slots, extra, kvMemConfig.residentTokens);
            const int64_t blocks = (pool + slots * (extra + indexerCompressRatio - 1)) /
                                   indexerCompressRatio;
            // Each per-request index is aligned independently by CudaWorkspace.
            constexpr int64_t alignment = 256;
            const int64_t index = (blocks * indexerHeadDim * int64_t(sizeof(float)) +
                                   slots * (alignment - 1)) / alignment * alignment;
            int layers = 0;
            for (int layer = 0; layer < block_cnt; ++layer) layers += !IsLinearAttentionLayer(layer);
            std::vector<int64_t> arenaBytes(world);
            bool share = false;
            bool nativeMtp = false;
            for (int r = 0; r < world; ++r) {
                auto &rank = local(r);
                if (!rank.servingCache || (tp && rank.threadTpRank != r) || rank.executionMode != ExecutionMode::Gpu ||
                    rank.deviceMap.size() != 1 || !rank.prefillReservation) return;
                const int device = rank.prefillReservation->Device();
                Qwen4CudaDeviceGuard guard({device});
                const int draft = rank.servingCache->pageMetadata.size() > size_t(block_cnt) || (!tp && lookahead);
                const int64_t kv = 2 * GetDataBytes(kvCacheDataType, budget.hotTokens,
                                                    rank.num_key_value_heads * head_dim);
                int64_t spare = Qwen4KvAvailableBytes(device) - (layers + draft) * (kv + budget.mapBytes);
                if (tp && !rank.servingCache->nativeMtpVerifiers.empty()) {
                    // Rollback and verification buffers are allocated lazily,
                    // after the index arena has been carved out of free memory.
                    nativeMtp = true;
                    for (const auto &layer : rank.servingCache->layers) {
                        if (layer.first && layer.second && layer.first->isLinearAttention)
                            spare -= int64_t(layer.first->GetBytes() + layer.second->GetBytes());
                    }
                    const int64_t rows = slots * (lookahead + 1LL);
                    // Both deferred GDN update slots may still be in flight.
                    spare -= 2 * rows * (block_cnt - layers) * rank.num_v_heads *
                             (rank.head_k_dim + rank.head_v_dim + 1) * int64_t(sizeof(float));
                    // Interleaved prefill can run while all verifier slots are
                    // live. Charge one tiled QSA workspace per rank, not per lane.
                    const int64_t chunk = std::max(0, rank.GetChunkedPrefillSize());
                    spare -= qwen4::QsaPrefillWorkspaceBound(chunk + 1, kvMemConfig.maxTokens,
                                                             indexerBudget, indexerCompressRatio, true);
                    spare -= ThreadTpState::MtpLogitBytes(tp->vocabSize, world, r, slots, lookahead);
                }
                share |= (layers + draft) * index > spare;
                const int owned = (layers + world - 1 - r) / world + draft;
                arenaBytes[r] = std::clamp(spare / alignment * alignment, int64_t(0), owned * index);
            }
            if (!tp) {
                // Early graph captures must not displace later lanes' indices.
                // Keep hot pages and runtime headroom outside the arena.
                if (arenaBytes.front() >= index) {
                    try {
                        const int device = prefillReservation->Device();
                        servingCache->kvIndexArena = std::make_shared<CudaWorkspace>(
                            device, arenaBytes.front(), arenaBytes.front());
                        // In a full pool, short and long turns must release interchangeable
                        // slots. Otherwise an idle prefix can split the last free index
                        // across two ranges and force a layer back to mapped memory.
                        if (!share && pool == slots * kvMemConfig.maxTokens)
                            servingCache->kvIndexSlotBlocks = KvMemIndexBlocks(kvMemConfig.maxTokens);
                    } catch (const CudaWorkspaceExhausted &) {
                        // The normal per-layer fallback is still available.
                    }
                }
                return;
            }
            if (!share) return;
            tp->replicatedIndexTokens = Qwen4KvMem::deviceIndexTokens;
            tp->indexOwners.assign(block_cnt, -1);
            int ordinal = 0;
            for (int layer = 0; layer < block_cnt; ++layer)
                if (!IsLinearAttentionLayer(layer)) tp->indexOwners[layer] = ordinal++ % world;
            // Reserve the sharded indices before earlier lanes capture their
            // decode graphs. Charge one shared pool, not maxTokens per lane.
            // Leave space for resident KV and page maps even for late arrivals.
            // MTP uses the same arena for short replicated and long sharded
            // indices. Reserve only the common working set up front. Each rank
            // can still grow individual indices from its remaining free space.
            const int64_t limit = nativeMtp ? *std::min_element(arenaBytes.begin(), arenaBytes.end()) : INT64_MAX;
            const int64_t shortIndex = int64_t(KvMemIndexBlocks(tp->replicatedIndexTokens)) *
                                       indexerHeadDim * int64_t(sizeof(float));
            const int64_t minimum = nativeMtp ? std::min(index, shortIndex) : index;
            tp->indexArenas.resize(world);
            for (int r = 0; r < world; ++r) {
                const auto bytes = std::min(arenaBytes[r], limit);
                if (bytes < minimum) continue;
                const int device = local(r).prefillReservation->Device();
                try {
                    tp->indexArenas[r] = std::make_shared<CudaWorkspace>(device, bytes, bytes);
                } catch (const CudaWorkspaceExhausted &) {
                    // Optional. Individual indices can still use the ordinary fallback.
                }
            }
            return;
        }
        const auto &first = local(0).servingCache;
        if (!first || first->kvMemStorage.empty()) return;
        const int ratio = indexerCompressRatio;
        const int blocks = KvMemIndexBlocks(kvMemConfig.maxTokens);
        const int64_t blockBytes = int64_t(indexerHeadDim) * sizeof(float);
        const int64_t layerBytes = blocks * blockBytes;
        const int64_t layers = first->kvMemStorage.size();
        bool share = world > 1 && !tp->attentionDp2 && !tp->hybrid.hostMoe;
        int64_t budget = INT64_MAX;
        for (int r = 0; r < world; ++r) {
            auto &rank = local(r);
            if (!rank.servingCache || rank.deviceMap.size() != 1 || !rank.prefillReservation ||
                rank.servingCache->kvMemStorage.size() != size_t(layers)) return;
            const int device = rank.prefillReservation->Device();
            Qwen4CudaDeviceGuard guard({device});
            budget = std::min(budget, Qwen4KvAvailableBytes(device));
            share = share && rank.threadTpRank == r && rank.executionMode == ExecutionMode::Gpu;
        }
        // Keep stable addresses when the whole group fits. Under pressure
        // grow at request boundaries with the draft first.
        if (layerBytes * layers <= budget) {
            for (int r = 0; r < world; ++r) {
                auto &rank = local(r);
                auto &cache = *rank.servingCache;
                const int device = rank.prefillReservation->Device();
                for (auto it = cache.kvMemStorage.rbegin(); it != cache.kvMemStorage.rend(); ++it) {
                    auto index = Qwen4KvMem::TryCreateDeviceIndex(device, blocks, indexerHeadDim);
                    if (!index) break;
                    cache.kvMemIndices.emplace(it->first, std::move(index));
                }
            }
            return;
        }
        if (!share) return;
        // Account for the full-size draft before estimating the common limit
        // for replicated target indices. Never branch on rank-local free space
        // during capture or replay. Keep the ordinary path for short requests.
        const int draft = first->kvMemStorage.count(block_cnt) != 0;
        if (layers <= draft) return;
        const int64_t available = std::max<int64_t>(0, budget - draft * layerBytes);
        constexpr int quantum = Qwen4KvMem::deviceIndexTokens;
        int64_t replicated = available / ((layers - draft) * blockBytes) * ratio - KvMemLookahead();
        // Match KvMemPrefixCapacity once here, so every rank uses the same cutoff during replay.
        if (PrefixCacheEnabled()) replicated = replicated / quantum * quantum;
        tp->replicatedIndexTokens = int(std::max<int64_t>(quantum, replicated));
        tp->indexOwners.assign(block_cnt, -1);
        int ordinal = 0;
        for (const auto &entry : first->kvMemStorage) {
            if (entry.first != block_cnt) tp->indexOwners[entry.first] = ordinal++ % world;
        }
    }

    int Qwen4ExpModel::KvMemIndexOwner(int layer, int tokens) const {
        if (!threadTpOwner || threadTpRank < 0 || tokens <= threadTpOwner->replicatedIndexTokens ||
            size_t(layer) >= threadTpOwner->indexOwners.size()) return -1;
        return threadTpOwner->indexOwners[layer];
    }

    std::shared_ptr<Data> Qwen4ExpModel::AllocateKvMemIndex(
            int layer, int device, int tokens, const std::shared_ptr<Data> &previous) {
        const int blocks = KvMemIndexBlocks(maxBatch > 1 && tokens > Qwen4KvMem::deviceIndexTokens
            ? KvMemBackingTokens(tokens) : tokens);
        const int capacity = previous ? Qwen4AxisCapacity(*previous, 0) : 0;
        const int owner = KvMemIndexOwner(layer, tokens);
        const bool local = owner < 0 || owner == threadTpRank;
        if (capacity >= blocks && (!previous->cudaDataBorrowed || !local)) return previous;
        // Do not replace valid mapped storage with another mapped allocation.
        // At a turn boundary it can be promoted if the previous graph released space.
        std::shared_ptr<Data> next;
        if (local) {
            auto arena = servingCache ? servingCache->kvIndexArena : nullptr;
            if (threadTpOwner && size_t(threadTpRank) < threadTpOwner->indexArenas.size() &&
                (owner >= 0 || layer == block_cnt || (servingCache && !servingCache->nativeMtpVerifiers.empty())))
                arena = threadTpOwner->indexArenas[threadTpRank];
            const int slot = servingCache && !threadTpOwner ? servingCache->kvIndexSlotBlocks : 0;
            next = Qwen4KvMem::TryCreateDeviceIndex(device, blocks, indexerHeadDim, prefillReservation, arena, slot);
        }
        if (!next && capacity >= blocks) return previous;
        // One fixed host slot per layer avoids allocating the old and new
        // mapped indices together when a single-lane prefix grows.
        if (!next) {
            const int hostBlocks = maxBatch == 1 ? std::max(blocks, KvMemIndexBlocks(kvMemConfig.maxTokens)) : blocks;
            next = Qwen4KvMem::CreateIndex(device, hostBlocks, indexerHeadDim);
        }
        if (previous && previous->dims[0]) {
            Qwen4KvMem::StageIndex(*previous, next->cudaData);
            Q4CudaSyncCurrentThreadStream();
            next->Resize(previous->dims);
        }
        return next;
    }

    // Dense cache copies cannot describe KVMem: cudaData contains only the
    // resident slots. An exclusive serving lane can rewind its original backing.
    // Shared pools normally budget a copy for forks. Larger checkpoints may
    // only borrow an idle backing and must be evicted instead of copied.
    struct Qwen4ExpModel::KvMemPrefix {
        struct Layer {
            int id, device, heads;
            std::shared_ptr<Qwen4KvMem> backing;
            std::shared_ptr<Data> index;
            std::shared_ptr<QsaHostMirrorTransfer> mirror;
            // Reserve both planes before releasing a backing. Their entire
            // contents are overwritten, so avoid a separate zero-fill pass.
            std::unique_ptr<uint8_t[]> planes;
            size_t planeBytes = 0;
            std::vector<float> blocks, raw, positions;

            void ReservePlanes(size_t plane) {
                if (planeBytes != plane) planes.reset(new uint8_t[2 * plane]);
                planeBytes = plane;
            }

            void Materialize() {
                if (planeBytes) {
                    std::memcpy(planes.get(), backing->hostKey, planeBytes);
                    std::memcpy(planes.get() + planeBytes, backing->hostValue, planeBytes);
                }
                backing.reset();
            }
        };
        std::vector<Layer> layers;
        uint64_t bytes = 0;
        int lane = -1;
        bool borrowed = false;

        const Qwen4KvMem *SharedBacking() const {
            return lane < 0 && !layers.empty() ? layers.front().backing.get() : nullptr;
        }

        bool CanReuse(const Qwen4ExpModel &model, int reservation) const {
            if (!reservation || !SharedBacking()) return false;
            const int lookahead = model.KvMemLookahead();
            const int minimum = reservation + lookahead;
            const int maximum = model.KvMemBackingTokens(reservation) + lookahead + Qwen4KvMem::pageTokens - 1;
            const int blocks = borrowed ? model.KvMemIndexBlocks(reservation) : 0;
            for (const auto &layer : layers) {
                if (!layer.backing || layer.backing->capacity < minimum || layer.backing->capacity > maximum)
                    return false;
                if (borrowed && Qwen4AxisCapacity(*layer.index, 0) < blocks) return false;
            }
            return true;
        }

        bool Save(Qwen4ExpModel &model, const std::vector<std::pair<Data, Data>> &kv,
                  const RequestState &state, int length, uint64_t limit) {
            const int width = model.indexerHeadDim, ratio = model.indexerCompressRatio;
            if (model.servingCache && !model.servingCache->kvPrefixOwners.empty()) {
                std::lock_guard<std::mutex> guard(model.prefixCacheMutex);
                const auto &owners = model.servingCache->kvPrefixOwners;
                auto it = std::find(owners.begin(), owners.end(), &kv.front().first);
                if (it != owners.end()) lane = int(it - owners.begin());
            }
            const bool inplace = model.maxBatch == 1 || lane >= 0;
            auto add = [&](int id, const Data &key, const Data &value, const RequestState &s, int rows) {
                auto storage = std::dynamic_pointer_cast<Qwen4KvMem>(key.kvMemCache);
                if (!storage || value.kvMemCache != storage || key.dataDeviceIds.size() != 1 ||
                    key.dataType != model.kvCacheDataType || storage->dim != model.head_dim ||
                    key.dims.size() != 3 || key.dims[1] != rows || key.dims != value.dims) return false;
                const int count = rows / ratio, complete = count * ratio;
                auto idx = s.indexerBlockKeyTensors.find(id);
                Layer &layer = layers.emplace_back();
                layer.id = id;
                layer.heads = storage->heads;
                layer.device = key.dataDeviceIds.front();
                layer.backing = std::move(storage);
                if (idx != s.indexerBlockKeyTensors.end()) layer.index = idx->second;
                if (!model.UsesDirectKvMemIndex(s)) {
                    auto mirror = s.indexerHostMirrorTransfers.find(id);
                    if (mirror != s.indexerHostMirrorTransfers.end()) layer.mirror = mirror->second;
                    if (count && (!layer.mirror || !layer.mirror->Covers(complete, width))) return false;
                }
                if (count && (!layer.index || !layer.index->cudaData || layer.index->dataType != FLOAT32 ||
                              layer.index->dims != std::vector<int>{count, width})) return false;
                if (!inplace) {
                    bytes += 2 * size_t(rows) * GetDataBytes(key.dataType, layer.heads, model.head_dim);
                    bytes += size_t(count) * width * sizeof(float);
                    if (layer.mirror) bytes += size_t(complete) * (width + 1) * sizeof(float);
                }
                return true;
            };
            for (int i = 0; i < model.block_cnt; ++i)
                if (!model.IsLinearAttentionLayer(i) && !add(i, kv[i].first, kv[i].second, state, length))
                    return false;
            if (state.mtpState && !state.mtpState->key.dims.empty() && length > 1 &&
                !add(model.block_cnt, state.mtpState->key, state.mtpState->value,
                     state.mtpState->attentionState, length - 1)) return false;
            if (inplace) {
                // All checkpoints rewind one exclusive lane.
                // Holding the old index in each snapshot would pin it on growth.
                for (auto &layer : layers) layer.backing->prefixIndex = std::move(layer.index);
                return true;
            }

            const bool retain = model.KvMemBackingSlack(model.kvMemConfig) > 0 && model.UsesDirectKvMemIndex(state);
            if (bytes > limit) {
                // Both the KV and the direct index are already budgeted in the
                // shared pool. Keep their references, never a second payload.
                if (!retain || std::any_of(layers.begin(), layers.end(),
                    [](const auto &layer) { return !layer.index || layer.mirror; })) return false;
                bytes = 0;
                borrowed = true;
                return true;
            }
            // These snapshots can pay for a private copy on a later fork.
            for (auto &layer : layers) {
                const int rows = length - (layer.id == model.block_cnt);
                Qwen4CudaDeviceGuard guard({layer.device});
                Q4CudaSyncCurrentThreadStream();
                const size_t plane = size_t(rows) * GetDataBytes(model.kvCacheDataType, layer.heads, model.head_dim);
                if (!retain) {
                    layer.ReservePlanes(plane);
                    layer.Materialize();
                }
                if (rows >= ratio) {
                    layer.blocks.resize(size_t(rows / ratio) * width);
                    const size_t size = layer.blocks.size() * sizeof(float);
                    if (auto *host = Qwen4KvMem::HostIndex(*layer.index))
                        std::memcpy(layer.blocks.data(), host, size);
                    else
                        Q4CudaCopyFromDeviceToHost(layer.blocks.data(), layer.index->cudaData, size);
                    if (layer.mirror) layer.mirror->Materialize(layer.raw, layer.positions, (rows / ratio) * ratio);
                }
                layer.mirror.reset();
                layer.index.reset();
            }
            return true;
        }

        bool Restore(Qwen4ExpModel &model, std::vector<std::pair<Data, Data>> &kv,
                     RequestState &state, int length, int reservation) const {
            if (!model.kvMemConfig.enabled || reservation < length) return false;
            const int width = model.indexerHeadDim, ratio = model.indexerCompressRatio;
            state.kvMemTokens = reservation;
            if (state.mtpState) state.mtpState->attentionState.kvMemTokens = reservation;
            Qwen4KvHostBatch hostBatch(int(layers.size()));
            // Save appends the draft last. Restore it first when memory is tight.
            for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
                const auto &layer = *it;
                const bool draft = layer.id == model.block_cnt;
                if (draft && !state.mtpState) return false;
                auto &s = draft ? state.mtpState->attentionState : state;
                auto &key = draft ? state.mtpState->key : kv[layer.id].first;
                auto &value = draft ? state.mtpState->value : kv[layer.id].second;
                const int rows = length - draft, count = rows / ratio;
                Qwen4CudaDeviceGuard guard({layer.device});
                auto &index = s.indexerBlockKeyTensors[layer.id];
                if (layer.backing && (model.maxBatch == 1 || lane >= 0 || borrowed)) {
                    auto current = borrowed ? layer.index : layer.backing->prefixIndex;
                    if (count && !model.UsesDirectKvMemIndex(s) &&
                        (!layer.mirror || !layer.mirror->Covers(count * ratio, width))) return false;
                    if (layer.backing->capacity < reservation + model.KvMemLookahead() ||
                        (count && (!current || current->dims.size() != 2 || current->dims[0] < count))) return false;
                    layer.backing->Attach(key, value, layer.backing);
                    if (current) current->Resize({count, width});
                    if (!borrowed && reservation > Qwen4KvMem::deviceIndexTokens) {
                        current = model.AllocateKvMemIndex(layer.id, layer.device, reservation, current);
                        layer.backing->prefixIndex = current;
                    }
                    index = std::move(current);
                    if (layer.mirror) {
                        s.indexerHostMirrorTransfers[layer.id] = layer.mirror;
                        layer.mirror->Rollback(count * ratio);
                    }
                } else {
                    if (layer.blocks.size() != size_t(count) * width) return false;
                    if (layer.backing) {
                        if (layer.backing->capacity < reservation + model.KvMemLookahead()) return false;
                        layer.backing->Attach(key, value, layer.backing);
                    } else {
                        KvMemConfig config = model.kvMemConfig;
                        config.maxTokens = model.KvMemBackingTokens(reservation) + model.KvMemLookahead();
                        auto storage = std::make_shared<Qwen4KvMem>(config, model.kvCacheDataType,
                                                                   layer.heads, model.head_dim, layer.device,
                                                                   model.deviceMap.size() == 1 ? &hostBatch : nullptr);
                        storage->Attach(key, value, storage);
                        const size_t plane = size_t(rows) * GetDataBytes(
                            model.kvCacheDataType, layer.heads, model.head_dim);
                        if (layer.planeBytes != plane) return false;
                        if (plane) {
                            std::memcpy(storage->hostKey, layer.planes.get(), plane);
                            std::memcpy(storage->hostValue, layer.planes.get() + plane, plane);
                        }
                        if (!storage->StagePrefix(storage->deviceKey, storage->deviceValue,
                                                  std::min(rows, storage->resident))) return false;
                    }
                    index = model.AllocateKvMemIndex(layer.id, layer.device, reservation);
                    index->Resize({count, width});
                    if (count) {
                        const size_t size = layer.blocks.size() * sizeof(float);
                        if (auto *host = Qwen4KvMem::HostIndex(*index))
                            std::memcpy(host, layer.blocks.data(), size);
                        else
                            Q4CudaCopyFromHostToDevice(index->cudaData, const_cast<float *>(layer.blocks.data()), size);
                        if (!model.UsesDirectKvMemIndex(s))
                            model.GetQsaHostMirror(s, layer.id)->Prepare(layer.raw, layer.positions, count * ratio, width);
                    }
                    Q4CudaSyncCurrentThreadStream();
                }
                Qwen4ResizeKVCache(key, rows);
                Qwen4ResizeKVCache(value, rows);
            }
            return true;
        }
    };

    // Admission serializes lookup and restore. Only an idle, compatible
    // backing can be reused in place. Other snapshots pay for exactly their
    // valid rows, even when two checkpoints have different lengths.
    void Qwen4ExpModel::PrepareSharedKvPrefixLocked(
            const std::shared_ptr<PrefixSnapshot> &hit, int reservation) {
        const auto *selected = hit ? hit->tiered.get() : nullptr;
        const auto *reuse = selected && (selected->borrowed || selected->CanReuse(*this, reservation))
            ? selected->SharedBacking() : nullptr;
        // A borrowed record cannot be materialized. Rewinding a retained
        // backing also invalidates any later checkpoints on that backing.
        prefixSnapshots.erase(std::remove_if(prefixSnapshots.begin(), prefixSnapshots.end(),
            [&](const auto &s) {
                if (!s->tiered) return false;
                if (reuse && s->tiered->SharedBacking() == reuse) return s->cachedLen > hit->cachedLen;
                return s->tiered->borrowed;
            }), prefixSnapshots.end());
        for (const auto &item : prefixSnapshots) {
            auto *prefix = item->tiered.get();
            if (!prefix || !prefix->SharedBacking() || prefix->SharedBacking() == reuse) continue;
            // Reserve the entire checkpoint before detaching its first layer.
            for (auto &layer : prefix->layers) {
                const int rows = item->cachedLen - (layer.id == block_cnt);
                const size_t plane = size_t(rows) * GetDataBytes(kvCacheDataType, layer.heads, head_dim);
                layer.ReservePlanes(plane);
            }
            for (auto &layer : prefix->layers) layer.Materialize();
        }
    }

    void Qwen4ExpModel::DiscardFailedKvPrefix(const std::vector<std::pair<Data, Data>> &kv) {
        auto discard = [](Qwen4ExpModel &rank, const auto &local) {
            for (const auto &pair : local) {
                if (!pair.first.kvMemCache) continue;
                std::lock_guard<std::mutex> lock(rank.prefixCacheMutex);
                auto &records = rank.prefixSnapshots;
                records.erase(std::remove_if(records.begin(), records.end(), [&](const auto &s) {
                    return s->tiered && s->tiered->SharedBacking() == pair.first.kvMemCache.get();
                }), records.end());
                break;
            }
        };
        if (!threadTpState) return discard(*this, kv);
        auto &tp = *threadTpState;
        std::lock_guard<std::mutex> guard(tp.forwardMutex);
        auto it = tp.caches.find(&kv.front().first);
        if (it == tp.caches.end() || !it->second) return;
        auto &cache = *it->second;
        for (size_t r = 0; r < tp.ranks.size(); ++r)
            discard(*tp.ranks[r], r == 0 && !cache.ownsRankZero ? kv : cache.ranks[r]);
    }

    bool Qwen4ExpModel::ClaimKvMemPrefixLane(const Data *key, const std::shared_ptr<PrefixSnapshot> &snapshot) {
        if (!servingCache || servingCache->kvPrefixOwners.empty()) return true;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        auto &owners = servingCache->kvPrefixOwners;
        auto owned = std::find(owners.begin(), owners.end(), key);
        int lane = -1;
        if (snapshot) {
            if (!snapshot->tiered || snapshot->tiered->lane < 0) return false;
            lane = snapshot->tiered->lane;
            if (size_t(lane) >= owners.size() || owners[lane] || owned != owners.end() ||
                std::find(prefixSnapshots.begin(), prefixSnapshots.end(), snapshot) == prefixSnapshots.end())
                return false;
        } else {
            if (owned != owners.end()) return true;
            // Prefer an empty lane, then the least recently used idle lane.
            std::vector<long long> last(owners.size(), 0);
            for (const auto &s : prefixSnapshots)
                if (s->tiered && size_t(s->tiered->lane) < last.size())
                    last[s->tiered->lane] = std::max(last[s->tiered->lane], s->timestamp);
            for (int i = 0; i < int(owners.size()); ++i)
                if (!owners[i] && (lane < 0 || last[i] < last[lane])) lane = i;
            if (lane < 0) return false;
        }
        owners[lane] = key;
        prefixSnapshots.erase(std::remove_if(prefixSnapshots.begin(), prefixSnapshots.end(),
            [&](const auto &s) {
                return s->tiered && s->tiered->lane == lane && (!snapshot || s->cachedLen > snapshot->cachedLen);
            }), prefixSnapshots.end());
        return true;
    }

    void Qwen4ExpModel::ReleaseKvMemPrefixLane(const Data *key, bool discard) {
        if (!servingCache || servingCache->kvPrefixOwners.empty()) return;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        auto &owners = servingCache->kvPrefixOwners;
        auto it = std::find(owners.begin(), owners.end(), key);
        if (it == owners.end()) return;
        *it = nullptr;
        if (discard) {
            int lane = int(it - owners.begin());
            prefixSnapshots.erase(std::remove_if(prefixSnapshots.begin(), prefixSnapshots.end(),
                [lane](const auto &s) { return s->tiered && s->tiered->lane == lane; }), prefixSnapshots.end());
        }
    }

    // Each rank owns its backing. On rewind, discard just the checkpoints
    // whose rows the next append can overwrite. Private copies stay valid.
    void Qwen4ExpModel::RetireKvMemSuffix(int length) {
        if (!kvMemConfig.enabled || maxBatch != 1) return;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        prefixSnapshots.erase(std::remove_if(prefixSnapshots.begin(), prefixSnapshots.end(),
            [length](const auto &s) { return s->tiered && s->cachedLen > length; }), prefixSnapshots.end());
        // Drop every old layer before allocating the first new one. Waiting
        // until Reset() temporarily pins both indices across a cold turn.
        if (!length && servingCache)
            for (auto &kv : servingCache->kvMemStorage) kv.second->prefixIndex.reset();
    }

    bool Qwen4ExpModel::CanCloneMtpPrefixState(
            const MtpRuntimeState &source, int cachedLen) const {
        if (threadTpRank > 0 && threadTpOwner && threadTpOwner->hasDFlash)
            return true; // Only rank zero owns draft weights and KV.
        if (source.dflashSession) {
            const auto &draft = source.dflashSession->proposal;
            if (source.dflashSession->spine)
                return cachedLen > 0 && draft.committedTokens == cachedLen &&
                       !source.dflashSession->spine->boundary.dims.empty();
            return cachedLen > 0 && draft.committedTokens == cachedLen && !draft.draftKeyValues.empty() &&
                std::all_of(draft.draftKeyValues.begin(), draft.draftKeyValues.end(), [&](const auto &kv) {
                    return kv.first.dims.size() == 3 && kv.first.dims == kv.second.dims &&
                           kv.first.dims[1] > 0 && kv.first.dims[1] <= cachedLen;
                });
        }
        const int expectedMtpLength = std::max(0, cachedLen - 1);
        const auto cacheLength = [](const Data &cache) {
            return cache.dims.size() > 1 ? cache.dims[1] : 0;
        };
        return cachedLen > 0 && source.hasDeferredTargetHidden &&
            !source.deferredPosition.empty() &&
            source.deferredTargetHidden.dims ==
                std::vector<int>({1, 1, this->hcCount * this->embed_dim}) &&
            cacheLength(source.key) == expectedMtpLength &&
            cacheLength(source.value) == expectedMtpLength &&
            source.proposals.empty() && source.pendingOutputTokens.empty();
    }

    std::shared_ptr<Qwen4ExpModel::MtpRuntimeState>
    Qwen4ExpModel::CloneMtpPrefixState(
            const MtpRuntimeState &source, int cachedLen) const {
        // The live MTP boundary is validated before saving. A tiered snapshot
        // stores the draft KV separately from its recurrent state.
        const bool tiered = kvMemConfig.enabled;
        if (!tiered && !CanCloneMtpPrefixState(source, cachedLen)) {
            return nullptr;
        }

        std::shared_ptr<MtpRuntimeState> cloned =
            std::make_shared<MtpRuntimeState>(engineOptions.mtp);
        if (threadTpRank > 0 && threadTpOwner && threadTpOwner->hasDFlash) return cloned;
        if (source.dflashSession) {
            cloned->dflashSession = std::make_shared<QwenDFlashSession>(source.dflashSession->spine != nullptr);
            auto &dst = cloned->dflashSession->proposal;
            const auto &src = source.dflashSession->proposal;
            dst.committedTokens = src.committedTokens;
            if (source.dflashSession->spine) {
                cloned->dflashSession->spine->boundary.CopyFrom(source.dflashSession->spine->boundary);
                return cloned;
            }
            dst.draftKeyValues.resize(src.draftKeyValues.size());
            for (size_t i = 0; i < src.draftKeyValues.size(); ++i) {
                if (!Qwen4CopyCompactCacheTensor(src.draftKeyValues[i].first, dst.draftKeyValues[i].first) ||
                    !Qwen4CopyCompactCacheTensor(src.draftKeyValues[i].second, dst.draftKeyValues[i].second)) return nullptr;
            }
            return cloned;
        }
        if (!tiered && (!Qwen4CopyCompactCacheTensor(
                source.key, cloned->key, true) ||
            !Qwen4CopyCompactCacheTensor(
                source.value, cloned->value, true))) {
            return nullptr;
        }
        cloned->deferredTargetHidden.CopyFrom(
            source.deferredTargetHidden);
        cloned->deferredPosition = source.deferredPosition;
        cloned->hasDeferredTargetHidden = true;

        const RequestState &sourceAttention = source.attentionState;
        RequestState &clonedAttention = cloned->attentionState;
        clonedAttention.hasMultimodalInput = sourceAttention.hasMultimodalInput;
        clonedAttention.scalarMediaDecode = sourceAttention.scalarMediaDecode;
        clonedAttention.servingCache = sourceAttention.servingCache;
        clonedAttention.causalServingCache = sourceAttention.causalServingCache;
        clonedAttention.indexerRawKeys = sourceAttention.indexerRawKeys;
        clonedAttention.indexerPositions = sourceAttention.indexerPositions;
        clonedAttention.indexerBlockKeys = sourceAttention.indexerBlockKeys;
        clonedAttention.geometricCacheGrowthReadyLayers =
            sourceAttention.geometricCacheGrowthReadyLayers;
        const auto index = sourceAttention.indexerBlockKeyTensors.find(block_cnt);
        const bool paged = index != sourceAttention.indexerBlockKeyTensors.end() &&
            index->second && Qwen4IsPagedIndex(*index->second);
        if (!Qwen4CopyCompactQsaTensorMap(
                sourceAttention.indexerTailKeyTensors,
                clonedAttention.indexerTailKeyTensors) ||
            !Qwen4CopyCompactQsaTensorMap(
                sourceAttention.indexerTailPositionTensors,
                clonedAttention.indexerTailPositionTensors) ||
            (!paged && !tiered && !Qwen4CopyCompactQsaTensorMap(
                sourceAttention.indexerBlockKeyTensors,
                clonedAttention.indexerBlockKeyTensors))) {
            return nullptr;
        }
        if (paged)
            Qwen4BindPagedIndex(cloned->key, cloned->key.dims[1], PagedIndexTokenLimit(), clonedAttention.indexerBlockKeyTensors[block_cnt]);
        return cloned;
    }

    // Host QSA appends raw rows and completes immutable compression groups. The
    // visual positions are interleaved T/H/W here, unlike the model input tensor.
    bool Qwen4ExpModel::TruncateMultimodalHostQsa(RequestState &state, int layer, int length) {
        if (!state.hasMultimodalInput) return false;
        auto pos = state.indexerPositions.find(layer);
        if (pos == state.indexerPositions.end() || pos->second.empty()) return false;
        auto &keys = state.indexerRawKeys.at(layer);
        auto &blocks = state.indexerBlockKeys.at(layer);
        Q4Check(pos->second.size() >= size_t(length) * 3 &&
            keys.size() >= size_t(length) * indexerHeadDim &&
            blocks.size() >= size_t(length / indexerCompressRatio) * indexerHeadDim,
            "Incomplete multimodal host QSA history.");
        pos->second.resize(size_t(length) * 3);
        keys.resize(size_t(length) * indexerHeadDim);
        blocks.resize(size_t(length / indexerCompressRatio) * indexerHeadDim);
        return true;
    }

    void Qwen4ExpModel::CaptureRequestRuntimeCheckpoint(
            RequestState &state,
            const std::map<int, int> &qsaLengths,
            RequestRuntimeCheckpoint &checkpoint,
            Qwen4RuntimeTensorCopies *pendingCopies) {
        Qwen4RuntimeTensorCopies localCopies;
        auto &copies = pendingCopies ? *pendingCopies : localCopies;
        checkpoint.previousToken1 = state.previousToken1;
        checkpoint.previousToken2 = state.previousToken2;
        // CUDA PLE restores from the two device histories below.  Its host
        // image is deliberately lazy and can be rematerialized at a snapshot
        // or device-fallback boundary.
        checkpoint.convHistory.clear();
        checkpoint.pleConvHistoryIndex = state.pleConvHistoryIndex;
        Qwen4CopyRuntimeTensor(
            state.pleConvHistoryTensors[0],
            checkpoint.pleConvHistoryTensors[0], &copies);
        Qwen4CopyRuntimeTensor(
            state.pleConvHistoryTensors[1],
            checkpoint.pleConvHistoryTensors[1], &copies);
        // Completed QSA groups stay in their existing storage (paged on GPU
        // for serving). Checkpoint just the incomplete group and its length;
        // copying every history to std::vector here would synchronize all
        // full-attention layers and move tens of MiB per verifier round.
        checkpoint.indexerRawKeys.clear();
        checkpoint.indexerPositions.clear();
        checkpoint.indexerBlockKeys.clear();
        checkpoint.indexerLengths = qsaLengths;
        Qwen4CopyRuntimeTensorMap(
            state.indexerTailKeyTensors,
            checkpoint.indexerTailKeyTensors, &copies);
        Qwen4CopyRuntimeTensorMap(
            state.indexerTailPositionTensors,
            checkpoint.indexerTailPositionTensors, &copies);
        // A short prompt can take the host QSA fallback before mixed MTP
        // switches its verifier to CUDA. Preserve only that fallback's
        // incomplete group (at most compression_ratio - 1 rows), so rollback
        // remains exact without copying the completed history.
        for (const auto &item : qsaLengths) {
            const int layer = item.first;
            const int length = item.second;
            const int tail = length % this->indexerCompressRatio;
            const auto hostPositions = state.indexerPositions.find(layer);
            if (state.hasMultimodalInput && hostPositions != state.indexerPositions.end() &&
                hostPositions->second.size() == size_t(length) * 3) continue;
            if (tail == 0) {
                continue;
            }
            const auto tailKeys =
                checkpoint.indexerTailKeyTensors.find(layer);
            const auto tailPositions =
                checkpoint.indexerTailPositionTensors.find(layer);
            const bool deviceTailReady =
                tailKeys != checkpoint.indexerTailKeyTensors.end() &&
                tailKeys->second != nullptr &&
                tailKeys->second->dims ==
                    std::vector<int>({tail, this->indexerHeadDim}) &&
                tailPositions !=
                    checkpoint.indexerTailPositionTensors.end() &&
                tailPositions->second != nullptr &&
                tailPositions->second->dims == (state.UsesMediaPositions() ?
                    std::vector<int>{tail, 3} : std::vector<int>{tail});
            if (deviceTailReady) {
                continue;
            }

            auto rawKeys = state.indexerRawKeys.find(layer);
            auto rawPositions = state.indexerPositions.find(layer);
            const size_t requiredKeys =
                (size_t)length * this->indexerHeadDim;
            if (rawKeys == state.indexerRawKeys.end() ||
                rawKeys->second.size() < requiredKeys ||
                rawPositions == state.indexerPositions.end() ||
                rawPositions->second.size() < (size_t)length) {
                MaterializeQsaHostHistory(layer, length, state);
                rawKeys = state.indexerRawKeys.find(layer);
                rawPositions = state.indexerPositions.find(layer);
            }
            Q4Check(
                rawKeys != state.indexerRawKeys.end() &&
                rawKeys->second.size() >= requiredKeys &&
                rawPositions != state.indexerPositions.end() &&
                rawPositions->second.size() >= (size_t)length,
                "Qwen4-Exp MTP cannot checkpoint its host QSA tail.");
            const size_t keyBegin =
                (size_t)(length - tail) * this->indexerHeadDim;
            std::shared_ptr<Data> fallbackTailKeys =
                std::make_shared<Data>(
                    DataType::FLOAT32,
                    std::vector<int>({tail, this->indexerHeadDim}),
                    std::vector<float>(
                        rawKeys->second.begin() + keyBegin,
                        rawKeys->second.begin() + requiredKeys));
            std::shared_ptr<Data> fallbackTailPositions =
                std::make_shared<Data>(
                    DataType::FLOAT32,
                    std::vector<int>({tail}),
                    std::vector<float>(
                        rawPositions->second.begin() + length - tail,
                        rawPositions->second.begin() + length));
            checkpoint.indexerTailKeyTensors[layer] =
                std::move(fallbackTailKeys);
            checkpoint.indexerTailPositionTensors[layer] =
                std::move(fallbackTailPositions);
        }
        // Compressed QSA rows are append-only. Keep the storage identity and
        // restore its logical row count instead of copying every historical
        // block into the checkpoint. Newly appended rows never overwrite the
        // committed prefix.
        checkpoint.indexerBlockKeyTensors =
            state.indexerBlockKeyTensors;
        checkpoint.geometricCacheGrowthReadyLayers =
            state.geometricCacheGrowthReadyLayers;
        checkpoint.processedTokens = state.processedTokens;
        if (!pendingCopies) copies.Copy();
    }

    void Qwen4ExpModel::RestoreRequestRuntimeCheckpoint(
            RequestState &state,
            const RequestRuntimeCheckpoint &checkpoint,
            bool restoreQsa,
            bool synchronize) {
        Qwen4RuntimeTensorCopies copies;
        if (restoreQsa) {
            // A speculative draft advances this mirror by only a few rows
            // before rolling back to its committed checkpoint. Keep the
            // pinned allocation and restore its logical prefix in place;
            // destroying it here made every verifier round pay one large
            // cudaFreeHost/cudaHostAlloc pair.
            for (auto transfer = state.indexerHostMirrorTransfers.begin();
                 transfer != state.indexerHostMirrorTransfers.end();) {
                const auto length = checkpoint.indexerLengths.find(
                    transfer->first);
                if (transfer->second == nullptr ||
                    length == checkpoint.indexerLengths.end()) {
                    transfer = state.indexerHostMirrorTransfers.erase(
                        transfer);
                    continue;
                }
                const int completedRows =
                    length->second /
                    this->indexerCompressRatio *
                    this->indexerCompressRatio;
                transfer->second->Rollback(completedRows);
                ++transfer;
            }
        }
        state.previousToken1 = checkpoint.previousToken1;
        state.previousToken2 = checkpoint.previousToken2;
        state.convHistory = checkpoint.convHistory;
        state.pleConvHistoryIndex = checkpoint.pleConvHistoryIndex;
        Qwen4CopyRuntimeTensor(
            checkpoint.pleConvHistoryTensors[0],
            state.pleConvHistoryTensors[0], &copies);
        Qwen4CopyRuntimeTensor(
            checkpoint.pleConvHistoryTensors[1],
            state.pleConvHistoryTensors[1], &copies);
        if (restoreQsa) {
            if (state.hasMultimodalInput) {
                for (const auto &item : checkpoint.indexerLengths)
                    TruncateMultimodalHostQsa(state, item.first, item.second);
            } else {
                state.indexerRawKeys = checkpoint.indexerRawKeys;
                state.indexerPositions = checkpoint.indexerPositions;
                state.indexerBlockKeys = checkpoint.indexerBlockKeys;
            }
            Qwen4CopyRuntimeTensorMap(
                checkpoint.indexerTailKeyTensors,
                state.indexerTailKeyTensors, &copies);
            Qwen4CopyRuntimeTensorMap(
                checkpoint.indexerTailPositionTensors,
                state.indexerTailPositionTensors, &copies);
            state.indexerBlockKeyTensors =
                checkpoint.indexerBlockKeyTensors;
            for (const auto &item : checkpoint.indexerLengths) {
                auto blocks = state.indexerBlockKeyTensors.find(
                    item.first);
                if (blocks != state.indexerBlockKeyTensors.end() &&
                    blocks->second != nullptr) {
                    blocks->second->Resize({
                        item.second / this->indexerCompressRatio,
                        this->indexerHeadDim});
                }
            }
            state.geometricCacheGrowthReadyLayers =
                checkpoint.geometricCacheGrowthReadyLayers;
        }
        state.processedTokens = checkpoint.processedTokens;
        copies.Copy(synchronize);
    }

    void Qwen4ExpModel::EnsureTargetRecurrentStorage(std::vector<std::pair<Data, Data>> &cache,
                                                     TargetRuntimeCheckpoint &checkpoint) {
        if (!checkpoint.deferredRecurrentStorage) return;
        // The indirect GDN verifier records rank-one updates and preserves the
        // live recurrent matrix. A verifier that writes its candidate matrix
        // out of place needs a separate destination before its first launch.
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (IsLinearAttentionLayer(layer))
                Qwen4CopyLinearState(cache[layer].second, checkpoint.linearSecond[layer]);
        }
        checkpoint.deferredRecurrentStorage = false;
    }

    void Qwen4ExpModel::CaptureTargetRuntimeCheckpoint(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state,
            TargetRuntimeCheckpoint &checkpoint,
            bool synchronize,
            bool captureLinearRecurrent,
            bool commitRecurrent) {
        Q4Check(!commitRecurrent || !captureLinearRecurrent,
            "Qwen4-Exp cannot overwrite a recurrent result while committing it.");
        if (checkpoint.transfer) {
            for (auto &item : checkpoint.transfer->devices) {
                if (item.second && item.second->pending) item.second->Synchronize();
            }
        }
        if (captureLinearRecurrent && state.deferredLinearCommitted > 0) {
            FlushDeferredLinearCommit(state, pastKeyValues);
        }
        if (captureLinearRecurrent) checkpoint.deferredRecurrentStorage = false;
        checkpoint.keyLengths.assign(this->block_cnt, 0);
        checkpoint.valueLengths.assign(this->block_cnt, 0);
        checkpoint.linearFirst.resize(this->block_cnt);
        checkpoint.linearSecond.resize(this->block_cnt);
        Qwen4RuntimeTensorCopies copies;
        auto captureLinearState = [&](Data &destination,
                                      const Data &source) {
            if (!copies.AddLinear(destination, source)) {
                destination.CopyFrom(source);
                return;
            }
            destination.isKVCache = source.isKVCache;
            destination.isLinearAttention = source.isLinearAttention;
            destination.isLinearAttentionTransposed =
                source.isLinearAttentionTransposed;
            destination.cacheUid = source.cacheUid;
            destination.strides = source.strides;
            destination.expansionDims = source.expansionDims;
            destination.expansionSize = source.expansionSize;
            destination.expansionBytes = source.expansionBytes;
        };
        std::map<int, int> qsaLengths;
        for (int layer = 0; layer < this->block_cnt; layer++) {
            Data &first = pastKeyValues[layer].first;
            Data &second = pastKeyValues[layer].second;
            if (this->IsLinearAttentionLayer(layer)) {
                // The verifier wrote the candidate state out of place. Its
                // accepted result and the next convolution/PLE/QSA checkpoint
                // are independent copies; submit one batch on each device.
                if (commitRecurrent) {
                    const Data &result = checkpoint.linearSecond[layer];
                    Q4Check(!result.dims.empty(),
                        "Qwen4-Exp MTP recurrent result is incomplete.");
                    if (!copies.AddLinear(second, result))
                        Qwen4CopyLinearState(result, second);
                }
                captureLinearState(checkpoint.linearFirst[layer], first);
                if (captureLinearRecurrent) {
                    captureLinearState(
                        checkpoint.linearSecond[layer], second);
                }
                continue;
            }
            checkpoint.keyLengths[layer] =
                first.dims.size() > 1 ? first.dims[1] : 0;
            checkpoint.valueLengths[layer] =
                second.dims.size() > 1 ? second.dims[1] : 0;
            qsaLengths[layer] = checkpoint.keyLengths[layer];
            // The target checkpoint lives no longer than the reference to this
            // request's slot. Reserve the rollback tail alongside its live tail.
            if (state.causalServingCache && state.servingCache && Qwen4IsPagedKV(first)) {
                auto &meta = state.servingCache->pageMetadata[layer];
                auto keys = state.indexerTailKeyTensors.find(layer);
                auto pos = state.indexerTailPositionTensors.find(layer);
                if (meta && first.cudaDataBorrowed && keys != state.indexerTailKeyTensors.end() &&
                    pos != state.indexerTailPositionTensors.end() && keys->second && pos->second) {
                    const int ratio = indexerCompressRatio;
                    auto *live = static_cast<float*>(first.cudaData) + 2 * first.pagedKVCacheData->maxPages;
                    if (keys->second->cudaData == live) {
                        auto *backup = live + ratio * (indexerHeadDim + 3);
                        const int rows = keys->second->dims[0];
                        const int axes = pos->second->dims.size() == 1 ? 1 : pos->second->dims[1];
                        Qwen4BindIndexTail(checkpoint.request.indexerTailKeyTensors[layer], backup, *meta,
                                           rows, indexerHeadDim, ratio, false);
                        Qwen4BindIndexTail(checkpoint.request.indexerTailPositionTensors[layer],
                                           backup + ratio * indexerHeadDim, *meta, rows, axes, ratio, false);
                    }
                }
            }
        }
        CaptureRequestRuntimeCheckpoint(
            state, qsaLengths, checkpoint.request, &copies);
        // Serving publishes all participating per-thread streams before a
        // different scheduler worker can consume the request. Callers without
        // that boundary retain the explicit completion guarantee.
        const bool hasDFlashOrTp = HasDFlashDraft();
        synchronize = synchronize ||
            (state.servingSlot == nullptr && !hasDFlashOrTp && copies.devices.size() > 1);
        if (!synchronize && (state.servingSlot != nullptr || hasDFlashOrTp) && !copies.devices.empty()) {
            if (!checkpoint.transfer)
                checkpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            checkpoint.transfer->Submit(copies);
            return;
        }
        copies.Copy(synchronize);
    }

    bool Qwen4ExpModel::TryCommitPLEPrefix(
            RequestState &state, const Data &normalized,
            const std::vector<int> &tokens, int count) {
        const int channels = this->hcCount * this->embed_dim;
        const int historyLength = (this->pleConvKernel - 1) * this->ngramSize;
        if (count <= 0 || (size_t)count > tokens.size() || historyLength <= 0 ||
            normalized.dataDevice != DataDevice::CUDA ||
            normalized.dataType != DataType::FLOAT32 ||
            normalized.cudaData == nullptr || normalized.dims.size() != 3 ||
            normalized.dims[0] != 1 || normalized.dims[1] < count ||
            normalized.dims[2] != channels || normalized.dataDeviceIds.size() != 1 ||
            (state.pleConvHistoryIndex != 0 && state.pleConvHistoryIndex != 1)) {
            return false;
        }
        for (const auto &history : state.pleConvHistoryTensors) {
            if (history == nullptr || history->dataDevice != DataDevice::CUDA ||
                history->dataType != DataType::FLOAT32 ||
                history->dataDeviceIds != normalized.dataDeviceIds ||
                history->dims != std::vector<int>({historyLength, channels}) ||
                history->cudaData == nullptr) {
                return false;
            }
        }
        const int nextIndex = 1 - state.pleConvHistoryIndex;
        const auto *oldHistory = reinterpret_cast<const uint8_t *>(
            state.pleConvHistoryTensors[state.pleConvHistoryIndex]->cudaData);
        auto *newHistory = reinterpret_cast<uint8_t *>(
            state.pleConvHistoryTensors[nextIndex]->cudaData);
        if (oldHistory == newHistory) return false;
        // Match Qwen4PLEUpdateHistoryKernel: retain the last historyLength
        // rows of [checkpoint history, accepted normalized input]. Both
        // copies read immutable buffers and write disjoint destinations.
        const size_t rowBytes = (size_t)channels * sizeof(float);
        const int newRows = std::min(count, historyLength);
        const int retained = historyLength - newRows;
        void *destinations[] = {newHistory, newHistory + retained * rowBytes};
        const void *sources[] = {
            oldHistory + newRows * rowBytes,
            reinterpret_cast<const uint8_t *>(normalized.cudaData) +
                (count - newRows) * rowBytes};
        const size_t sizes[] = {retained * rowBytes, newRows * rowBytes};
        Qwen4CudaDeviceGuard deviceGuard(normalized.dataDeviceIds);
        if (!Q4CudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                destinations, sources, sizes, 2)) return false;
        state.pleConvHistoryIndex = nextIndex;
        int previous1 = state.previousToken1 < 0 ? this->eosToken : state.previousToken1;
        int previous2 = state.previousToken2 < 0 ? this->eosToken : state.previousToken2;
        for (int i = 0; i < count; i++) {
            if (tokens[i] == this->eosToken) {
                previous1 = previous2 = this->eosToken;
            } else {
                previous2 = previous1;
                previous1 = tokens[i];
            }
        }
        state.previousToken1 = previous1;
        state.previousToken2 = previous2;
        state.processedTokens.insert(state.processedTokens.end(),
                                     tokens.begin(), tokens.begin() + count);
        return true;
    }

    void Qwen4ExpModel::PrepareTargetCommitPlan(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            TargetVerificationCapture &capture) {
        if (!capture.commitPlan) capture.commitPlan = std::make_shared<Qwen4TargetCommitPlan>();
        auto &plan = *capture.commitPlan;
        plan.ready = false;
        plan.submittedPrefix = 0;
        plan.checkpoint = capture.runtimeCheckpoint;
        plan.rows = std::numeric_limits<int>::max();
        for (auto &group : plan.groups) {
            group.second.items.clear(); group.second.updates.clear(); group.second.layers.clear();
        }
        auto *checkpoint = capture.runtimeCheckpoint;
        if (!checkpoint) return;
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer) || layer >= (int)capture.linearUpdates.size() ||
                layer >= (int)capture.linearConvInputs.size() || layer >= (int)checkpoint->linearFirst.size()) continue;
            const Data &updates = capture.linearUpdates[layer];
            if (updates.dataDevice != CUDA || updates.dims.size() != 4 || !updates.cudaData ||
                updates.dataDeviceIds.size() != 1) continue;
            auto &group = plan.groups[updates.dataDeviceIds.front()];
            group.items.push_back({&capture.linearConvInputs[layer], &checkpoint->linearFirst[layer],
                &pastKeyValues[layer].second, &updates, &pastKeyValues[layer].first, &pastKeyValues[layer].second});
            group.layers.push_back(layer);
            plan.rows = std::min(plan.rows, updates.dims[1]);
        }
        for (auto &item : plan.groups) {
            Qwen4CudaDeviceGuard guard({item.first});
            auto &group = item.second;
            if (!Q4CudaQwen4PrepareLinearUpdates(group.items, 1, group.updates)) {
                group.updates.clear(); group.layers.clear();
            }
        }
        plan.ready = true;
    }

    void Qwen4ExpModel::FlushDeferredLinearCommit(RequestState &state,
            std::vector<std::pair<Data, Data>> &pastKeyValues) {
        if (state.deferredLinearCommitted <= 0) return;
        const int committed = state.deferredLinearCommitted;
        const int slot = state.deferredLinearPendingSlot;
        Q4Check(slot >= 0 && slot < 2 && state.deferredLinearUpdates[slot].size() >= size_t(block_cnt) &&
                        pastKeyValues.size() >= size_t(block_cnt), "Qwen4 deferred recurrent state is incomplete.");
        const int device = state.deferredLinearDevice >= 0 ? state.deferredLinearDevice : Q4CudaGetDevice();
        Qwen4CudaDeviceGuard guard({device});
        std::vector<Q4CudaQwen4LinearUpdate> prepared;
        prepared.reserve(block_cnt);
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer)) continue;
            Data &s = pastKeyValues[layer].second;
            const Data &u = state.deferredLinearUpdates[slot][layer];
            Q4Check(s.dataDevice == CUDA && s.cudaData && u.dataDevice == CUDA && u.cudaData &&
                            s.dataDeviceIds == u.dataDeviceIds && (s.dataDeviceIds.empty() || s.dataDeviceIds.front() == device) &&
                            s.dataType == FLOAT32 && u.dataType == FLOAT32 && s.dims.size() == 4 && u.dims.size() == 4 &&
                            s.dims[2] == 128 && s.dims[3] == 128 && u.dims[0] == s.dims[0] && u.dims[1] >= committed &&
                            u.dims[2] == s.dims[1] && u.dims[3] == 257, "Qwen4 deferred recurrent update has an invalid layout.");
            Q4CudaQwen4LinearUpdate item{};
            item.recurrentCheckpoint = static_cast<const float *>(s.cudaData);
            item.updates = static_cast<const float *>(u.cudaData);
            item.recurrentState = static_cast<float *>(s.cudaData);
            item.batch = s.dims[0];
            item.heads = s.dims[1];
            item.rows = u.dims[1];
            prepared.push_back(item);
        }
        if (!prepared.empty()) {
            Q4CudaQwen4LaunchLinearUpdates(prepared, committed, nullptr, 2 /* recurrentOnly */);
        }
        state.deferredLinearCommitted = 0;
    }

    void Qwen4ExpModel::FinishTargetVerification(const Data &ids, const Data &positions,
            const std::vector<int> &tokens, int committed, std::vector<std::pair<Data, Data>> &cache,
            RequestState &state, bool synchronizeRollback) {
        auto &mtp = *state.mtpState;
        const bool allAccepted = committed == (int)tokens.size();
        const bool usedDeferred = mtp.targetCapture.usedDeferredLinearCommit &&
            !mtp.targetCapture.linearUpdates.empty() &&
            state.deferredLinearUpdates[mtp.targetCapture.usedDeferredLinearSlot].size() == size_t(block_cnt);
        const bool canDeferRecurrent = !synchronizeRollback && usedDeferred;
        if (!allAccepted) {
            const bool hasDFlashOrTp = HasDFlashDraft();
            if (!synchronizeRollback && (state.servingSlot != nullptr || hasDFlashOrTp) &&
                !mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
            CommitTargetVerificationPrefix(ids, positions, tokens, committed, cache, state,
                mtp.targetCheckpoint, mtp.targetCapture, synchronizeRollback);
        }
        else if (usedDeferred) {
            state.deferredLinearPendingSlot = mtp.targetCapture.usedDeferredLinearSlot;
            state.deferredLinearSlot = 1 - state.deferredLinearPendingSlot;
            state.deferredLinearCommitted = committed;
            state.deferredLinearDevice = Q4CudaGetDevice();
            if (!canDeferRecurrent) {
                FlushDeferredLinearCommit(state, cache);
                Q4CudaSyncCurrentThreadStream();
            }
        }
        // An out-of-place verifier leaves the full candidate state in the checkpoint.
        // Publish it on full acceptance before either draft algorithm starts its next round.
        // When deferred recurrent commit is active, nextState was skipped; recurrent state
        // commits inside the next verify graph (or via FlushDeferredLinearCommit).
        CaptureTargetRuntimeCheckpoint(cache, state, mtp.targetCheckpoint, false, false,
            allAccepted && !usedDeferred && mtp.targetCapture.runtimeCheckpoint == &mtp.targetCheckpoint);
        mtp.targetCheckpointPrepared = true;
    }

    void Qwen4ExpModel::CommitTargetVerificationPrefix(
            const Data &candidateIds,
            const Data &candidatePositionIds,
            const std::vector<int> &candidateTokens,
            int committedInputs,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state,
            const TargetRuntimeCheckpoint &checkpoint,
            TargetVerificationCapture &capture,
            bool synchronize) {
        Q4Check(
            committedInputs > 0 && candidateIds.dims.size() == 2 &&
            candidatePositionIds.dims.size() == 2 &&
            committedInputs <= candidateIds.dims[1] &&
            committedInputs <= candidatePositionIds.dims[1],
            "Qwen4-Exp MTP received an invalid committed prefix.");

        const int previousQsaLength =
            checkpoint.keyLengths[this->kvCacheId];
        const int committedQsaLength =
            previousQsaLength + committedInputs;
        const int candidateQsaLength =
            previousQsaLength + candidateIds.dims[1];
        const bool rollbackQsaBlock =
            committedQsaLength / this->indexerCompressRatio !=
            candidateQsaLength / this->indexerCompressRatio;
        const int positionWidth = state.UsesMediaPositions() ? 3 : 1;
        auto tailPositionShape = [positionWidth](int rows) {
            return positionWidth == 3 ? std::vector<int>{rows, 3} : std::vector<int>{rows};
        };
        Data committedPositions;
        if (rollbackQsaBlock) {
            if (candidatePositionIds.dataDevice == CUDA && candidatePositionIds.cudaData &&
                candidatePositionIds.dataType == FLOAT32 && !candidatePositionIds.multiDeviceData &&
                candidatePositionIds.dims[0] == 1 && candidatePositionIds.strides.size() == 2 &&
                candidatePositionIds.strides[1] == 1) {
                Qwen4BorrowCudaStorage(committedPositions, candidatePositionIds);
                committedPositions.Resize({1, committedInputs});
            } else
            if (candidatePositionIds.dataDevice == CPU && candidatePositionIds.cpuData &&
                candidatePositionIds.dataType == FLOAT32 && candidatePositionIds.dims.size() == 2 &&
                candidatePositionIds.dims[0] == 1 && candidatePositionIds.dims[1] >= committedInputs) {
                committedPositions.dataType = DataType::FLOAT32;
                committedPositions.UpdateUnitSize();
                committedPositions.Resize({1, committedInputs});
                committedPositions.Allocate();
                std::memcpy(committedPositions.cpuData, candidatePositionIds.cpuData,
                            size_t(committedInputs) * sizeof(float));
            } else {
                Split(candidatePositionIds, 1, 0, committedInputs, committedPositions);
            }
        }
        if (rollbackQsaBlock && positionWidth == 3) {
            // Candidate tokens are generated text. The ordinary paged append broadcasts
            // their scalar M-RoPE coordinate to all axes of the persisted QSA tail.
            Data cpu(committedPositions);
            cpu.ToDevice(CPU);
            const auto *values = reinterpret_cast<const float *>(cpu.cpuData);
            std::vector<float> rows(committedInputs * 3);
            for (int row = 0; row < committedInputs; ++row)
                for (int axis = 0; axis < 3; ++axis)
                    rows[row * 3 + axis] = values[(cpu.dims[0] == 3 ? axis * committedInputs : 0) + row];
            committedPositions.CopyFrom(Data(FLOAT32, {committedInputs, 3}, rows));
        }
        Qwen4RuntimeTensorCopies qsaCopies;
        QsaHostMirrorTransfer::Batch qsaMirrorBatch;
        // Batched copies are submitted after all layers. Keep fallback-owned
        // sources alive until then, as well as the borrowed fast-path views.
        struct QsaRollbackSources {
            Data keys, positions, baseKeys, basePositions;
        };
        std::map<int, QsaRollbackSources> qsaSources;
        std::map<int, Data> qsaDevicePositions;
        if (rollbackQsaBlock) {
            struct QsaPosAsyncStage {
                Data dev;
                float *pinned = nullptr;
                ~QsaPosAsyncStage() { if (pinned) fastq4::memory::unstage(pinned); }
            };
            static thread_local std::map<int, QsaPosAsyncStage> qsaPosStageMap;
            // Stage shared position IDs before recurrent replay without blocking default-stream copies.
            for (const auto &item : capture.qsaRawKeys) {
                const Data &keys = item.second;
                if (keys.dataDevice != CUDA || keys.dataDeviceIds.size() != 1) continue;
                const int device = keys.dataDeviceIds.front();
                auto &positions = qsaDevicePositions[device];
                if (!positions.dims.empty()) continue;
                if (committedPositions.dataDevice == CUDA &&
                    committedPositions.dataDeviceIds == std::vector<int>{device}) {
                    Qwen4BorrowCudaStorage(positions, committedPositions);
                } else if (committedPositions.dataDevice == CPU && committedPositions.cpuData &&
                           committedPositions.dataType == FLOAT32 && positionWidth == 1 && committedInputs <= 64) {
                    Qwen4CudaDeviceGuard posGuard({device});
                    auto &stage = qsaPosStageMap[device];
                    if (!stage.pinned) {
                        stage.pinned = static_cast<float *>(fastq4::memory::stage(64 * sizeof(float)));
                    }
                    if (stage.dev.dataDevice != CUDA || stage.dev.dataType != FLOAT32 ||
                        stage.dev.dataDeviceIds != std::vector<int>{device} || !stage.dev.cudaData ||
                        stage.dev.expansionBytes < 64 * sizeof(float)) {
                        stage.dev.FreeSpace();
                        stage.dev.dataDevice = CUDA;
                        stage.dev.dataDeviceIds = {device};
                        stage.dev.dataType = FLOAT32;
                        stage.dev.UpdateUnitSize();
                        stage.dev.Resize({1, 64});
                        stage.dev.Allocate(false);
                    }
                    if (stage.pinned && stage.dev.cudaData) {
                        std::memcpy(stage.pinned, committedPositions.cpuData,
                                    size_t(committedInputs) * sizeof(float));
                        Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                            stage.dev.cudaData, stage.pinned, size_t(committedInputs) * sizeof(float));
                        Qwen4BorrowCudaStorage(positions, stage.dev);
                        positions.Resize({1, committedInputs});
                    } else {
                        positions.CopyFrom(committedPositions);
                        positions.ToDevice(CUDA, std::vector<int>{device});
                    }
                } else {
                    positions.CopyFrom(committedPositions);
                    positions.ToDevice(CUDA, std::vector<int>{device});
                }
            }
        }
        Qwen4MtpGdnModeGuard mtpGdnMode(true);
        std::vector<int> linearReplayLayers;
        const bool recurrentStatePreserved =
            capture.runtimeCheckpoint == &checkpoint;
        std::vector<const Data *> linearStateCheckpoints(
            this->block_cnt, nullptr);
        std::vector<bool> cudaReplayedLayers(this->block_cnt, false);
        int totalLinearLayers = 0;
        for (int layer = 0; layer < this->block_cnt; ++layer)
            if (this->IsLinearAttentionLayer(layer)) ++totalLinearLayers;
        const bool canDeferRecurrentCommit = !synchronize && capture.usedDeferredLinearCommit &&
            state.deferredLinearUpdates[capture.usedDeferredLinearSlot].size() == size_t(this->block_cnt);
        // Native MTP can commit the convolution on the current rank's
        // stream. The graph consumes the pending recurrent updates.
        const bool localCommit = canDeferRecurrentCommit && !HasDFlashDraft() &&
            UsesNativeMtpServingGraphs();
        auto recordPending = [&](int device) {
            state.deferredLinearPendingSlot = capture.usedDeferredLinearSlot;
            state.deferredLinearSlot = 1 - state.deferredLinearPendingSlot;
            state.deferredLinearCommitted = committedInputs;
            state.deferredLinearDevice = device;
        };
        auto *plan = capture.commitPlan.get();
        if (plan && plan->Matches(&checkpoint, committedInputs)) {
            // Prepared while target verification/sampling was in flight. No
            // live state is touched until the actual accepted prefix is known.
            plan->ready = false;
            for (const auto &entry : plan->groups) {
                const auto &group = entry.second;
                if (group.updates.empty()) continue;
                Qwen4CudaDeviceGuard guard({entry.first});
                const bool hasDFlashOrTp = HasDFlashDraft();
                const bool defer = !synchronize && (state.servingSlot || hasDFlashOrTp) && checkpoint.transfer;
                const bool deferRecurrent = canDeferRecurrentCommit &&
                    (localCommit || ((state.servingSlot || dflash) && checkpoint.transfer)) &&
                    plan->groups.size() == 1 && int(group.layers.size()) == totalLinearLayers;
                if (plan->submittedPrefix) {
                    Q4Check(plan->submittedPrefix == committedInputs && plan->groups.size() == 1,
                        "Qwen4 MTP commit prefix changed during draft execution.");
                } else if (defer) {
                    checkpoint.transfer->QueueLinearUpdates(entry.first, group.updates, committedInputs,
                        deferRecurrent ? 1 : 0);
                } else {
                    Q4CudaQwen4LaunchLinearUpdates(group.updates, committedInputs, nullptr, deferRecurrent ? 1 : 0);
                    if (synchronize || plan->groups.size() > 1) Q4CudaSyncCurrentThreadStream();
                }
                if (deferRecurrent && !plan->submittedPrefix) recordPending(entry.first);
                for (int layer : group.layers) cudaReplayedLayers[layer] = true;
            }
        }
        for (int layer = 0; layer < this->block_cnt; layer++) {
            Data &first = pastKeyValues[layer].first;
            Data &second = pastKeyValues[layer].second;
            if (!this->IsLinearAttentionLayer(layer)) {
                Q4Check(
                    first.dims.size() > 1 && second.dims.size() > 1 &&
                    first.dims[1] >= checkpoint.keyLengths[layer] +
                        committedInputs &&
                    second.dims[1] >= checkpoint.valueLengths[layer] +
                        committedInputs,
                    "Qwen4-Exp MTP full-attention cache is incomplete.");
                Qwen4ResizeKVCache(first, checkpoint.keyLengths[layer] + committedInputs);
                Qwen4ResizeKVCache(second, checkpoint.valueLengths[layer] + committedInputs);
                continue;
            }

            if (cudaReplayedLayers[layer]) {
                linearReplayLayers.push_back(layer);
                continue;
            }
            Q4Check(
                layer < (int)checkpoint.linearFirst.size() &&
                layer < (int)checkpoint.linearSecond.size() &&
                layer < (int)capture.linearConvInputs.size() &&
                layer < (int)capture.linearAlphas.size() &&
                layer < (int)capture.linearBetas.size(),
                "Qwen4-Exp MTP linear replay metadata is incomplete.");
            const Data *linearStateCheckpoint = recurrentStatePreserved
                ? &second : &checkpoint.linearSecond[layer];
            Q4Check(
                !checkpoint.linearFirst[layer].dims.empty() &&
                linearStateCheckpoint != nullptr &&
                !linearStateCheckpoint->dims.empty() &&
                capture.linearConvInputs[layer].dims.size() == 3 &&
                capture.linearConvInputs[layer].dims[1] >= committedInputs &&
                capture.linearAlphas[layer].dims.size() == 3 &&
                capture.linearAlphas[layer].dims[1] >= committedInputs &&
                capture.linearBetas[layer].dims.size() == 3 &&
                capture.linearBetas[layer].dims[1] >= committedInputs,
                "Qwen4-Exp MTP linear-attention replay capture is incomplete.");
            linearStateCheckpoints[layer] = linearStateCheckpoint;
            linearReplayLayers.push_back(layer);
        }

        // Verification already computed each token's rank-one state update.
        // Applying the accepted prefix avoids repeating convolution and the
        // GDN dot products; unsupported captures keep the replay path below.
        std::map<int, std::vector<Q4CudaQwen4LinearCommitItem>> updateGroups;
        std::map<int, std::vector<int>> updateLayers;
        for (int layer : linearReplayLayers) {
            if (cudaReplayedLayers[layer] || layer >= (int)capture.linearUpdates.size()) continue;
            const Data &updates = capture.linearUpdates[layer];
            if (updates.dataDevice != CUDA || updates.dims.size() != 4 || !updates.cudaData ||
                updates.dataDeviceIds.size() != 1) continue;
            const int device = updates.dataDeviceIds.front();
            updateGroups[device].push_back({&capture.linearConvInputs[layer],
                &checkpoint.linearFirst[layer], linearStateCheckpoints[layer], &updates,
                &pastKeyValues[layer].first, &pastKeyValues[layer].second});
            updateLayers[device].push_back(layer);
        }
        for (auto &group : updateGroups) {
            Qwen4CudaDeviceGuard guard({group.first});
            std::vector<Q4CudaQwen4LinearUpdate> prepared;
            if (Q4CudaQwen4PrepareLinearUpdates(group.second, committedInputs, prepared)) {
                const bool hasDFlashOrTp = HasDFlashDraft();
                bool defer = !synchronize && (state.servingSlot != nullptr || hasDFlashOrTp) && checkpoint.transfer;
                for (const auto &item : group.second) {
                    // The immediately following checkpoint capture must reuse
                    // this allocation, so it queues a copy after the update
                    // instead of taking Data::CopyFrom's synchronous fallback.
                    defer = defer && item.convCheckpoint->dataDeviceIds == item.convState->dataDeviceIds &&
                        item.convCheckpoint->GetBytes() == item.convState->GetBytes();
                }
                const bool deferRecurrent = (defer || localCommit) && canDeferRecurrentCommit &&
                    updateGroups.size() == 1 && int(updateLayers[group.first].size()) == totalLinearLayers;
                if (defer) {
                    checkpoint.transfer->QueueLinearUpdates(group.first, std::move(prepared), committedInputs,
                        deferRecurrent ? 1 : 0);
                } else {
                    Q4CudaQwen4LaunchLinearUpdates(prepared, committedInputs, nullptr, deferRecurrent ? 1 : 0);
                    if (synchronize || updateGroups.size() > 1) Q4CudaSyncCurrentThreadStream();
                }
                if (deferRecurrent) recordPending(group.first);
                for (int layer : updateLayers[group.first]) cudaReplayedLayers[layer] = true;
            }
        }
        std::vector<int> fallbackReplayLayers;
        for (int layer : linearReplayLayers)
            if (!cudaReplayedLayers[layer]) fallbackReplayLayers.push_back(layer);
        // A rejected speculative suffix only needs the committed recurrent
        // states; its per-layer GDN output is discarded. Batch independent
        // layers on each CUDA device, including pipeline-parallel placement.
        // Unsupported placements retain the standard operation path below.
        bool cudaReplayCandidate =
            !fallbackReplayLayers.empty() && !GetKVCacheInCPU() &&
            qwen4::SupportsGdnDimensions(head_k_dim, head_v_dim) &&
            this->num_k_heads > 0 && this->num_v_heads > 0 &&
            this->num_v_heads % this->num_k_heads == 0;
        DataType replayInputType = DataType::FLOAT32;
        DataType replayGateType = DataType::FLOAT32;
        bool replayTypesReady = false;
        std::map<int, std::vector<Q4CudaQwen4LinearReplayItem>> replayGroups;
        std::map<int, std::vector<int>> replayLayers;
        if (cudaReplayCandidate) {
            capture.linearReplayOutputs.resize(this->block_cnt);
            capture.linearReplayCoreOutputs.resize(this->block_cnt);
            const int currentDevice = Q4CudaGetDevice();
            int replayDevice = -1;
            auto sameReplayDevice = [&](const Data &data) {
                if (data.dataDevice != DataDevice::CUDA ||
                    data.cudaData == nullptr) {
                    return false;
                }
                const int device = data.dataDeviceIds.empty()
                    ? currentDevice : data.dataDeviceIds[0];
                if (replayDevice < 0) {
                    replayDevice = device;
                }
                return device == replayDevice;
            };
            for (int layer : fallbackReplayLayers) {
                replayDevice = -1;
                const std::string linear = languagePrefix + "layers." +
                    std::to_string(layer) + ".linear_attn.";
                Data &convolved = capture.linearReplayOutputs[layer];
                Data &coreOutput =
                    capture.linearReplayCoreOutputs[layer];
                const Data &convInput = capture.linearConvInputs[layer];
                const Data &alpha = capture.linearAlphas[layer];
                const Data &beta = capture.linearBetas[layer];
                Data &first = pastKeyValues[layer].first;
                Data &second = pastKeyValues[layer].second;
                Data &convWeight =
                    this->weight[linear + "conv1d.weight"];
                Data &aLog = this->weight[linear + "A_log"];
                Data &dtBias = this->weight[linear + "dt_bias"];
                cudaReplayCandidate = cudaReplayCandidate &&
                    sameReplayDevice(convInput) &&
                    sameReplayDevice(alpha) && sameReplayDevice(beta) &&
                    sameReplayDevice(first) && sameReplayDevice(second) &&
                    sameReplayDevice(checkpoint.linearFirst[layer]) &&
                    sameReplayDevice(*linearStateCheckpoints[layer]) &&
                    sameReplayDevice(convWeight) &&
                    sameReplayDevice(aLog) &&
                    sameReplayDevice(dtBias);
                if (!replayTypesReady) {
                    replayInputType = convInput.dataType;
                    replayGateType = alpha.dataType;
                    replayTypesReady = true;
                } else {
                    cudaReplayCandidate = cudaReplayCandidate &&
                        convInput.dataType == replayInputType &&
                        alpha.dataType == replayGateType;
                }
                replayLayers[replayDevice].push_back(layer);
                replayGroups[replayDevice].push_back({
                    &convInput,
                    &convWeight,
                    &checkpoint.linearFirst[layer],
                    &first,
                    &convolved,
                    &alpha,
                    &beta,
                    &aLog,
                    &dtBias,
                    linearStateCheckpoints[layer],
                    &second,
                    &coreOutput
                });
            }
        }
        if (cudaReplayCandidate) {
            const int qkvChannels =
                2 * this->num_k_heads * this->head_k_dim +
                this->num_v_heads * this->head_v_dim;
            const bool singleDeviceReplay = replayGroups.size() == 1;
            Qwen4CudaDeviceGuard deviceGuard;
            for (auto &group : replayGroups) {
                const int replayDevice = group.first;
                Q4CudaSetDevice(replayDevice);
                for (auto &item : group.second) {
                    qwen4::PrepareOutput(
                        *item.convolved, DataType::FLOAT32,
                        {1, committedInputs, qkvChannels}, replayDevice);
                    qwen4::PrepareOutput(
                        *item.coreOutput, DataType::FLOAT32,
                        {1, committedInputs,
                         this->num_v_heads * this->head_v_dim},
                        replayDevice);
                }
                auto &workspace = capture.linearReplayWorkspaces[replayDevice];
                if (Q4CudaQwen4ReplayLinearAttentionBatch(
                        group.second, workspace.pointers, workspace.cache,
                        committedInputs, this->linearConvKernel, true,
                        this->num_k_heads, this->num_v_heads,
                        this->head_k_dim, this->head_v_dim, 1e-6f / this->head_k_dim,
                        singleDeviceReplay, false)) {
                    for (int layer : replayLayers[replayDevice]) {
                        cudaReplayedLayers[layer] = true;
                    }
                }
            }
            if (synchronize || !singleDeviceReplay) {
                // Pipeline stages restore independent recurrent states. Submit
                // every device before waiting; publishing the caches still
                // requires all replay streams to finish, including fallbacks.
                for (const auto &group : replayGroups) {
                    Q4CudaSetDevice(group.first);
                    Q4CudaSyncCurrentThreadStream();
                }
            }
        }
        for (int layer : linearReplayLayers) {
            if (cudaReplayedLayers[layer]) continue;
            ApplyDeviceMap(this->deviceMap, layer + 1, this->block_cnt);
            Qwen4CopyLinearState(checkpoint.linearFirst[layer], pastKeyValues[layer].first);
            if (linearStateCheckpoints[layer] !=
                &pastKeyValues[layer].second) {
                Qwen4CopyLinearState(*linearStateCheckpoints[layer], pastKeyValues[layer].second);
            }
            Data convInput, alpha, beta;
            Split(capture.linearConvInputs[layer], 1, 0,
                  committedInputs, convInput);
            Split(capture.linearAlphas[layer], 1, 0,
                  committedInputs, alpha);
            Split(capture.linearBetas[layer], 1, 0,
                  committedInputs, beta);
            const std::string linear = languagePrefix + "layers." +
                std::to_string(layer) + ".linear_attn.";
            Data convolved, unusedCore;
            q4core::CausalDepthwiseConv1DPrefill(
                convInput, this->weight[linear + "conv1d.weight"],
                pastKeyValues[layer].first,
                this->linearConvKernel, true, convolved);
            q4core::GatedDeltaRuleSequence(
                convolved, alpha, beta,
                this->weight[linear + "A_log"],
                this->weight[linear + "dt_bias"],
                pastKeyValues[layer].second,
                this->num_k_heads, this->num_v_heads,
                this->head_k_dim, this->head_v_dim, 1e-6f / this->head_k_dim,
                unusedCore);
        }
        for (int layer : linearReplayLayers) {
            Data &first = pastKeyValues[layer].first;
            Data &second = pastKeyValues[layer].second;
            first.isKVCache = true;
            first.isLinearAttention = true;
            second.isKVCache = true;
            second.isLinearAttention = true;
            first.isLinearAttentionTransposed =
                checkpoint.linearFirst[layer].isLinearAttentionTransposed;
            first.cacheUid = checkpoint.linearFirst[layer].cacheUid;
            first.expansionDims = first.dims;
            if (!checkpoint.deferredRecurrentStorage) {
                second.isLinearAttentionTransposed = checkpoint.linearSecond[layer].isLinearAttentionTransposed;
                second.cacheUid = checkpoint.linearSecond[layer].cacheUid;
                second.expansionDims = checkpoint.linearSecond[layer].expansionDims;
            }
        }

        // Candidate-completed blocks may contain rejected rows. Each pinned
        // mirror waits for its own producer event before truncating below;
        // unrelated expert-admission streams need not be drained.
        RestoreRequestRuntimeCheckpoint(
            state, checkpoint.request, false, synchronize);

        // Only rank zero owns the TP PLE history. PP can reuse the verifier's
        // normalized rows: rollback needs the convolution history, not its
        // output or another embedding lookup and projection.
        if (threadTpRank <= 0) {
            if (!TryCommitPLEPrefix(
                    state, capture.pleNormalized, candidateTokens,
                    committedInputs)) {
                Data committedIds, committedPleInput, unusedPle;
                Split(candidateIds, 1, 0, committedInputs, committedIds);
                Split(capture.pleInput, 1, 0, committedInputs,
                      committedPleInput);
                ApplyDeviceMap(this->deviceMap, this->pleLayer + 1, this->block_cnt);
                RunPLE(committedPleInput, committedIds, state, unusedPle,
                       &candidateTokens);
            }
        } else {
            state.processedTokens.insert(state.processedTokens.end(),
                candidateTokens.begin(), candidateTokens.begin() + committedInputs);
        }

        for (int layer = 0; layer < this->block_cnt; layer++) {
            if (this->IsLinearAttentionLayer(layer)) {
                continue;
            }
            if (TruncateMultimodalHostQsa(state, layer, checkpoint.keyLengths[layer] + committedInputs)) continue;
            if (!rollbackQsaBlock) {
                const int desiredLength =
                    checkpoint.keyLengths[layer] + committedInputs;
                const int desiredTail =
                    desiredLength % this->indexerCompressRatio;
                const int desiredBlocks =
                    desiredLength / this->indexerCompressRatio;
                std::shared_ptr<Data> &tailKeys =
                    state.indexerTailKeyTensors[layer];
                std::shared_ptr<Data> &tailPositions =
                    state.indexerTailPositionTensors[layer];
                std::shared_ptr<Data> &blockKeys =
                    state.indexerBlockKeyTensors[layer];
                Q4Check(
                    tailKeys != nullptr && tailPositions != nullptr &&
                    (desiredBlocks == 0 || blockKeys != nullptr),
                    "Qwen4-Exp MTP cannot truncate its QSA cache.");
                tailKeys->Resize(
                    {desiredTail, this->indexerHeadDim});
                tailPositions->Resize(tailPositionShape(desiredTail));
                if (blockKeys != nullptr) {
                    blockKeys->Resize(
                        {desiredBlocks, this->indexerHeadDim});
                }
                state.geometricCacheGrowthReadyLayers.insert(layer);
                continue;
            }
            auto captured = capture.qsaRawKeys.find(layer);
            Q4Check(
                captured != capture.qsaRawKeys.end() &&
                !captured->second.dims.empty(),
                "Qwen4-Exp MTP QSA capture is incomplete.");
            ApplyDeviceMap(this->deviceMap, layer + 1, this->block_cnt);
            auto &sources = qsaSources[layer];
            Data &rawKeyPrefix = sources.keys, &qsaPositions = sources.positions;
            const Data &capturedKeys = captured->second;
            if (capturedKeys.dataDevice == CUDA && capturedKeys.cudaData &&
                !capturedKeys.multiDeviceData && capturedKeys.dataType == FLOAT32 &&
                capturedKeys.dims.size() == 2 && capturedKeys.strides.size() == 2 &&
                capturedKeys.strides[0] == this->indexerHeadDim && capturedKeys.strides[1] == 1 &&
                capturedKeys.dataDeviceIds.size() == 1) {
                Qwen4BorrowCudaStorage(rawKeyPrefix, capturedKeys);
                rawKeyPrefix.Resize({committedInputs, this->indexerHeadDim});
                const int device = capturedKeys.dataDeviceIds.front();
                auto &devicePositions = qsaDevicePositions[device];
                if (devicePositions.dims.empty()) {
                    devicePositions.CopyFrom(committedPositions);
                    devicePositions.ToDevice(CUDA, std::vector<int>{device});
                }
                Qwen4BorrowCudaStorage(qsaPositions, devicePositions);
            } else
            {
                Split(captured->second, 0, 0, committedInputs, rawKeyPrefix);
                qsaPositions.CopyFrom(committedPositions);
                if (rawKeyPrefix.dataDevice == CUDA)
                    qsaPositions.ToDevice(CUDA, rawKeyPrefix.dataDeviceIds);
            }

            const int ratio = this->indexerCompressRatio;
            const int previousLength = checkpoint.keyLengths[layer];
            const int oldTail = previousLength % ratio;
            const int previousBlocks = previousLength / ratio;
            const int combinedCount = oldTail + committedInputs;
            const int newBlocks = combinedCount / ratio;
            const int desiredTail = combinedCount % ratio;
            const int desiredBlocks = previousBlocks + newBlocks;

            qsaPositions.Reshape(tailPositionShape(committedInputs));
            Data &hostBaseKeys = sources.baseKeys, &hostBasePositions = sources.basePositions;
            const Data *baseKeyData = nullptr;
            const Data *basePositionData = nullptr;
            if (oldTail > 0) {
                auto baseKeys =
                    checkpoint.request.indexerTailKeyTensors.find(layer);
                auto basePositions = checkpoint.request.
                    indexerTailPositionTensors.find(layer);
                if (baseKeys != checkpoint.request.
                        indexerTailKeyTensors.end() &&
                    baseKeys->second != nullptr &&
                    baseKeys->second->dims ==
                        std::vector<int>({oldTail,
                                          this->indexerHeadDim}) &&
                    basePositions != checkpoint.request.
                        indexerTailPositionTensors.end() &&
                    basePositions->second != nullptr &&
                    basePositions->second->dims ==
                        tailPositionShape(oldTail)) {
                    baseKeyData = baseKeys->second.get();
                    basePositionData = basePositions->second.get();
                } else {
                    const auto hostKeysIt = checkpoint.request.
                        indexerRawKeys.find(layer);
                    const auto hostPositionsIt = checkpoint.request.
                        indexerPositions.find(layer);
                    Q4Check(
                        hostKeysIt != checkpoint.request.indexerRawKeys.end() &&
                        hostPositionsIt != checkpoint.request.
                            indexerPositions.end(),
                        "Qwen4-Exp MTP host QSA tail is unavailable.");
                    const std::vector<float> &hostKeys = hostKeysIt->second;
                    const std::vector<float> &hostPositions =
                        hostPositionsIt->second;
                    const size_t keyOffset =
                        (size_t)(previousLength - oldTail) *
                            this->indexerHeadDim;
                    Q4Check(
                        hostKeys.size() >= keyOffset +
                            (size_t)oldTail * this->indexerHeadDim &&
                        hostPositions.size() >=
                            (size_t)previousLength,
                        "Qwen4-Exp MTP host QSA tail is incomplete.");
                    Data hostKeyValues(
                        DataType::FLOAT32,
                        {oldTail, this->indexerHeadDim},
                        std::vector<float>(
                            hostKeys.begin() + keyOffset,
                            hostKeys.begin() + keyOffset +
                                (size_t)oldTail *
                                    this->indexerHeadDim));
                    Data hostPositionValues(
                        DataType::FLOAT32, {oldTail},
                        std::vector<float>(
                            hostPositions.begin() +
                                previousLength - oldTail,
                            hostPositions.begin() + previousLength));
                    hostBaseKeys.CopyFrom(hostKeyValues);
                    hostBasePositions.CopyFrom(hostPositionValues);
                    if (rawKeyPrefix.dataDevice == DataDevice::CUDA) {
                        hostBaseKeys.ToDevice(
                            DataDevice::CUDA,
                            rawKeyPrefix.dataDeviceIds);
                        hostBasePositions.ToDevice(
                            DataDevice::CUDA,
                            rawKeyPrefix.dataDeviceIds);
                    }
                    baseKeyData = &hostBaseKeys;
                    basePositionData = &hostBasePositions;
                }
            }
            if (baseKeyData != nullptr &&
                rawKeyPrefix.dataDevice == DataDevice::CUDA) {
                const int currentDevice = Q4CudaGetDevice();
                const int targetDevice = rawKeyPrefix.dataDeviceIds.empty()
                    ? currentDevice : rawKeyPrefix.dataDeviceIds[0];
                const int baseDevice = baseKeyData->dataDeviceIds.empty()
                    ? currentDevice : baseKeyData->dataDeviceIds[0];
                if (baseKeyData->dataDevice != DataDevice::CUDA ||
                    baseDevice != targetDevice) {
                    hostBaseKeys.CopyFrom(*baseKeyData);
                    hostBasePositions.CopyFrom(*basePositionData);
                    hostBaseKeys.ToDevice(
                        DataDevice::CUDA,
                        rawKeyPrefix.dataDeviceIds);
                    hostBasePositions.ToDevice(
                        DataDevice::CUDA,
                        rawKeyPrefix.dataDeviceIds);
                    baseKeyData = &hostBaseKeys;
                    basePositionData = &hostBasePositions;
                }
            }

            std::shared_ptr<Data> &blockCache =
                state.indexerBlockKeyTensors[layer];
            Q4Check(
                desiredBlocks == 0 ||
                (blockCache != nullptr &&
                 blockCache->dims.size() == 2 &&
                 blockCache->dims[0] >= desiredBlocks &&
                 blockCache->dims[1] == this->indexerHeadDim),
                "Qwen4-Exp MTP QSA block prefix is incomplete.");
            if (blockCache != nullptr) {
                blockCache->Resize(
                    {desiredBlocks, this->indexerHeadDim});
            }

            auto appendRange = [&](const Data &source, int start, int end,
                                   std::shared_ptr<Data> &destination,
                                   int rowWidth) {
                if (end <= start) {
                    return;
                }
                Data view;
                view.FakeFrom(
                    source,
                    (size_t)start * rowWidth * sizeof(float));
                view.Resize(rowWidth == 1 ?
                    std::vector<int>({end - start}) :
                    std::vector<int>({end - start, rowWidth}));
                if (destination == nullptr) {
                    destination = std::make_shared<Data>();
                    destination->CopyFrom(view);
                    destination->Expansion(rowWidth == 1 ?
                        std::vector<int>({ratio}) :
                        std::vector<int>({ratio, rowWidth}));
                    destination->Resize(view.dims);
                } else {
                    const int previous = destination->dims.empty() ? 0 : destination->dims[0];
                    const auto oldShape = destination->dims;
                    const bool compact = destination->dataType == FLOAT32 &&
                        source.dataType == FLOAT32 && source.strides.size() == source.dims.size() &&
                        !source.strides.empty() && source.strides[0] == rowWidth &&
                        destination->strides.size() == oldShape.size() && !oldShape.empty() && destination->strides[0] == rowWidth &&
                        Qwen4AxisCapacity(*destination, 0) >= previous + end - start;
                    if (compact) {
                        destination->Resize(rowWidth == 1 ? std::vector<int>{previous + end - start} :
                            std::vector<int>{previous + end - start, rowWidth});
                        if (qsaCopies.AddRange(*destination, (size_t)previous * rowWidth * sizeof(float),
                                source, (size_t)start * rowWidth * sizeof(float),
                                (size_t)(end - start) * rowWidth * sizeof(float))) return;
                        destination->Resize(oldShape);
                    }
                    CatDirect(*destination, view, 0);
                }
            };
            std::shared_ptr<Data> &tailKeyCache =
                state.indexerTailKeyTensors[layer];
            std::shared_ptr<Data> &tailPositionCache =
                state.indexerTailPositionTensors[layer];
            if (tailKeyCache != nullptr) {
                tailKeyCache->Resize({0, this->indexerHeadDim});
            }
            if (tailPositionCache != nullptr) {
                tailPositionCache->Resize(tailPositionShape(0));
            }
            const int tailStart = newBlocks * ratio;
            if (tailStart < oldTail) {
                appendRange(
                    *baseKeyData, tailStart, oldTail,
                    tailKeyCache, this->indexerHeadDim);
                appendRange(
                    *basePositionData, tailStart, oldTail,
                    tailPositionCache, positionWidth);
            }
            const int rawTailStart = std::max(0, tailStart - oldTail);
            appendRange(
                rawKeyPrefix, rawTailStart, committedInputs,
                tailKeyCache, this->indexerHeadDim);
            appendRange(
                qsaPositions, rawTailStart, committedInputs,
                tailPositionCache, positionWidth);
            Q4Check(
                (desiredTail == 0 ||
                 (tailKeyCache != nullptr &&
                  tailPositionCache != nullptr)) &&
                (tailKeyCache == nullptr ||
                 tailKeyCache->dims == std::vector<int>({
                     desiredTail, this->indexerHeadDim})) &&
                (tailPositionCache == nullptr ||
                 tailPositionCache->dims ==
                     tailPositionShape(desiredTail)),
                "Qwen4-Exp MTP QSA tail rollback failed.");

            // The pinned mirror below owns the complete raw prefix.  Leave
            // host vectors invalidated so a later snapshot/fallback boundary
            // materializes the newly committed length exactly once.
            state.indexerRawKeys[layer].clear();
            state.indexerPositions[layer].clear();
            state.indexerBlockKeys[layer].clear();
            if (blockCache && (Qwen4IsPagedIndex(*blockCache) || UsesDirectKvMemIndex(state))) {
                state.geometricCacheGrowthReadyLayers.insert(layer);
                continue;
            }
            auto &transfer = GetQsaHostMirror(state, layer);
            transfer->Rollback(previousLength - oldTail, &qsaMirrorBatch);
            if (newBlocks > 0) {
                int queuedRows = previousLength - oldTail;
                const int completeRows = newBlocks * ratio;
                const int baseRows = std::min(oldTail, completeRows);
                if (baseRows > 0) {
                    Data keyView, positionView;
                    keyView.FakeFrom(*baseKeyData, 0);
                    keyView.Resize(
                        {baseRows, this->indexerHeadDim});
                    positionView.FakeFrom(*basePositionData, 0);
                    positionView.Resize({baseRows});
                    transfer->Queue(
                        keyView, positionView, queuedRows,
                        baseRows, this->indexerHeadDim, &qsaMirrorBatch);
                    queuedRows += baseRows;
                }
                const int rawRows = completeRows - baseRows;
                if (rawRows > 0) {
                    Data keyView, positionView;
                    keyView.FakeFrom(rawKeyPrefix, 0);
                    keyView.Resize(
                        {rawRows, this->indexerHeadDim});
                    positionView.FakeFrom(qsaPositions, 0);
                    positionView.Resize({rawRows});
                    transfer->Queue(
                        keyView, positionView, queuedRows,
                        rawRows, this->indexerHeadDim, &qsaMirrorBatch);
                }
            }
            state.geometricCacheGrowthReadyLayers.insert(layer);
        }
        // Every destination slice is disjoint. Keep the repair ordered before
        // the next checkpoint without one blocking copy per layer and tail.
        qsaCopies.Copy(synchronize);
    }

    bool Qwen4ExpModel::PrefixSnapshot::MatchesPrefix(
            const std::vector<int> &input, const std::vector<ResponseContext::PrefixImage> &images) const {
        if (tokens.size() != (size_t)cachedLen || tokens.size() > input.size()) return false;
        // A later image cannot affect a causal text prefix. Compare only
        // complete media covered by this checkpoint, including their offsets.
        const auto end = std::lower_bound(images.begin(), images.end(), cachedLen,
            [](const auto &image, int boundary) { return image.first < boundary; });
        return std::equal(images.begin(), end, state.prefixImages.begin(), state.prefixImages.end()) &&
            std::equal(tokens.begin(), tokens.end(), input.begin());
    }

    std::shared_ptr<Qwen4ExpModel::PrefixSnapshot>
    Qwen4ExpModel::FindPrefixSnapshotLocked(
            const std::vector<int> &tokens,
            int maxCachedLen,
            int exactLen, const std::vector<ResponseContext::PrefixImage> &images,
            std::optional<int> reservation) const {
        std::shared_ptr<PrefixSnapshot> best;
        for (const auto &snapshot : this->prefixSnapshots) {
            if (!snapshot || snapshot->cachedLen <= 0 || snapshot->cachedLen > maxCachedLen ||
                (exactLen >= 0 && snapshot->cachedLen != exactLen) || !snapshot->MatchesPrefix(tokens, images)) {
                continue;
            }
            // Publication checks only for duplicates. Admission also needs
            // usable storage. A zero reservation means another lane is busy.
            if (reservation && snapshot->tiered && snapshot->tiered->borrowed &&
                !snapshot->tiered->CanReuse(*this, *reservation)) continue;
            if (best == nullptr || snapshot->cachedLen > best->cachedLen ||
                (snapshot->cachedLen == best->cachedLen &&
                 snapshot->timestamp > best->timestamp)) {
                best = snapshot;
            }
        }
        return best;
    }

    std::shared_ptr<Qwen4ExpModel::PrefixSnapshot>
    Qwen4ExpModel::FindCommonPrefixSnapshot(
            const std::vector<Qwen4ExpModel *> &models,
            const std::vector<int> &tokens, int maxCachedLen,
            const std::vector<ResponseContext::PrefixImage> &images, int reservation) {
        if (models.empty()) return nullptr;
        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto *model : models) locks.emplace_back(model->prefixCacheMutex);
        std::vector<std::shared_ptr<PrefixSnapshot>> shards;
        shards.reserve(models.size());
        // A rank can evict or decline a snapshot independently. Never shorten
        // the prompt until all ranks have the exact same prefix; try an older
        // common boundary if the longest candidate is incomplete.
        while (maxCachedLen > 0) {
            auto first = models[0]->FindPrefixSnapshotLocked(tokens, maxCachedLen, -1, images, reservation);
            if (!first) return nullptr;
            shards.clear();
            shards.push_back(first);
            for (size_t rank = 1; rank < models.size(); ++rank) {
                auto shard = models[rank]->FindPrefixSnapshotLocked(
                    tokens, first->cachedLen, first->cachedLen, images, reservation);
                if (!shard) break;
                shards.push_back(shard);
            }
            if (shards.size() == models.size()) {
                for (size_t rank = 0; rank < models.size(); ++rank) {
                    shards[rank]->timestamp = ++models[rank]->prefixSnapshotTimestamp;
                    shards[rank]->promptGeneration = models[rank]->prefixPromptGeneration;
                }
                auto common = std::make_shared<PrefixSnapshot>();
                common->cachedLen = first->cachedLen;
                common->tokens = first->tokens;
                common->ranks = std::move(shards);
                return common;
            }
            maxCachedLen = first->cachedLen - 1;
        }
        return nullptr;
    }

    // A prompt must leave one token to compute fresh logits under the next
    // request's sampling policy. Keep this boundary instead of two snapshots.
    static bool Qwen4PromptEndpoint(int length, int promptLength) {
        return promptLength > 0 && (length == promptLength - 1 || length == promptLength);
    }

    // Quantized prefill and recurrent reductions depend on row grouping.
    // For long greedy text, end the common part on a complete page and leave
    // at least one page for edits. Use the same groups on a cold forward.
    int Qwen4ExpModel::StableTextPrefix(const GenerationConfig &config) const {
        if (prefillTurnToken >= 0 || config.input_token_length < 2048 || !config.IsSimpleGreedy() ||
            threadTpState || threadTpOwner || kvMemConfig.enabled || deviceMap.size() != 1 ||
            autoWarmupRunning.load() || (servingCache && servingCache->preCapturingRows)) return 0;
        const int page = std::max(2, GetPageLen());
        return std::max(0, config.input_token_length / page - 1) * page;
    }

    // Only a complete cold prefill chunk has the same reduction order when
    // the prompt is extended. A greedy tail can start before the last chunk
    // ends. Do not reuse any state produced after that extra split.
    int Qwen4ExpModel::TextCheckpoint(const ResponseContext &context) {
        const auto &config = context.generationConfig;
        const int tail = StableTextPrefix(config);
        if (!alignedPrefix) return tail;
        const int chunk = GetChunkedPrefillSize();
        if (prefillTurnToken >= 0 && chunk > 0) {
            // Use the exact same cuts as both scheduler loops, including on
            // an edited or truncated history. A terminal marker is reusable
            // on extension. An incomplete final span is not.
            const auto &ids = context.allTokens;
            int pos = 0;
            while (pos < int(ids.size())) {
                const int rows = PrefillPart(ids, pos, chunk, true);
                if (!rows) break;
                pos += rows;
            }
            return pos;
        }
        const int limit = tail > 0 ? tail : std::max(0, config.input_token_length - 1);
        return chunk > 0 ? limit / chunk * chunk : 0;
    }

    // A length-L target has not consumed the token sampled from its last row.
    // Stop there even when verification accepted more rows in the same round.
    bool Qwen4ExpModel::IsDecodeEnd(const GenerationConfig &config, int length, int token) const {
        return token == eos_token_id || eos_token_ids.count(token) || config.stop_token_ids.count(token) ||
            (config.output_token_limit > 0 && length - config.input_token_length + 1 >= config.output_token_limit) ||
            (max_positions > 0 && length >= max_positions - 1);
    }

    bool Qwen4ExpModel::CanRecordPrefixSnapshot() const {
        return !autoWarmupRunning.load() &&
            !(servingCache && servingCache->preCapturingRows) && PrefixCacheEnabled();
    }

    bool Qwen4ExpModel::FinishVerifiedOutput(const GenerationConfig &config, const MtpRuntimeState &mtp,
            const std::vector<int> &verified, const std::vector<unsigned char> &accepted,
            std::vector<int> &output, AdaptiveDraftWindow *window) const {
        const auto &draft = mtp.proposals;
        const bool greedy = config.IsSimpleGreedy();
        Q4Check(verified.size() == draft.size() + 1 && (greedy || accepted.size() == draft.size()),
                        "Qwen4-Exp verifier returned an invalid shape.");
        size_t n = 0;
        while (n < draft.size() && (greedy ? verified[n] == draft[n] : accepted[n] != 0)) ++n;
        if (threadTpRank < 0 && !draft.empty()) {
            draftTotals.proposed.fetch_add(draft.size(), std::memory_order_relaxed);
            draftTotals.accepted.fetch_add(n, std::memory_order_release);
        }
        if (window) window->ObservePrefix(mtp.draftPeaks, int(draft.size()), int(n));
        output.assign(draft.begin(), draft.begin() + n);
        output.push_back(verified[n]);

        if (!config.causalServingCache || config.input_token_length <= 0) return false;
        // Per-request KVMem backing covers the output budget plus one speculative
        // window. Even without snapshots, stop before drafting past the final row.
        const bool boundedMtp = kvMemConfig.enabled && maxBatch > 1 && engineOptions.mtp > 0 &&
            config.output_token_limit > 0 && !autoWarmupRunning.load() &&
            !(servingCache && servingCache->preCapturingRows);
        if (!boundedMtp && !CanRecordPrefixSnapshot()) return false;
        const int previous = mtp.targetCheckpoint.keyLengths[kvCacheId];
        for (size_t i = 0; i < output.size(); ++i) {
            if (IsDecodeEnd(config, previous + int(i) + 1, output[i])) {
                output.resize(i + 1);
                return true;
            }
        }
        return false;
    }

    int Qwen4ExpModel::MediaPrefixBoundary(const RequestState &state) const {
        if (state.prefixImages.empty()) return 0;
        // A shared lane would require another host KV copy. Hybrid text
        // also needs a host mirror absent from the direct media index.
        if (kvMemConfig.enabled && (maxBatch != 1 || executionMode != ExecutionMode::Gpu ||
                !SupportsDirectQsaIndex() || RecurrentPrefixMaxRecords(1) < kInplaceKvMemRecords ||
                RecurrentPrefixMaxPerRequest() < kInplaceKvMemRecords)) return 0;
        // Leave room for the template wrapper to change on image removal.
        return std::max(0, state.prefixImages.front().first - std::max(2, GetPageLen()));
    }

    bool Qwen4ExpModel::ShouldRecordPrefixSnapshot(
            const std::vector<std::pair<Data, Data>> &pastKeyValues,
            const RequestState &state, int &cachedLen, int promptLength, bool outputEnd) const {
        cachedLen = int(state.processedTokens.size());
        if (cachedLen <= 0 || (state.hasMultimodalInput && state.prefixImages.empty()) ||
            (int)pastKeyValues.size() < block_cnt || !CanRecordPrefixSnapshot()) return false;
        // Never publish a partial image or an intermediate video timestamp.
        const bool beforeMedia = cachedLen < state.mediaEnd;
        if (beforeMedia && cachedLen != MediaPrefixBoundary(state)) return false;
        const int delta = cachedLen - state.lastPrefixSnapshotLen;
        // A long first question may be edited rather than extended. Preserve
        // its preceding full block too, without making another prefill cut.
        const bool beforeFirstTurn = prefillTurnToken >= 0 && chunkedPrefillSize > 0 &&
            cachedLen < state.sharedPromptBoundary && state.sharedPromptBoundary - cachedLen <= chunkedPrefillSize &&
            cachedLen % chunkedPrefillSize == 0 &&
            std::find(state.processedTokens.begin(), state.processedTokens.end(), prefillTurnToken) ==
                state.processedTokens.end();
        if (alignedPrefix && ((cachedLen != state.sharedPromptBoundary && !beforeFirstTurn) ||
                              delta <= 0 || cachedLen > promptLength || state.hasMultimodalInput)) return false;
        if (kvMemConfig.enabled) {
            if (!state.causalServingCache || !servingCache) return false;
            if (!beforeMedia && !outputEnd && !Qwen4PromptEndpoint(cachedLen, promptLength)) {
                // Extending the last message replaces its closing tokens. Use
                // one existing chunk boundary at least a page before the end.
                // Shared lanes would need another full host KV copy.
                const int tail = promptLength - cachedLen;
                const int page = std::max(2, GetPageLen());
                if (maxBatch != 1 || tail < page || tail - page >= kvMemConfig.prefillTokens ||
                    RecurrentPrefixMaxRecords(1) < kInplaceKvMemRecords ||
                    RecurrentPrefixMaxPerRequest() < kInplaceKvMemRecords) return false;
            }
        }
        if (delta == 1 && cachedLen == promptLength && state.prefixPromptLength == promptLength) return false;
        if (!beforeMedia && !beforeFirstTurn && delta < RecurrentPrefixInterval(GetPageLen()) &&
            !(delta > 0 && (outputEnd || cachedLen == state.sharedPromptBoundary || Qwen4PromptEndpoint(cachedLen, promptLength))) &&
            !(state.hasMultimodalInput && !state.lastPrefixSnapshotLen)) return false;

        // Check the actual KV lengths only at a candidate boundary.
        bool hasAttention = false;
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (IsLinearAttentionLayer(layer)) continue;
            hasAttention = true;
            const Data &key = pastKeyValues[layer].first;
            const Data &value = pastKeyValues[layer].second;
            if (key.dims.size() < 2 || value.dims.size() < 2 ||
                key.dims[1] != cachedLen || value.dims[1] != cachedLen) return false;
        }
        return hasAttention;
    }

    Qwen4ExpModel::PrefixSnapshot::Priority
    Qwen4ExpModel::PrefixSnapshot::AfterExtension(const std::string &session) const {
        if (priority == Priority::SharedPrompt) return priority;
        if (priority != Priority::LatestPrompt) return Priority::Intermediate;
        return promptOwners.size() == 1 && promptOwners.front() == session
            ? Priority::PreviousPrompt : Priority::LatestPrompt;
    }

    Qwen4ExpModel::PrefixSnapshot::Priority
    Qwen4ExpModel::EvictionPriorityLocked(const PrefixSnapshot &snapshot) const {
        using Priority = PrefixSnapshot::Priority;
        // Count completed prompts, not chunks. A single long prefill can
        // publish dozens of checkpoints before the other lanes run again.
        // Allow two rotations in case the next batch arrives in reverse.
        if (snapshot.priority == Priority::SharedPrompt &&
            prefixPromptGeneration - snapshot.promptGeneration > 2LL * std::max(1, maxBatch))
            return Priority::Intermediate;
        // Anonymous prompts and answers have no owner to supersede them.
        // Keep one batch of each. Older endpoints must not crowd out the
        // previous turn, which may precede a rewritten chat trailer.
        if (snapshot.priority != Priority::LatestPrompt && snapshot.priority != Priority::DecodeEnd)
            return snapshot.priority;
        if (snapshot.priority == Priority::DecodeEnd ||
            std::find(snapshot.promptOwners.begin(), snapshot.promptOwners.end(), "") != snapshot.promptOwners.end()) {
            const auto newer = std::count_if(prefixSnapshots.begin(), prefixSnapshots.end(),
                [&](const auto &item) {
                    return item->priority == snapshot.priority && item->timestamp > snapshot.timestamp;
                });
            return newer >= std::max(1, maxBatch) ? Priority::Intermediate : snapshot.priority;
        }
        // Rewritten or forked prompts may keep several endpoints for one client.
        // Under pressure give each client one before keeping a second branch.
        for (const auto &owner : snapshot.promptOwners) {
            const bool hasNewer = std::any_of(prefixSnapshots.begin(), prefixSnapshots.end(), [&](const auto &other) {
                return other->priority == Priority::LatestPrompt && other->timestamp > snapshot.timestamp &&
                    std::find(other->promptOwners.begin(), other->promptOwners.end(), owner) != other->promptOwners.end();
            });
            if (!hasNewer) return Priority::LatestPrompt;
        }
        return Priority::AlternateBranch;
    }

    bool Qwen4ExpModel::PlanPrefixUpdateLocked(PrefixUpdate &update) const {
        if (update.existing) return true;
        using Priority = PrefixSnapshot::Priority;
        const auto &next = *update.snapshot;
        size_t maxRecords = RecurrentPrefixMaxRecords(maxBatch);
        const bool inplace = kvMemConfig.enabled && maxBatch == 1;
        if (kvMemConfig.enabled)
            maxRecords = std::min(maxRecords, inplace ? size_t(kInplaceKvMemRecords) : size_t(2) * std::max(1, maxBatch));
        const int maxPerRequest = RecurrentPrefixMaxPerRequest();
        const uint64_t byteLimit = Qwen4PrefixSnapshotByteLimit(threadTpOwner ? threadTpOwner->devices.size() : 1);
        size_t count = prefixSnapshots.size() + 1;
        const int fixedLimit = servingCache ? servingCache->fixedPrefixRecords : 0;
        int fixed = next.linearStorage.empty();
        int owned = 1;
        uint64_t bytes = next.tensorBytes + next.stateBytes;
        for (const auto &item : prefixSnapshots) {
            bytes += item->tensorBytes + item->stateBytes;
            owned += item->requestId == next.requestId;
            fixed += item->linearStorage.empty();
        }
        auto fits = [&] {
            return count <= maxRecords && owned <= maxPerRequest && bytes <= byteLimit &&
                   (!fixedLimit || fixed <= fixedLimit);
        };
        if (fits()) return true;

        // An image edit rewinds farther than the latest prompt/answer pair.
        // Prefer the closest matching pre-image state within the existing
        // budget. Always let a new prompt supersede it under pressure.
        const PrefixSnapshot *mediaBase = nullptr;
        if (!next.state.prefixImages.empty() && maxRecords >= kInplaceKvMemRecords) {
            const int first = next.state.prefixImages.front().first;
            for (const auto &item : prefixSnapshots) {
                if (item->cachedLen <= first && (!mediaBase || item->cachedLen > mediaBase->cachedLen) &&
                    item->MatchesPrefix(next.tokens, next.state.prefixImages)) mediaBase = item.get();
            }
        }
        struct Victim { size_t index; Priority priority; bool unrelated; long long timestamp; };
        std::vector<Victim> victims;
        for (size_t i = 0; i < prefixSnapshots.size(); ++i) {
            const auto &item = prefixSnapshots[i];
            if (item.use_count() != 1) continue;
            if (item.get() == mediaBase) {
                if (update.promptEnd) victims.push_back({i, Priority::LatestPrompt, true, item->timestamp});
                continue;
            }
            // Rewind already discarded divergent positions. Retire the previous
            // turn on this same backing before evicting another lane's tail.
            bool sameLane = inplace;
            if (next.tiered && next.tiered->lane >= 0 && item->tiered)
                sameLane = item->tiered->lane == next.tiered->lane;
            if (sameLane && item->requestId != next.requestId && item->cachedLen < next.cachedLen) {
                victims.push_back({i, Priority::Intermediate, false, item->timestamp});
                continue;
            }
            const bool ancestor = item->cachedLen < next.cachedLen && item->MatchesPrefix(next.tokens, next.state.prefixImages);
            auto priority = update.promptEnd && ancestor ? item->AfterExtension(update.session) : item->priority;
            if (priority == item->priority)
                priority = EvictionPriorityLocked(*item);
            // Under a tight KV budget only the fixed prompt slots may fit.
            // Optional checkpoints must leave those last endpoints intact.
            if (!update.promptEnd && (priority == Priority::LatestPrompt || priority > next.priority))
                continue;
            if (update.promptEnd && fixedLimit && fixed > fixedLimit && item->linearStorage.empty() &&
                priority == Priority::SharedPrompt) priority = Priority::Intermediate;
            // Under pressure prefer a superseded/forked turn of this client to
            // another client's last checkpoint, even after a prompt rewrite.
            const bool sameOwner = !update.session.empty() && item->promptOwners.size() == 1 &&
                item->promptOwners.front() == update.session;
            // Prefer the least recently used state for unnamed conversations.
            // Retiring an ancestor first can drop the only usable fork.
            victims.push_back({i, priority, !sameOwner, item->timestamp});
        }
        std::sort(victims.begin(), victims.end(), [](const auto &a, const auto &b) {
            return std::tie(a.priority, a.unrelated, a.timestamp) < std::tie(b.priority, b.unrelated, b.timestamp);
        });
        std::vector<bool> removed(prefixSnapshots.size());
        auto retire = [&](size_t i) {
            removed[i] = true;
            bytes -= prefixSnapshots[i]->tensorBytes + prefixSnapshots[i]->stateBytes;
            --count;
            fixed -= prefixSnapshots[i]->linearStorage.empty();
            owned -= prefixSnapshots[i]->requestId == next.requestId;
            update.victims.push_back(i);
        };
        for (const auto &v : victims) {
            if (owned <= maxPerRequest) break;
            if (prefixSnapshots[v.index]->requestId == next.requestId) retire(v.index);
        }
        for (const auto &v : victims) {
            if (!fixedLimit || fixed <= fixedLimit) break;
            if (!removed[v.index] && prefixSnapshots[v.index]->linearStorage.empty()) retire(v.index);
        }
        for (const auto &v : victims) {
            if (count <= maxRecords && bytes <= byteLimit) break;
            if (!removed[v.index]) retire(v.index);
        }
        return fits();
    }

    void Qwen4ExpModel::ApplyPrefixUpdateLocked(const PrefixUpdate &update) {
        using Priority = PrefixSnapshot::Priority;
        auto &next = *update.snapshot;
        for (auto i : update.victims) prefixSnapshots[i].reset();
        if (!update.victims.empty())
            prefixSnapshots.erase(std::remove(prefixSnapshots.begin(), prefixSnapshots.end(), nullptr), prefixSnapshots.end());
        if (update.promptEnd) {
            auto &owners = next.promptOwners;
            const auto owner = std::find(owners.begin(), owners.end(), update.session);
            if (owner == owners.end()) {
                for (auto &item : prefixSnapshots) {
                    if (item->priority == Priority::Intermediate || item->cachedLen >= next.cachedLen ||
                        !item->MatchesPrefix(next.tokens, next.state.prefixImages)) continue;
                    item->priority = item->AfterExtension(update.session);
                    auto &previousOwners = item->promptOwners;
                    previousOwners.erase(std::remove(previousOwners.begin(), previousOwners.end(), update.session),
                                         previousOwners.end());
                }
            } else {
                owners.erase(owner);
            }
            if (owners.size() >= size_t(RecurrentPrefixMaxRecords(maxBatch))) owners.erase(owners.begin());
            owners.push_back(update.session);
            next.priority = Priority::LatestPrompt;
            ++prefixPromptGeneration;
        }
        if (!update.existing && next.priority == Priority::SharedPrompt) MakeRoomForSharedPromptLocked();
        next.timestamp = ++prefixSnapshotTimestamp;
        next.promptGeneration = prefixPromptGeneration;
        if (!update.existing) prefixSnapshots.push_back(update.snapshot);
    }

    // Bound the number of protected forks without dropping in-flight state.
    void Qwen4ExpModel::MakeRoomForSharedPromptLocked() {
        using Priority = PrefixSnapshot::Priority;
        PrefixSnapshot *oldest = nullptr;
        int count = 0;
        for (const auto &item : prefixSnapshots) {
            if (item->priority != Priority::SharedPrompt) continue;
            ++count;
            if (!oldest || item->timestamp < oldest->timestamp) oldest = item.get();
        }
        if (oldest && count >= std::max(1, RecurrentPrefixMaxRecords(maxBatch) / 4))
            oldest->priority = Priority::Intermediate;
    }

    void Qwen4ExpModel::OfferPrefixSnapshotLocked(PrefixUpdate update) {
        if (update.promptEnd && threadTpOwner) {
            // The coordinator publishes all shards after the forward workers join.
            stagedTpPrompt = std::move(update);
        } else if (PlanPrefixUpdateLocked(update)) {
            ApplyPrefixUpdateLocked(update);
        }
    }

    void Qwen4ExpModel::PublishTpPrompt(const std::vector<Qwen4ExpModel *> &models) {
        std::vector<std::unique_lock<std::mutex>> locks;
        std::vector<PrefixUpdate> updates;
        for (auto *model : models) {
            locks.emplace_back(model->prefixCacheMutex);
            updates.push_back(std::move(model->stagedTpPrompt));
            model->stagedTpPrompt = {};
        }
        for (size_t r = 0; r < models.size(); ++r) {
            const auto &candidate = updates[r].snapshot;
            if (!candidate || updates[r].session != updates[0].session) return;
            const auto &first = *updates[0].snapshot;
            if (r && (candidate->cachedLen != first.cachedLen ||
                !candidate->MatchesPrefix(first.tokens, first.state.prefixImages))) return;
            if (!models[r]->PlanPrefixUpdateLocked(updates[r])) return;
        }
        for (size_t r = 0; r < models.size(); ++r) models[r]->ApplyPrefixUpdateLocked(updates[r]);
    }

    std::vector<std::shared_ptr<void>> Qwen4ExpModel::ServingCache::BorrowPrefixStorage(
            const std::vector<std::pair<Data, Data>> &cache, int chunkRows) const {
        // Use only pages on the tensor's own device. Reserve all runs before
        // copying anything, so fragmentation falls back as a single record.
        std::vector<std::shared_ptr<PagedCacheManager>> pools;
        for (const auto &pair : layers) {
            if (!pair.first || pair.first->isLinearAttention) continue;
            pools.push_back(pair.first);
            pools.push_back(pair.second);
        }
        std::vector<std::shared_ptr<void>> storage;
        size_t cursor = 0;
        auto reserve = [&](const Data &src) {
            if (src.dataDevice != CUDA || !src.cudaData || !src.isLinearAttention) return false;
            for (size_t i = 0; i < pools.size(); ++i) {
                const auto &pool = pools[cursor++ % pools.size()];
                if (!pool || !pool->cudaData || pool->maxPages <= 0 ||
                    pool->dataDeviceIds != src.dataDeviceIds) continue;
                const size_t pageBytes = pool->GetBytes() / pool->maxPages;
                if (!pageBytes || src.GetBytes() > pool->GetBytes()) continue;
                const int pages = int((src.GetBytes() + pageBytes - 1) / pageBytes);
                const int spare = fixedPrefixRecords +
                    (chunkRows + pool->pageLen - 1) / pool->pageLen;
                std::vector<int> ids;
                if (!pool->TryTakeFreePageRun(ids, pages, spare)) continue;
                void *ptr = static_cast<uint8_t *>(pool->cudaData) + ids.front() * pageBytes;
                storage.emplace_back(ptr, [pool, ids = std::move(ids)](void *) {
                    pool->ReleasePageIndices(ids);
                });
                return true;
            }
            return false;
        };
        storage.reserve(2 * layers.size());
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            if (!layers[layer].first || !layers[layer].first->isLinearAttention) continue;
            if (!reserve(cache[layer].first) || !reserve(cache[layer].second)) return {};
        }
        return storage;
    }

    // A fragmented KV pool can have plenty of free pages but no contiguous
    // runs for the recurrent tensors. Transfer an idle checkpoint's page
    // leases as a unit. Pending lookups and active restores pin their owners.
    void Qwen4ExpModel::RecyclePrefixStorage(PrefixSnapshot &next,
            const std::vector<std::pair<Data, Data>> &cache) {
        using Priority = PrefixSnapshot::Priority;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        auto victim = prefixSnapshots.end();
        std::pair<Priority, long long> best{Priority::DecodeEnd, 0};
        for (auto it = prefixSnapshots.begin(); it != prefixSnapshots.end(); ++it) {
            if (it->use_count() != 1 || (*it)->linearStorage.empty()) continue;
            const auto key = std::make_pair(EvictionPriorityLocked(**it), (*it)->timestamp);
            if (key < best) {
                best = key;
                victim = it;
            }
        }
        if (victim == prefixSnapshots.end()) return;
        auto &old = **victim;
        if (old.layers.size() != next.layers.size()) return;
        size_t count = 0;
        auto fits = [&](const Data &src, const Data &slot) {
            return src.isLinearAttention && src.dataDevice == CUDA && src.cudaData && slot.cudaDataBorrowed &&
                   src.dataDeviceIds == slot.dataDeviceIds && src.GetBytes() <= slot.GetBytes() &&
                   count < old.linearStorage.size() && old.linearStorage[count++].get() == slot.cudaData;
        };
        for (int l = 0; l < block_cnt; ++l) {
            if (!IsLinearAttentionLayer(l)) continue;
            const auto &layer = old.layers[l];
            if (!layer.linear || !fits(cache[l].first, layer.first) || !fits(cache[l].second, layer.second)) return;
        }
        if (count != old.linearStorage.size()) return;
        next.linearStorage = std::move(old.linearStorage);
        prefixSnapshots.erase(victim);
    }

    void Qwen4ExpModel::MaybeRecordPrefixSnapshot(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state, int promptLength, bool outputEnd) {
        int cachedLen = 0;
        if (!ShouldRecordPrefixSnapshot(
                pastKeyValues, state, cachedLen, promptLength, outputEnd)) {
            return;
        }
        const bool promptEnd = alignedPrefix ? cachedLen == state.sharedPromptBoundary :
            Qwen4PromptEndpoint(cachedLen, promptLength);
        // The verifier can publish the accepted GDN state on its transfer stream.
        if (state.mtpState && state.mtpState->targetCheckpoint.transfer)
            state.mtpState->targetCheckpoint.transfer->Synchronize();
        FlushDeferredLinearCommit(state, pastKeyValues);

        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            auto existing = FindPrefixSnapshotLocked(
                state.processedTokens, cachedLen, cachedLen, state.prefixImages);
            if (existing != nullptr) {
                OfferPrefixSnapshotLocked({existing, state.prefixSessionKey, promptEnd, true, {}});
                state.lastPrefixSnapshotLen = cachedLen;
                state.prefixPromptLength = cachedLen + 1 == promptLength ? promptLength : 0;
                return;
            }
        }
        // Snapshot materialization requires the deferred MTP boundary;
        // proposal generation may already have advanced its QSA history.
        if (state.mtpState != nullptr &&
            !CanCloneMtpPrefixState(*state.mtpState, cachedLen)) {
            return;
        }

        // The generic QSA fallback needs raw keys that cannot be recovered from
        // compressed blocks. Full attention KV pages themselves stay on device.
        const auto &pleHistory = state.pleConvHistoryTensors[state.pleConvHistoryIndex];
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const auto index = state.indexerBlockKeyTensors.find(layer);
            if (!kvMemConfig.enabled && !this->IsLinearAttentionLayer(layer) &&
                (index == state.indexerBlockKeyTensors.end() || !index->second || !Qwen4IsPagedIndex(*index->second))) {
                MaterializeQsaHostHistory(layer, cachedLen, state);
            }
        }

        const int tailCount = cachedLen % indexerCompressRatio;
        const int blockCount = cachedLen / indexerCompressRatio;
        const int positionDims = state.UsesMediaPositions() ? 3 : 1;
        struct QsaSnapshotSource {
            const Data *tailKeys, *tailPositions, *blocks;
            bool valid, pagedIndex;
        };
        // Use the same views for budget checks and copying. Paged blocks
        // share the K pages. Only a saved partial group needs a private tail.
        auto qsaSource = [&](int layer) {
            auto lookup = [layer](const auto &map) -> const Data * {
                auto it = map.find(layer);
                return it == map.end() ? nullptr : it->second.get();
            };
            auto valid = [](const Data *tensor, std::initializer_list<int> dims) {
                return tensor && tensor->dataType == FLOAT32 && !tensor->multiDeviceData &&
                    std::equal(dims.begin(), dims.end(), tensor->dims.begin(), tensor->dims.end()) &&
                    ((tensor->dataDevice == CUDA && tensor->cudaData) ||
                     (tensor->dataDevice == CPU && tensor->cpuData));
            };
            QsaSnapshotSource src{lookup(state.indexerTailKeyTensors),
                                  lookup(state.indexerTailPositionTensors),
                                  lookup(state.indexerBlockKeyTensors), false, false};
            src.valid = (!tailCount || (valid(src.tailKeys, {tailCount, indexerHeadDim}) &&
                (state.UsesMediaPositions() ? valid(src.tailPositions, {tailCount, 3})
                                          : valid(src.tailPositions, {tailCount})))) &&
                (!blockCount || valid(src.blocks, {blockCount, indexerHeadDim}));
            src.pagedIndex = src.blocks && Qwen4IsPagedIndex(*src.blocks);
            return src;
        };

        uint64_t tensorBytes = pleHistory ? pleHistory->GetBytes() : 0;
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const Data &first = pastKeyValues[layer].first;
            const Data &second = pastKeyValues[layer].second;
            if (first.dims.empty() || second.dims.empty() ||
                first.multiDeviceData || second.multiDeviceData) {
                return;
            }
            const bool linear = this->IsLinearAttentionLayer(layer);
            tensorBytes += linear
                ? first.GetBytes() + second.GetBytes()
                : Qwen4SnapshotKVBytes(first, state.causalServingCache) +
                  Qwen4SnapshotKVBytes(second, state.causalServingCache);
            if (linear) {
                continue;
            }
            const auto qsa = qsaSource(layer);
            if (qsa.valid) {
                tensorBytes += (uint64_t)tailCount * (indexerHeadDim + positionDims) * sizeof(float);
                if (!qsa.pagedIndex && !kvMemConfig.enabled)
                    tensorBytes += (uint64_t)blockCount * indexerHeadDim * sizeof(float);
                continue;
            }

            const auto raw = state.indexerRawKeys.find(layer);
            const auto positions = state.indexerPositions.find(layer);
            const auto blocks = state.indexerBlockKeys.find(layer);
            const size_t expectedRaw = (size_t)cachedLen * indexerKvHeads * indexerHeadDim;
            const size_t expectedBlocks = (size_t)blockCount * indexerHeadDim;
            if (raw == state.indexerRawKeys.end() ||
                raw->second.size() != expectedRaw ||
                positions == state.indexerPositions.end() ||
                positions->second.size() != (size_t)cachedLen * positionDims ||
                blocks == state.indexerBlockKeys.end() ||
                blocks->second.size() != expectedBlocks) {
                return;
            }
        }

        uint64_t stateBytes =
            (uint64_t)cachedLen * sizeof(int) +
            (uint64_t)state.convHistory.size() * sizeof(float);
        stateBytes += Qwen4FloatVectorMapBytes(state.indexerRawKeys) +
            Qwen4FloatVectorMapBytes(state.indexerPositions) + Qwen4FloatVectorMapBytes(state.indexerBlockKeys);
        if (state.mtpState != nullptr) {
            // Unlike the target request state, the MTP attention state is not
            // visited by the target snapshot validation loop above.  Finish
            // its asynchronous QSA host mirror before dropping the transfer
            // object in CloneMtpPrefixState, so the restored request can seed
            // a new mirror from a complete host history.
            const auto &mtpBlocks = state.mtpState->attentionState.indexerBlockKeyTensors;
            const auto index = mtpBlocks.find(block_cnt);
            const bool pagedIndex = index != mtpBlocks.end() && index->second && Qwen4IsPagedIndex(*index->second);
            if (!kvMemConfig.enabled && !pagedIndex && !HasDFlashDraft()) {
                MaterializeQsaHostHistory(this->block_cnt, std::max(0, cachedLen - 1),
                                          state.mtpState->attentionState);
            }
            if (state.mtpState->dflashSession) {
                for (const auto &kv : state.mtpState->dflashSession->proposal.draftKeyValues)
                    tensorBytes += Qwen4SnapshotKVBytes(kv.first) + Qwen4SnapshotKVBytes(kv.second);
            }
            tensorBytes += Qwen4SnapshotKVBytes(state.mtpState->key) +
                Qwen4SnapshotKVBytes(state.mtpState->value) +
                state.mtpState->deferredTargetHidden.GetBytes();
            const RequestState &mtpAttention =
                state.mtpState->attentionState;
            tensorBytes += Qwen4RuntimeTensorMapBytes(
                mtpAttention.indexerTailKeyTensors);
            tensorBytes += Qwen4RuntimeTensorMapBytes(
                mtpAttention.indexerTailPositionTensors);
            if (!pagedIndex && !kvMemConfig.enabled)
                tensorBytes += Qwen4RuntimeTensorMapBytes(mtpBlocks);
            stateBytes += Qwen4FloatVectorMapBytes(
                mtpAttention.indexerRawKeys);
            stateBytes += Qwen4FloatVectorMapBytes(
                mtpAttention.indexerPositions);
            stateBytes += Qwen4FloatVectorMapBytes(
                mtpAttention.indexerBlockKeys);
        }
        const uint64_t snapshotBytes = tensorBytes + stateBytes;
        const uint64_t maxSnapshotBytes = Qwen4PrefixSnapshotByteLimit(
            threadTpOwner ? threadTpOwner->devices.size() : 1);
        if (snapshotBytes > maxSnapshotBytes) {
            state.lastPrefixSnapshotLen = cachedLen;
            return;
        }

        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            if (state.prefixRequestId <= 0) {
                state.prefixRequestId = ++this->prefixRequestCounter;
                if (state.prefixRequestId <= 0) {
                    state.prefixRequestId = 1;
                    this->prefixRequestCounter = 1;
                }
            }
        }

        std::shared_ptr<PrefixSnapshot> snapshot(new PrefixSnapshot());
        if (kvMemConfig.enabled) {
            snapshot->tiered = std::make_shared<KvMemPrefix>();
            if (!snapshot->tiered->Save(*this, pastKeyValues, state, cachedLen, maxSnapshotBytes - snapshotBytes))
                return;
            stateBytes += snapshot->tiered->bytes;
        }
        snapshot->cachedLen = cachedLen;
        snapshot->requestId = state.prefixRequestId;
        snapshot->tensorBytes = tensorBytes;
        snapshot->stateBytes = stateBytes;
        snapshot->tokens = state.processedTokens;
        // Save only resumable state. Graph scratch, prefetch tickets and staging
        // buffers belong to the live request. The token vector lives in the key.
        auto &saved = snapshot->state;
        saved.causalServingCache = state.causalServingCache;
        saved.servingCache = state.servingCache;
        saved.previousToken1 = state.previousToken1;
        saved.previousToken2 = state.previousToken2;
        saved.convHistory = state.convHistory;
        Qwen4CopyRuntimeTensor(pleHistory, saved.pleConvHistoryTensors[0]);
        saved.parallelPlePrefillLength = state.parallelPlePrefillLength;
        saved.indexerRawKeys = state.indexerRawKeys;
        saved.indexerPositions = state.indexerPositions;
        saved.indexerBlockKeys = state.indexerBlockKeys;
        saved.denseGraphWidth = state.denseGraphWidth;
        saved.hasMultimodalInput = state.hasMultimodalInput;
        saved.scalarMediaDecode = state.scalarMediaDecode;
        // Keep the actual position layout but never bind a text boundary
        // to pixels that have not entered attention yet.
        if (cachedLen >= state.mediaEnd) {
            saved.prefixImages = state.prefixImages;
            saved.mediaEnd = state.mediaEnd;
        }
        if (state.mtpState) {
            saved.mtpState = CloneMtpPrefixState(*state.mtpState, cachedLen);
            if (!saved.mtpState) return;
        }
        saved.prefixPromptLength = cachedLen + 1 == promptLength ? promptLength : 0;
        // Editing a message invalidates its prompt and decode endpoints.
        // Retain one existing chunk far enough back to survive a changed
        // template tail. Trimming KV alone cannot rewind the recurrent state.
        const int tail = promptLength - cachedLen;
        const int page = std::max(2, GetPageLen());
        const bool beforeTail = !state.sharedPromptBoundary && state.causalServingCache && !kvMemConfig.enabled &&
            !threadTpOwner && !state.hasMultimodalInput && tail >= page &&
            tail - page < GetChunkedPrefillSize();
        if ((prefillTurnToken >= 0 && cachedLen < state.sharedPromptBoundary) ||
            (cachedLen == state.sharedPromptBoundary && cachedLen < promptLength) || beforeTail)
            snapshot->priority = PrefixSnapshot::Priority::SharedPrompt;
        else if (outputEnd && cachedLen > promptLength && state.causalServingCache &&
                 !threadTpOwner && !kvMemConfig.enabled)
            snapshot->priority = PrefixSnapshot::Priority::DecodeEnd;
        snapshot->layers.resize(this->block_cnt);

        if (servingCache && servingCache->fixedPrefixRecords && state.causalServingCache) {
            // Aligned checkpoints are published before the suffix runs.
            // Use the budgeted slots first so a small KV pool need not evict
            // the new checkpoint to finish its own prompt.
            bool borrow = true;
            if (alignedPrefix) {
                std::lock_guard<std::mutex> guard(prefixCacheMutex);
                borrow = std::count_if(prefixSnapshots.begin(), prefixSnapshots.end(),
                    [](const auto &s) { return s->linearStorage.empty(); }) >= servingCache->fixedPrefixRecords;
            }
            if (borrow) {
                const int spare = alignedPrefix ? std::max(GetChunkedPrefillSize(), tail) : GetChunkedPrefillSize();
                snapshot->linearStorage = servingCache->BorrowPrefixStorage(pastKeyValues, spare);
                if (snapshot->linearStorage.empty() && !kvMemConfig.enabled && !threadTpOwner &&
                    (outputEnd || promptEnd))
                    RecyclePrefixStorage(*snapshot, pastKeyValues);
            }
        }
        size_t storageIndex = 0;
        auto copyTensor = [&](const Data &src, Data &dst) {
            if (src.isLinearAttention && !snapshot->linearStorage.empty()) {
                Qwen4CudaDeviceGuard guard(src.dataDeviceIds);
                if (!Qwen4BorrowCudaTensor(src, dst, true, false)) return false;
                dst.cudaData = snapshot->linearStorage.at(storageIndex++).get();
                Q4CudaCopyFromDeviceToDevice(dst.cudaData, src.cudaData, src.GetBytes());
                return true;
            }
            return Qwen4CopyCompactCacheTensor(src, dst, false, state.causalServingCache);
        };

        for (int layer = 0; layer < this->block_cnt; layer++) {
            PrefixLayerSnapshot &layerSnapshot = snapshot->layers[layer];
            layerSnapshot.linear = this->IsLinearAttentionLayer(layer);
            layerSnapshot.firstDevice =
                pastKeyValues[layer].first.dataDevice;
            layerSnapshot.firstDeviceIds =
                pastKeyValues[layer].first.dataDeviceIds;
            layerSnapshot.secondDevice =
                pastKeyValues[layer].second.dataDevice;
            layerSnapshot.secondDeviceIds =
                pastKeyValues[layer].second.dataDeviceIds;
            if ((layerSnapshot.linear || !snapshot->tiered) &&
                (!copyTensor(pastKeyValues[layer].first, layerSnapshot.first) ||
                 !copyTensor(pastKeyValues[layer].second, layerSnapshot.second))) {
                return;
            }
            if (layerSnapshot.linear) {
                continue;
            }

            const auto qsa = qsaSource(layer);
            if (!qsa.valid) continue;
            layerSnapshot.qsaDeviceCache = true;
            layerSnapshot.pagedIndex = qsa.pagedIndex;
            if ((tailCount > 0 &&
                 (!Qwen4CopyCompactQsaTensor(
                      *qsa.tailKeys,
                      layerSnapshot.qsaTailKeys) ||
                  !Qwen4CopyCompactQsaTensor(
                      *qsa.tailPositions,
                      layerSnapshot.qsaTailPositions))) ||
                (blockCount > 0 && !qsa.pagedIndex && !snapshot->tiered &&
                 !Qwen4CopyCompactQsaTensor(
                     *qsa.blocks,
                     layerSnapshot.qsaBlockKeys))) {
                return;
            }
        }

        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            auto existing = FindPrefixSnapshotLocked(
                snapshot->tokens, cachedLen, cachedLen, snapshot->state.prefixImages);
            OfferPrefixSnapshotLocked({existing ? existing : snapshot, state.prefixSessionKey,
                                       promptEnd, bool(existing), {}});
        }

        state.lastPrefixSnapshotLen = cachedLen;
        state.prefixPromptLength = snapshot->state.prefixPromptLength;
    }

    bool Qwen4ExpModel::TryRestoreHistoryCache(
            std::vector<int> &inputTokens, int &cacheLen) {
        return FindHistoryForRequest(inputTokens, cacheLen, {});
    }

    bool Qwen4ExpModel::TryRestoreRequestHistory(ResponseContext *context) {
        return FindHistoryForRequest(context->currentTokens, context->cacheLen, {},
                                     TextCheckpoint(*context), context);
    }

    bool Qwen4ExpModel::TryRestoreMultimodalHistoryCache(ResponseContext *context) {
        if (context->prefixImages.empty()) context->SetMediaPrefixKeys(imageTokenId, videoTokenId);
        return FindHistoryForRequest(context->currentTokens, context->cacheLen, context->prefixImages, 0, context);
    }

    bool Qwen4ExpModel::FindHistoryForRequest(std::vector<int> &inputTokens, int &cacheLen,
            const std::vector<ResponseContext::PrefixImage> &images, int stablePrefix, const ResponseContext *request) {
        cacheLen = 0;
        if (!PrefixCacheEnabled()) return false;
        const bool lookup = inputTokens.size() > 1 && (!request || request->multimodalInput.empty() || !images.empty());
        const bool shared = kvMemConfig.enabled && KvMemBackingSlack(kvMemConfig) > 0;
        int reservation = 0;
        if (shared && request) {
            std::lock_guard<std::mutex> guard(stateMutex);
            const auto *cache = RequestAdmissionCache();
            if (cache && std::none_of(cache->requestOwners.begin(), cache->requestOwners.end(),
                                      [](const auto *owner) { return owner != nullptr; }))
                reservation = KVReservationTokens(*request, kvMemConfig.maxTokens);
        }

        std::shared_ptr<PrefixSnapshot> snapshot;
        if (threadTpState) {
            // Exclude worker updates and teardown while changing snapshot ownership.
            std::lock_guard<std::mutex> guard(threadTpState->forwardMutex);
            std::vector<Qwen4ExpModel *> models;
            for (auto &rank : threadTpState->ranks) models.push_back(rank.get());
            if (lookup) snapshot = FindCommonPrefixSnapshot(
                models, inputTokens, (int)inputTokens.size() - 1, images, reservation);
            if (shared) {
                // Each rank owns independent host planes and device storage.
                // Join the copies before admitting the request or restoring a hit.
                threadTpState->RunRanks([&](int r) {
                    std::lock_guard<std::mutex> lock(models[r]->prefixCacheMutex);
                    models[r]->PrepareSharedKvPrefixLocked(snapshot ? snapshot->ranks[r] : nullptr, reservation);
                }, false);
            }
        }
        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            if (!threadTpState && lookup) {
                // The last prompt token must still produce logits on an exact repeat.
                const int limit = int(inputTokens.size()) - 1;
                snapshot = FindPrefixSnapshotLocked(
                    inputTokens, alignedPrefix ? std::min(stablePrefix, limit) : limit, -1, images, reservation);
                // Exact repeats need only the logits row. For a short greedy
                // edit, replay the same tail as a fresh prefill if available.
                if (stablePrefix > 0 && snapshot && snapshot->cachedLen > stablePrefix &&
                    snapshot->cachedLen < int(inputTokens.size()) - 1 &&
                    snapshot->priority != PrefixSnapshot::Priority::DecodeEnd) {
                    auto boundary = FindPrefixSnapshotLocked(inputTokens, stablePrefix, stablePrefix, images, reservation);
                    if (boundary && boundary->priority == PrefixSnapshot::Priority::SharedPrompt)
                        snapshot = std::move(boundary);
                }
            }
            if (shared && !threadTpState) PrepareSharedKvPrefixLocked(snapshot, reservation);
            if (!snapshot) return false;
            if (!threadTpState) {
                // A retry can replace the chat trailer after many successful
                // appends. Keep the last common state when the matching
                // checkpoint has a longer prompt on another branch.
                using Priority = PrefixSnapshot::Priority;
                if (!kvMemConfig.enabled && images.empty() && snapshot->priority < Priority::DecodeEnd &&
                    snapshot->cachedLen < int(inputTokens.size()) - 1 &&
                    std::any_of(prefixSnapshots.begin(), prefixSnapshots.end(), [&](const auto &other) {
                        return other->priority == Priority::LatestPrompt && other->cachedLen > snapshot->cachedLen &&
                               snapshot->MatchesPrefix(other->tokens, other->state.prefixImages);
                    })) {
                    MakeRoomForSharedPromptLocked();
                    snapshot->priority = Priority::SharedPrompt;
                }
                snapshot->timestamp = ++this->prefixSnapshotTimestamp;
                snapshot->promptGeneration = prefixPromptGeneration;
            }
            PendingPrefixRestore pending;
            pending.cachedLen = snapshot->cachedLen;
            pending.tokens = inputTokens;
            pending.images = images;
            pending.snapshot = snapshot;
            this->pendingPrefixRestores.push_back(std::move(pending));
            while (this->pendingPrefixRestores.size() > 64) {
                this->pendingPrefixRestores.pop_front();
            }
        }

        cacheLen = snapshot->cachedLen;
        inputTokens.erase(inputTokens.begin(), inputTokens.begin() + cacheLen);
        return true;
    }

    bool Qwen4ExpModel::RestorePrefixSnapshot(
            ResponseContext *context,
            const std::shared_ptr<PrefixSnapshot> &snapshot) {
        if (context == nullptr || (!context->multimodalInput.empty() && context->prefixImages.empty()) ||
            snapshot == nullptr || snapshot->cachedLen != context->cacheLen) {
            return false;
        }
        if (threadTpState) return RestoreThreadTpPrefixSnapshot(context, snapshot);
        if (context->pastKeyValues.empty()) return false;
        auto *key = &context->pastKeyValues.front().first;
        if (!ClaimKvMemPrefixLane(key, snapshot)) return false;
        const bool restored = RestorePrefixSnapshot(context->pastKeyValues, context->generationConfig, snapshot,
            kvMemConfig.enabled ? KVReservationTokens(*context, kvMemConfig.maxTokens) : 0, !context->prefixImages.empty());
        // A larger reservation can invalidate an otherwise matching checkpoint.
        // Never publish a partially rewound lane to another request.
        if (!restored) ReleaseKvMemPrefixLane(key, true);
        return restored;
    }

    bool Qwen4ExpModel::RestorePrefixSnapshot(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const std::shared_ptr<PrefixSnapshot> &snapshot, int requestTokens, bool hasMedia) {
        CudaPrefillReservationScope reservation(&prefillReservation);
        if (snapshot == nullptr || (!hasMedia && !snapshot->state.prefixImages.empty()) ||
            bool(snapshot->tiered) != kvMemConfig.enabled ||
            snapshot->cachedLen <= 0 ||
            (int)snapshot->layers.size() < this->block_cnt ||
            (int)pastKeyValues.size() < this->block_cnt ||
            (int)snapshot->tokens.size() != snapshot->cachedLen) {
            return false;
        }
        if (snapshot->state.mtpState == nullptr &&
            MtpSupportsGenerationConfig(generationConfig)) {
            // A snapshot recorded while MTP was disabled cannot reconstruct
            // the missing draft KV state. Retire it and recompute once; the
            // current MTP request will then record an MTP-capable snapshot.
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            this->prefixSnapshots.erase(
                std::remove(this->prefixSnapshots.begin(),
                            this->prefixSnapshots.end(), snapshot),
                this->prefixSnapshots.end());
            return false;
        }
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const PrefixLayerSnapshot &layerSnapshot = snapshot->layers[layer];
            if (((layerSnapshot.linear || !snapshot->tiered) &&
                 (layerSnapshot.first.dims.empty() || layerSnapshot.second.dims.empty())) ||
                layerSnapshot.linear !=
                    this->IsLinearAttentionLayer(layer)) {
                return false;
            }
            if (layerSnapshot.qsaDeviceCache) {
                const int tailCount =
                    snapshot->cachedLen % this->indexerCompressRatio;
                const int blockCount =
                    snapshot->cachedLen / this->indexerCompressRatio;
                if ((tailCount > 0 &&
                     (layerSnapshot.qsaTailKeys.dims !=
                          std::vector<int>({tailCount,
                                            this->indexerHeadDim}) ||
                      layerSnapshot.qsaTailPositions.dims != (snapshot->state.UsesMediaPositions()
                          ? std::vector<int>{tailCount, 3} : std::vector<int>{tailCount}))) ||
                    (blockCount > 0 && !layerSnapshot.pagedIndex && !snapshot->tiered &&
                     layerSnapshot.qsaBlockKeys.dims !=
                         std::vector<int>({blockCount,
                                           this->indexerHeadDim}))) {
                    return false;
                }
            }
        }

        auto restoreTensor = [&](const Data &source, Data &destination,
                                bool linear, DataDevice targetDevice,
                                const std::vector<int> &targetDeviceIds)
                                -> bool {
            if (targetDevice == DataDevice::CUDA &&
                source.dataDevice == DataDevice::CUDA &&
                (targetDeviceIds.empty() ||
                 targetDeviceIds == source.dataDeviceIds)) {
                if (Qwen4IsPagedKV(source) && snapshot->state.causalServingCache && !source.cudaData) {
                    Qwen4SharePagedCache(source, destination, false);
                    return true;
                }
                return Qwen4BorrowCudaTensor(
                    source, destination, linear);
            }
            const long long cacheUid = destination.cacheUid;
            destination.FreeSpace();
            destination.CopyFrom(source);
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
            if (destination.expansionDims.size() != destination.dims.size()) {
                destination.expansionDims = destination.dims;
            }
            if (targetDevice == DataDevice::CUDA) {
                destination.ToDevice(
                    DataDevice::CUDA, targetDeviceIds, true);
                return destination.cudaData != nullptr;
            }
            destination.ToDevice(DataDevice::CPU, true);
            return destination.cpuData != nullptr;
        };

        auto restoreQsaTensor = [](const Data &source,
                                    std::shared_ptr<Data> &destination)
                                    -> bool {
            if (source.dims.empty()) {
                destination.reset();
                return true;
            }
            destination = std::make_shared<Data>();
            if (source.dataDevice == DataDevice::CUDA &&
                Qwen4BorrowCudaTensor(
                    source, *destination, true)) {
                destination->isKVCache = false;
                destination->isLinearAttention = false;
                return true;
            }
            destination->CopyFrom(source);
            destination->isKVCache = false;
            destination->isLinearAttention = false;
            destination->multiDeviceData = false;
            destination->multiDeviceDatas.clear();
            destination->ClearTensorParallelLayout();
            return (destination->dataDevice == DataDevice::CUDA &&
                    destination->cudaData != nullptr) ||
                   (destination->dataDevice == DataDevice::CPU &&
                    destination->cpuData != nullptr);
        };

        for (int layer = 0; layer < this->block_cnt; layer++) {
            const PrefixLayerSnapshot &layerSnapshot = snapshot->layers[layer];
            if (snapshot->tiered && !layerSnapshot.linear) continue;
            if (!restoreTensor(
                    layerSnapshot.first,
                    pastKeyValues[layer].first,
                    layerSnapshot.linear,
                    layerSnapshot.firstDevice,
                    layerSnapshot.firstDeviceIds) ||
                !restoreTensor(
                    layerSnapshot.second,
                    pastKeyValues[layer].second,
                    layerSnapshot.linear,
                    layerSnapshot.secondDevice,
                    layerSnapshot.secondDeviceIds)) {
                return false;
            }
        }

        RequestState restored = snapshot->state;
        restored.processedTokens = snapshot->tokens;
        const auto &activeHistory = snapshot->state.pleConvHistoryTensors[0];
        restored.pleConvHistoryTensors[0].reset();
        Qwen4CopyRuntimeTensor(activeHistory, restored.pleConvHistoryTensors[0]);
        if (snapshot->state.mtpState != nullptr) {
            restored.mtpState = CloneMtpPrefixState(
                *snapshot->state.mtpState, snapshot->cachedLen);
            if (restored.mtpState == nullptr) {
                return false;
            }
        }
        if (snapshot->tiered) {
            if (!snapshot->tiered->Restore(*this, pastKeyValues, restored, snapshot->cachedLen, requestTokens))
                return false;
            RetireKvMemSuffix(snapshot->cachedLen);
        }
        restored.mtpDisabled = !restored.mtpState;
        restored.borrowedPrefixSnapshot = snapshot;
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const PrefixLayerSnapshot &layerSnapshot =
                snapshot->layers[layer];
            if (!layerSnapshot.qsaDeviceCache) {
                continue;
            }
            std::shared_ptr<Data> tailKeys;
            std::shared_ptr<Data> tailPositions;
            std::shared_ptr<Data> blockKeys;
            if (!restoreQsaTensor(
                    layerSnapshot.qsaTailKeys, tailKeys) ||
                !restoreQsaTensor(
                    layerSnapshot.qsaTailPositions,
                    tailPositions) ||
                !restoreQsaTensor(
                    layerSnapshot.qsaBlockKeys, blockKeys)) {
                return false;
            }
            if (tailKeys != nullptr) {
                restored.indexerTailKeyTensors[layer] =
                    tailKeys;
            }
            if (tailPositions != nullptr) {
                restored.indexerTailPositionTensors[layer] =
                    tailPositions;
            }
            if (layerSnapshot.pagedIndex) {
                Qwen4BindPagedIndex(pastKeyValues[layer].first, snapshot->cachedLen, PagedIndexTokenLimit(), blockKeys);
            }
            if (blockKeys != nullptr) {
                restored.indexerBlockKeyTensors[layer] =
                    blockKeys;
            }
        }
        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            restored.prefixRequestId = ++this->prefixRequestCounter;
            if (restored.prefixRequestId <= 0) {
                restored.prefixRequestId = 1;
                this->prefixRequestCounter = 1;
            }
        }
        // Choose the destination layout once, including on every TP rank.
        // A pre-image checkpoint can serve either text or another attachment.
        SetPositionLayout(restored, hasMedia ? PositionLayout::Media : PositionLayout::Text);
        restored.lastPrefixSnapshotLen = snapshot->cachedLen;
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            this->requestStates[&pastKeyValues[0].first] =
                std::move(restored);
        }
        return true;
    }

} // namespace q4core
