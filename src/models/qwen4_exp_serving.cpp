#include "core/environment.h"
#include "devices/cuda/linear_policy.cuh"
#include "core/generation.h"
#include "core/pages.h"
#include "core/weights.h"
#include "qwen4_ple_history.h"
#include "models/qwen4_prefill_capture.h"
#include "devices/cuda/mapped-experts.h"
#include "../../app/memory.h"
#include "../../app/replay_policy.h"
#include "qwen_dflash_runtime.h"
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
#include "models/qwen4_paged_cache.h"
#include "devices/cpu/alivethreadpool.h"
#include "devices/disk/diskdevice.h"
#include "executor.h"
#include "gguf.h"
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
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "qwen4_exp_slot.h"
#include "qwen4_exp_helpers.h"
#include "qwen4_exp_graph_policy.h"
#include "qwen4_exp_transfer.h"
#include "qwen4_exp_decode_scope.h"
#include "qwen4_exp_staging.h"

namespace q4core {
    void Qwen4ExpModel::OnResponseContextCreated(ResponseContext *context) {
        if (context == nullptr) {
            return;
        }
        if (SupportsPrefillBatching() && !context->pastKeyValues.empty()) {
            std::lock_guard<std::mutex> guard(stateMutex);
            requestStates[&context->pastKeyValues.front().first].cacheOwner = &context->pastKeyValues;
            return;
        }
        // Admission can defer the first prefix lookup until after this request state
        // is created. The first (cold) forward still needs the media identity to publish.
        if (!context->multimodalInput.empty()) {
            if (context->prefixImages.empty()) context->SetMediaPrefixKeys(imageTokenId, videoTokenId);
            // Stop-token masking compares physical KV length against the expanded
            // prompt, including visual placeholders, on every verification row.
            context->generationConfig.input_token_length = context->inputTokens;
        }
        context->generationConfig.causalServingCache = true;
        if (!context->pastKeyValues.empty()) {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            this->decodeCudaGraphStates.erase(
                &context->pastKeyValues[0].first);
        }
        std::shared_ptr<PrefixSnapshot> snapshot;
        if (context->cacheLen > 0) {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            for (auto it = this->pendingPrefixRestores.begin();
                 it != this->pendingPrefixRestores.end(); ++it) {
                if (it->cachedLen == context->cacheLen &&
                    it->tokens == context->allTokens && it->images == context->prefixImages) {
                    snapshot = it->snapshot;
                    this->pendingPrefixRestores.erase(it);
                    break;
                }
            }
        }

        bool restored = false;
        if (snapshot != nullptr) {
            // Cache materialization allocates and copies CUDA tensors.  Use
            // the same exclusion as the generic history-cache restore so a
            // newly launched request cannot interleave those copies with an
            // already running Forward call.
            std::lock_guard<std::mutex> guard(this->forwardLocker);
            restored = RestorePrefixSnapshot(context, snapshot);
        }
        if (restored) {
            {
                std::lock_guard<std::mutex> guard(stateMutex);
                auto &state = requestStates[&context->pastKeyValues.front().first];
                state.cacheOwner = &context->pastKeyValues;
                if (kvMemConfig.enabled) state.kvMemTokens = KVReservationTokens(*context, kvMemConfig.maxTokens);
                state.prefixSessionKey = context->requestMetadata.sessionKey;
                state.prefixImages = context->prefixImages;
                if (context->multimodalInput.empty())
                    state.sharedPromptBoundary = TextCheckpoint(*context);
                if (threadTpState && !state.prefixImages.empty()) {
                    state.processedTokens = snapshot->tokens;
                    state.hasMultimodalInput = true;
                }
            }
            // The suffix starts at the restored position. Admission reserves
            // its writable GDN state separately on the first forward.
            context->preTokens = context->cacheLen;
            context->intParams["add_special_tokens"] = 0;
            if (context->currentTokens.size() == 1) {
                context->intParams["promptLen"] = context->cacheLen;
                context->intParams["index"] = 0;
            } else {
                context->intParams["promptLen"] =
                    context->cacheLen + context->currentTokens.size();
                context->intParams["index"] = -1;
            }
            return;
        }

        if (context->cacheLen > 0) {
            for (int layer = 0;
                 layer < (int)context->pastKeyValues.size(); layer++) {
                const bool linear = layer < this->block_cnt &&
                    this->IsLinearAttentionLayer(layer);
                Qwen4ResetCacheTensor(
                    context->pastKeyValues[layer].first, linear);
                Qwen4ResetCacheTensor(
                    context->pastKeyValues[layer].second, linear);
            }
            context->cacheLen = 0;
            context->currentTokens = context->allTokens;
            context->preTokens = 0;
            context->intParams.clear();
        }

        const int layerCount = std::min(
            this->block_cnt, (int)context->pastKeyValues.size());
        for (int layer = 0; layer < layerCount; layer++) {
            if (!this->IsLinearAttentionLayer(layer)) {
                continue;
            }
            context->pastKeyValues[layer].first.isLinearAttention = true;
            context->pastKeyValues[layer].second.isLinearAttention = true;
        }
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            if (!context->pastKeyValues.empty()) {
                auto &state = this->requestStates[&context->pastKeyValues[0].first];
                state = RequestState();
                if (kvMemConfig.enabled)
                    state.kvMemTokens = KVReservationTokens(*context, kvMemConfig.maxTokens);
                state.cacheOwner = &context->pastKeyValues;
                state.prefixSessionKey = context->requestMetadata.sessionKey;
                state.hasMultimodalInput = !context->multimodalInput.empty();
                if (!state.hasMultimodalInput)
                    state.sharedPromptBoundary = TextCheckpoint(*context);
                state.prefixImages = context->prefixImages;
                // Bounded text serving slots retain fixed KV and graph storage.
                // TP owns equivalent slots in its rank workers. Prefix restores
                // and short-context attention retain their established path.
                state.reusableGraphRequest = GetBackendOptions().cudaGraph && !autoWarmupRunning.load() &&
                    !threadTpState && threadTpRank < 0 &&
                    servingCache && !(kvMemConfig.enabled && maxBatch > 1) &&
                    Qwen4CudaOnlyDeviceMap(deviceMap) && !GetKVCacheInCPU() &&
                    !saveHistoryChat && !PrefixCacheEnabled() &&
                    !state.hasMultimodalInput && context->cacheLen == 0 &&
                    (int)context->allTokens.size() >= indexerBudget;
            }
        }
    }

    Qwen4ExpModel::ServingCache *Qwen4ExpModel::RequestAdmissionCache() const {
        if (threadTpState && !threadTpState->ranks.empty())
            return threadTpState->ranks.front()->servingCache.get();
        return servingCache.get();
    }

    bool Qwen4ExpModel::ManagesPagedKVAdmission() const {
        return !kvMemConfig.enabled && GetPagedKVCacheManager(kvCacheId, true) != nullptr;
    }

    bool Qwen4ExpModel::SupportsKVReplay() const {
        return maxBatch > 1 && executionMode == ExecutionMode::Gpu && ManagesPagedKVAdmission();
    }

    bool Qwen4ExpModel::CanReplayKV(const ResponseContext &context) const {
        if (context.multimodalInput.empty()) return ModelRuntime::CanReplayKV(context);
        // The request retains native frames or prepared embeddings until removal.
        // Prepared media must also retain the position delta for text continuation.
        auto has = [&](const char *name) {
            const auto it = context.multimodalInput.find(name);
            return it != context.multimodalInput.end() && !it->second.empty() && it->second.front();
        };
        return has("image_frames") || has("video_frames") ||
            ((has("image_embeds") || has("video_embeds")) && has("mm_token_type_ids") &&
             has("mrope_position_ids") && has("mrope_position_delta"));
    }

    bool Qwen4ExpModel::HasKVForNextStep() const {
        std::lock_guard<std::mutex> guard(stateMutex);
        auto *cache = RequestAdmissionCache();
        return !cache || HasServingCapacity(*cache, nullptr, 1);
    }

    bool Qwen4ExpModel::HasServingCapacity(const ServingCache &cache, const ResponseContext *candidate, int horizon) const {
        if (kvMemConfig.enabled && maxBatch == 1) return true;
        const auto *pool = kvMemConfig.enabled ? nullptr : GetPagedKVCacheManager(kvCacheId, true);
        if (!kvMemConfig.enabled && !pool) return true;
        const int limit = pool ? std::min(tokensLimit, max_positions) : kvMemConfig.maxTokens;
        // Paged KV reserves physical pages including lookahead. KVMem reserves
        // logical tokens; its host budget already includes per-slot lookahead.
        int64_t reservedTokens = 0, reservedPages = 0;
        auto reserve = [&](const ResponseContext &owner) {
            const int64_t tokens = KVReservationTokens(owner, limit, horizon);
            reservedTokens += tokens;
            if (pool) reservedPages += (tokens + cache.verifyLookahead + pool->pageLen - 1) / pool->pageLen;
        };
        if (candidate) reserve(*candidate);
        for (const auto *owner : cache.requestOwners) if (owner) reserve(*owner);
        return reservedTokens <= tokensLimit && (!pool || reservedPages <= pool->maxPages);
    }

    bool Qwen4ExpModel::CanAdmitResponseContext(const ResponseContext *context) const {
        std::lock_guard<std::mutex> guard(stateMutex);
        auto *cache = RequestAdmissionCache();
        if (!cache || cache->requestOwners.empty()) return true;
        const auto &owners = cache->requestOwners;
        return std::find(owners.begin(), owners.end(), context) != owners.end() ||
            (std::find(owners.begin(), owners.end(), nullptr) != owners.end() &&
             HasServingCapacity(*cache, context, GetKVAdmissionWindow()));
    }

    bool Qwen4ExpModel::TryAdmitResponseContext(ResponseContext *context) {
        std::lock_guard<std::mutex> guard(stateMutex);
        auto *cache = RequestAdmissionCache();
        if (!cache || cache->requestOwners.empty()) return true;
        auto &owners = cache->requestOwners;
        if (std::find(owners.begin(), owners.end(), context) != owners.end()) return true;
        auto slot = std::find(owners.begin(), owners.end(), nullptr);
        if (slot == owners.end() || !HasServingCapacity(*cache, context, GetKVAdmissionWindow())) return false;
        if (!cache->kvPrefixOwners.empty()) {
            if (!context || context->pastKeyValues.empty()) return false;
            if (!ClaimKvMemPrefixLane(&context->pastKeyValues.front().first, nullptr)) return false;
        }
        *slot = context;
        return true;
    }

    void Qwen4ExpModel::OnResponseContextFinished(ResponseContext *context) {
        if (!context || !context->isEnding) return;
        if (kvMemConfig.enabled ? (maxBatch <= 1 && !PrefixCacheEnabled()) : !SupportsKVReplay()) return;
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            auto *cache = RequestAdmissionCache();
            if (!cache || std::find(cache->requestOwners.begin(), cache->requestOwners.end(),
                                    context) == cache->requestOwners.end()) return;
        }
        // The output queue may outlive its request. Release graphs, pinned KV
        // and recurrent pages before the scheduler admits the next owner.
        OnResponseContextRemoved(context);
        if (!kvMemConfig.enabled) ModelRuntime::ReleaseKVForReplay(context);
        context->pastKeyValues.clear();
        // The scheduler still visits each layer descriptor after this callback.
        context->pastKeyValues.resize(block_cnt);
    }

    void Qwen4ExpModel::ReleaseKVForReplay(ResponseContext *context) {
        OnResponseContextRemoved(context);
        ModelRuntime::ReleaseKVForReplay(context);
        for (int layer = 0; layer < block_cnt; ++layer) {
            auto &kv = context->pastKeyValues[layer];
            Qwen4ResetCacheTensor(kv.first, IsLinearAttentionLayer(layer));
            Qwen4ResetCacheTensor(kv.second, IsLinearAttentionLayer(layer));
        }
        context->cacheLen = 0;
        OnResponseContextCreated(context);
    }

    void Qwen4ExpModel::OnResponseContextRemoved(ResponseContext *context) {
        if (context == nullptr) {
            return;
        }
        const bool failed = context->replayingKV || context->error != ResponseContextErrorNone;
        const bool completed = !failed && !context->isAbort;
        if (!context->pastKeyValues.empty())
            RemoveDecodeServingRequest(&context->pastKeyValues.front().first, completed);
        std::lock_guard<std::mutex> guard(this->stateMutex);
        if (!context->pastKeyValues.empty()) {
            if (failed && kvMemConfig.enabled && maxBatch > 1)
                DiscardFailedKvPrefix(context->pastKeyValues);
            RemoveThreadTpRequest(&context->pastKeyValues[0].first, completed);
            this->decodeCudaGraphStates.erase(
                &context->pastKeyValues[0].first);
            if (completed)
                RecycleQsaHostMirrors(&context->pastKeyValues[0].first);
            this->requestStates.erase(&context->pastKeyValues[0].first);
            if (requestStates.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
        }
        if (auto *cache = RequestAdmissionCache()) {
            // Aborting a generation does not invalidate its earlier prompt.
            if (!context->pastKeyValues.empty())
                ReleaseKvMemPrefixLane(&context->pastKeyValues.front().first, failed);
            auto &owners = cache->requestOwners;
            auto slot = std::find(owners.begin(), owners.end(), context);
            if (slot != owners.end()) *slot = nullptr;
        }
    }

    size_t Qwen4ExpModel::KvMemGraphScratchBytes() const {
        if (!kvMemConfig.enabled || maxBatch <= 1 || !threadTpState || !engineOptions.mtp ||
            executionMode != ExecutionMode::Gpu || threadTpState->ranks.empty()) return 0;
        // Only charge for graphs retained after warmup. The largest verifier
        // is captured first, starting with a single request.
        for (const auto &rank : threadTpState->ranks)
            if (!rank->HasCapturedIndirectGraph(1, engineOptions.mtp + 1)) return 0;
        return HcPrefillScratchBytes(kvMemConfig.prefillTokens);
    }

    void Qwen4ExpModel::PreCaptureServingGraphs() {
        if (threadTpRank >= 0) return;
        const bool stagedDecode = GraphPolicy::StagedDecode(*this);
        const bool hybridMtp = GraphPolicy::HybridMtp(*this);
        if (!GetBackendOptions().cudaGraph ||
            GetKVCacheInCPU() || (dataType != DataType::FLOAT16 && dataType != DataType::BFLOAT16) ||
            !Qwen4CudaOnlyDeviceMap(deviceMap)) return;

        const bool isTp = threadTpState != nullptr;
        const bool residentTp = isTp && threadTpState->hybrid.hostMoe;
        if (residentTp) {
            // Ordinary warmup runs before the KV loan. Only pre-capture
            // after every rank has a complete cache and the same MTP mode.
            if (maxBatch != 1 || threadTpState->hasDFlash || threadTpState->ranks.empty() ||
                !engineOptions.mtp || dataType != FLOAT16) return;
            for (auto &rank : threadTpState->ranks) {
                if (!rank->CanUseResidentExperts()) return;
                Qwen4CudaDeviceGuard guard({threadTpState->devices[rank->threadTpRank]});
                if (!Q4CudaResidentExpertsReady(rank->weights, block_cnt)) return;
            }
        } else if (executionMode != ExecutionMode::Gpu && !stagedDecode && !hybridMtp) return;
        if (isTp ? (threadTpState->ranks.empty() || !threadTpState->ranks.front()->servingCache)
                 : !servingCache) return;
        const bool hasDraft = isTp ? threadTpState->hasDFlash : bool(dflash);
        const int nativeDrafts = hasDraft ? 0 : engineOptions.mtp;
        const auto *nativeOwner = isTp ? threadTpState->ranks.front().get() : this;
        if (nativeDrafts && !residentTp && !nativeOwner->UsesNativeMtpServingGraphs()) return;

        constexpr int maxPrecap = 32;
        // A single MTP stream reuses the largest verifier's scratch for
        // shorter proposals. Check headroom again before each capture.
        const bool singleMtp = nativeDrafts && maxBatch == 1 && isTp && !residentTp;
        const bool singleSpine = hasDraft && nativeOwner->dflash && nativeOwner->dflash->IsDSpine2();
        constexpr long long singleMtpReserve = 512LL << 20;
        const size_t minFreeBytes = (hybridMtp || singleMtp || singleSpine) ? singleMtpReserve :
            (stagedDecode ? 1ULL : 4ULL) << 30;
        const int limit = std::min(std::max(1, maxBatch), qwen4::BatchQsaPackCapacity());
        int maxBs = (stagedDecode || hybridMtp) ? 1 : std::min(limit, maxPrecap);
        const int drafts = hasDraft ? (isTp ? threadTpState->dflashLookahead : dflash->Lookahead()) : nativeDrafts;
        const int verifyRows = drafts + 1;
        if (maxBs < 1 || verifyRows > (nativeDrafts ? 9 : 8)) return;
        constexpr int promptLen = 16, maxCaptureRounds = 4;
        int warmTokens = 0;
        int64_t kvReserve = 0;
        if (kvMemConfig.enabled) {
            // Only descriptor-based graphs can outlive these temporary KV tables.
            if (!nativeDrafts || maxBs < 2 || residentTp || executionMode != ExecutionMode::Gpu) return;
            if (isTp) {
                for (auto &rank : threadTpState->ranks) {
                    Qwen4CudaDeviceGuard guard({threadTpState->devices[rank->threadTpRank]});
                    if (!GraphPolicy::SupportsIndirectKvMem(*rank)) return;
                }
            } else if (!GraphPolicy::SupportsIndirectKvMem(*this)) return;
            // Leave room for the pending suffix and draft even if every proposal is accepted.
            const auto pool = KvMemPoolTokens(kvMemConfig);
            while (maxBs > 0) {
                warmTokens = promptLen + maxCaptureRounds * maxBs * drafts * verifyRows + 2 * verifyRows;
                if (warmTokens <= std::min(kvMemConfig.maxTokens, Qwen4KvMem::deviceIndexTokens) &&
                    int64_t(warmTokens) * maxBs <= pool) break;
                --maxBs;
            }
            if (!maxBs) return;
            // Request-owned hot pages and maps are allocated only after warmup.
            kvReserve = KvMemServingBytes().device;
        }
        const bool strictMtp = engineOptions.strict && nativeDrafts && !isTp;
        auto hasFreeHeadroom = [&](int bs) {
            // Strict replay needs every single-lane width. Check the same
            // minimum as single-stream TP after reclaiming idle warmup blocks.
            if (strictMtp && bs == 1) {
                if (Q4CudaGetFreeSize() >= singleMtpReserve) return true;
                Q4CudaReleaseIdleCachedBuffers(Q4CudaGetDevice());
                return Q4CudaGetFreeSize() >= singleMtpReserve;
            }
            if (warmTokens) {
                if (!isTp) return Qwen4KvAvailableBytes(Q4CudaGetDevice()) > kvReserve;
                for (int dev : threadTpState->devices)
                    if (Qwen4KvAvailableBytes(dev) <= kvReserve) return false;
                return true;
            }
            const auto freeSizes = Q4CudaGetFreeSizes();
            if (isTp) {
                for (int dev : threadTpState->devices) {
                    if (dev >= 0 && dev < int(freeSizes.size()) &&
                        size_t(std::max<long long>(0, freeSizes[dev])) < minFreeBytes) return false;
                }
            } else {
                const int dev = Q4CudaGetDevice();
                if (dev >= 0 && dev < int(freeSizes.size()) &&
                    size_t(std::max<long long>(0, freeSizes[dev])) < minFreeBytes) return false;
            }
            return true;
        };

        const auto &cache = nativeOwner->servingCache;
        const int stride = hasDraft ? cache->graphBatchStride : 0;
        if (stride) maxBs = limit;
        const int captureStride = strictMtp ? fastq4::strictMtpStride(maxBs, max_positions, nativeDrafts) : stride;
        std::vector<int> warmBatches;
        for (int bs = 1; bs <= maxBs; ++bs) {
            if (ServingCache::GraphBatchPrefix(bs, maxBs, captureStride) == bs) warmBatches.push_back(bs);
        }
        if (hasDraft) {
            const int device = isTp ? threadTpState->devices.front() : servingCache->layers.front().first->dataDeviceIds.front();
            Qwen4CudaDeviceGuard guard({device});
            (isTp ? threadTpState->ranks.front()->dflash : dflash)->ReserveDFlashProposalSlots(device, maxBs);
        }

        // Drop any stale pre-ReserveServingCache dense-KV graph before capturing paged-KV graphs.
        if (isTp) {
            for (auto &rk : threadTpState->ranks) rk->ClearServingBatchGraphs();
        } else {
            ClearServingBatchGraphs();
        }
        // A warmup prompt for every lane is only useful if at least one
        // verification graph fits after reserving the paged cache.
        if (nativeDrafts && !hasFreeHeadroom(1)) return;

        const auto t0 = std::chrono::steady_clock::now();
        struct ClearWarmupScope {
            std::atomic<bool> &flag;
            bool prev;
            explicit ClearWarmupScope(std::atomic<bool> &f) : flag(f), prev(f.exchange(false)) {}
            ~ClearWarmupScope() { flag.store(prev); }
        } clearWarmup(autoWarmupRunning);

        std::vector<std::vector<std::pair<Data, Data>>> caches(maxBs);
        auto setPreCapturing = [&](int rows, bool indexed = false) {
            auto setMode = [&](ServingCache &target) {
                target.preCapturingRows = rows;
                target.preCapturingIndexedQsa = indexed;
            };
            if (isTp) {
                for (auto &rank : threadTpState->ranks) setMode(*rank->servingCache);
            } else setMode(*servingCache);
        };
        auto cleanupAll = [&]() {
            setPreCapturing(0);
            if (threadTpState) {
                threadTpState->RunRanks([](int) { ForceDeviceSync(); });
            } else {
                ForceDeviceSync();
            }
            for (auto &c : caches) ClearWarmupCache(c);
        };
        struct CleanupGuard {
            std::function<void()> fn;
            ~CleanupGuard() { if (fn) fn(); }
        } guard{cleanupAll};
        setPreCapturing(verifyRows);

        const int vocab = std::max(16, Qwen4DictInt(weight.dicts, "vocab_size", 1024));
        GenerationConfig cfg;
        cfg.input_token_length = promptLen;
        cfg.causalServingCache = true;
        cfg.output_token_limit = warmTokens ? warmTokens - promptLen : 2048;
        cfg.do_sample = true;
        cfg.top_k = 20;
        cfg.top_p = 0.95f;
        cfg.temperature = 0.7f;

        std::vector<int> tokens(maxBs, 1);
        std::vector<int> positions(maxBs, promptLen);
        Data emptyMask;
        std::vector<float> prefillPos(promptLen);
        for (int t = 0; t < promptLen; ++t) prefillPos[t] = float(t);
        Data prefillPosData(DataType::FLOAT32, {1, promptLen}, prefillPos);

        try {
            for (int i = 0; i < maxBs; ++i) {
                caches[i].reserve(this->block_cnt);
                for (int layer = 0; layer < this->block_cnt; ++layer) {
                    const DataType cacheType = this->IsLinearAttentionLayer(layer)
                        ? DataType::FLOAT32 : this->dataType;
                    caches[i].emplace_back(Data(cacheType), Data(cacheType));
                }
                std::vector<float> ids(promptLen);
                uint32_t seed = uint32_t(i + 1) * 2654435761u;
                for (int t = 0; t < promptLen; ++t) {
                    seed = seed * 1664525u + 1013904223u;
                    ids[t] = float(1 + (seed % uint32_t(std::min(vocab - 1, 10000))));
                }
                Data inputIds(DataType::FLOAT32, {1, promptLen}, ids);
                if (warmTokens) {
                    std::lock_guard<std::mutex> lock(stateMutex);
                    requestStates[&caches[i].front().first].kvMemTokens = warmTokens;
                }
                tokens[i] = Forward(inputIds, emptyMask, prefillPosData, caches[i], cfg);
                positions[i] = promptLen;
            }

            auto drainPending = [&](int i) {
                for (int guardStep = 0; guardStep < 32 && HasPendingOutputTokens(&caches[i].front().first); ++guardStep) {
                    Data oneId(DataType::FLOAT32, {1, 1}, {float(tokens[i])});
                    Data onePos(DataType::FLOAT32, {1, 1}, {float(positions[i])});
                    std::vector<Data*> masks{&emptyMask};
                    std::vector<Data*> posPtrs{&onePos};
                    std::vector<int> seqLens{1};
                    std::vector<std::vector<std::pair<Data, Data>>*> cachePtrs{&caches[i]};
                    std::vector<GenerationConfig> cfgs{cfg};
                    auto out = ForwardRequests(oneId, masks, posPtrs, seqLens, cachePtrs, cfgs,
                                               LastTokensManager(1, 0), nullptr);
                    tokens[i] = out[0];
                    positions[i]++;
                }
            };

            auto allRanksCaptured = [&](int bs) {
                const int rows = cache->preCapturingRows;
                if (isTp) {
                    return std::all_of(threadTpState->ranks.begin(), threadTpState->ranks.end(),
                        [&](const auto &rk) { return rk->HasCapturedIndirectGraph(bs, rows); });
                }
                // Native draft graphs keep the maximum first-step shape and a
                // single-row continuation regardless of the verified prefix.
                return HasCapturedIndirectGraph(bs, rows) &&
                    (!nativeDrafts || (HasCapturedIndirectGraph(bs, verifyRows, true) &&
                        (nativeDrafts == 1 || HasCapturedIndirectGraph(bs, 1, true))));
            };
            auto captureShape = [&](int bs) {
                int realRounds = 0;
                while (realRounds < 2 || (!allRanksCaptured(bs) && realRounds < maxCaptureRounds)) {
                    for (int i = 0; i < bs; ++i) drainPending(i);
                    std::vector<float> ids(bs);
                    std::vector<Data> posData;
                    posData.reserve(bs);
                    std::vector<Data*> masks(bs, &emptyMask);
                    std::vector<Data*> posPtrs(bs);
                    std::vector<int> seqLens(bs, 1);
                    std::vector<std::vector<std::pair<Data, Data>>*> cachePtrs(bs);
                    std::vector<GenerationConfig> cfgs(bs, cfg);
                    for (int i = 0; i < bs; ++i) {
                        ids[i] = float(tokens[i]);
                        posData.emplace_back(DataType::FLOAT32, std::vector<int>{1, 1},
                                             std::vector<float>{float(positions[i])});
                        posPtrs[i] = &posData.back();
                        cachePtrs[i] = &caches[i];
                    }
                    Data inputIds(DataType::FLOAT32, {1, bs}, ids);
                    auto out = ForwardRequests(inputIds, masks, posPtrs, seqLens, cachePtrs, cfgs,
                                               LastTokensManager(bs, 0), nullptr);
                    for (int i = 0; i < bs; ++i) {
                        tokens[i] = out[i];
                        positions[i]++;
                    }
                    ++realRounds;
                }
                return allRanksCaptured(bs);
            };
            // Smaller serial replays can use scratch pinned at the largest shape.
            if (stride) std::reverse(warmBatches.begin(), warmBatches.end());
            bool adaptive = false;
            if (drafts > 1) nativeOwner->DraftMinProbability(&adaptive, true);
            const int minRows = adaptive ? 2 : verifyRows;
            const bool canIndex = std::min(max_positions, tokensLimit) > indexerBudget;
            // Prepare the maximum width first. Both QSA layouts occupy one
            // cache entry, so shorter prefixes must only use the remaining slots.
            const size_t capacity = GraphPolicy::IndirectCapacity(maxBatch);
            size_t entries = 0;
            struct CaptureCounts {
                int captured = 0, indexed = 0, plannedIndexed = 0;
            } full, prefixes;
            for (int rows = verifyRows; rows >= minRows; --rows) {
                setPreCapturing(rows);
                auto &counts = rows == verifyRows ? full : prefixes;
                std::vector<int> indexedBatches;
                for (int bs : warmBatches) {
                    // Strict replay also needs one single-request graph for every
                    // narrower width and the final decode row. Leave their LRU
                    // entries free before considering optional drain batches.
                    if (engineOptions.strict && nativeDrafts && bs > 1 &&
                        entries + size_t(rows-minRows) + 1 >= capacity) continue;
                    const bool bothLayouts = canIndex && GraphPolicy::ShortQsa(*nativeOwner, bs, rows);
                    if (bothLayouts) ++counts.plannedIndexed;
                    if (++entries > capacity || !hasFreeHeadroom(bs) || !captureShape(bs)) continue;
                    ++counts.captured;
                    if (bothLayouts) indexedBatches.push_back(bs);
                }
                // Use the same real KV pages and positions, changing only the QSA layout.
                setPreCapturing(rows, true);
                for (int bs : indexedBatches) {
                    if (!hasFreeHeadroom(bs)) break;
                    if (captureShape(bs)) ++counts.indexed;
                }
            }
            if (adaptive)
                std::printf("[fastq4] Qwen4 pre-captured adaptive verify variants: %d/%d.\n",
                            prefixes.captured + prefixes.indexed,
                            (verifyRows - minRows) * int(warmBatches.size()) + prefixes.plannedIndexed);
            const double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            const char *graphName = singleSpine ? "DSpine2 verify" : hasDraft ? "DFlash2 verify+draft" : "decode";
            if (nativeDrafts) graphName = isTp ? "MTP verify" : "MTP verify+draft";
            if (captureStride > 1) {
                std::printf("[fastq4] Qwen4 target graph batch stride: %d (intermediate batches split across graphs).\n",
                            captureStride);
            }
            std::printf("[fastq4] Qwen4 pre-captured %s graphs: %d/%d (bs=1..%d, rows=%d) in %.2fs.\n",
                        graphName, full.captured, int(warmBatches.size()), maxBs, verifyRows, secs);
            if (full.plannedIndexed)
                std::printf("[fastq4] Qwen4 pre-captured indexed QSA variants: %d/%d.\n",
                            full.indexed, full.plannedIndexed);
            std::fflush(stdout);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[fastq4] Qwen4 serving graph pre-capture skipped: %s\n", e.what());
        }
    }

    void Qwen4ExpModel::ClearWarmupCache(std::vector<std::pair<Data, Data>> &cache) {
        if (cache.empty()) return;
        RemoveThreadTpRequest(&cache[0].first);
        if (threadTpState) {
            std::lock_guard<std::mutex> guard(threadTpState->forwardMutex);
            threadTpState->ReleaseCache(nullptr, threadTpState->idleCache);
        }
        std::lock_guard<std::mutex> guard(this->stateMutex);
        this->decodeCudaGraphStates.erase(&cache[0].first);
        this->requestStates.erase(&cache[0].first);
        if (requestStates.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
        cache.clear();
    }

    void Qwen4ExpModel::ReserveServingCache(
            std::vector<std::pair<Data, Data>> &warmupCache) {
        if (GetKVCacheInCPU() || servingCache != nullptr || warmupCache.empty()) return;
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<std::pair<Qwen4ExpModel *, Cache *>> targets;
        if (threadTpState) {
            auto found = threadTpState->caches.find(&warmupCache.front().first);
            if (found == threadTpState->caches.end()) return;
            auto &entry = *found->second;
            for (size_t rank = 0; rank < threadTpState->ranks.size(); ++rank) {
                targets.emplace_back(threadTpState->ranks[rank].get(),
                    rank == 0 && !entry.ownsRankZero
                        ? &warmupCache : &entry.ranks[rank]);
            }
        } else {
            targets.emplace_back(this, &warmupCache);
        }
        if (std::all_of(targets.begin(), targets.end(), [](const auto &target) {
                return target.first->servingCache != nullptr;
            })) return;

        struct Shape {
            DataType type;
            std::vector<int> dims;
            int device;
            bool transposed;
        };
        struct DeviceBudget {
            long long kv = 0, fixed = 0, additional = 0, continuedPrefill = 0;
            long long kvLayers = 0, maxLayerKv = 0, retainedKv = 0;
            long long expertSlack = 0, expertHeadroom = 0;
            std::optional<long long> expertReserve;
            long long privateGraphRow = 0, sharedGraphRow = 0;
            long long linearRecordRow = 0, linearUpdateRow = 0;
        };
        const int ratio = std::max(1, indexerCompressRatio);
        const int fullPageLen = std::max(1, GetPageLen());
        const bool pagedIndex = SupportsPagedQsaIndex(fullPageLen);
        const bool tieredKv = kvMemConfig.enabled;
        std::map<int, DeviceBudget> budgets;
        std::vector<std::vector<std::pair<Shape, Shape>>> shapes;
        for (const auto &target : targets) {
            if (target.second->size() != (size_t)block_cnt) return;
            std::vector<std::pair<const Data *, const Data *>> sources;
            for (const auto &kv : *target.second) {
                sources.emplace_back(&kv.first, &kv.second);
            }
            const auto state = target.first->requestStates.find(&target.second->front().first);
            if (state != target.first->requestStates.end() && state->second.mtpState) {
                const auto &mtp = *state->second.mtpState;
                if (!mtp.key.dims.empty()) sources.emplace_back(&mtp.key, &mtp.value);
            }
            shapes.emplace_back();
            for (int layer = 0; layer < (int)sources.size(); ++layer) {
                const bool linear = layer < block_cnt && IsLinearAttentionLayer(layer);
                for (const Data *tensor : {sources[layer].first, sources[layer].second}) {
                    if (tensor->dataDevice != DataDevice::CUDA ||
                        tensor->cudaData == nullptr || tensor->dataDeviceIds.size() != 1) return;
                    auto &budget = budgets[tensor->dataDeviceIds.front()];
                    if (linear) {
                        budget.fixed += tensor->GetBytes();
                    } else {
                        if (tensor->dims.size() != 3) return;
                        const long long row = GetDataBytes(tensor->dataType, 1,
                            (long long)tensor->dims[0] * tensor->dims[2]);
                        budget.kv += row;
                        if (tieredKv) budget.maxLayerKv = std::max(budget.maxLayerKv, 2 * row);
                    }
                }
                auto shapeOf = [](const Data &tensor) {
                    return Shape{tensor.dataType, tensor.dims, tensor.dataDeviceIds.front(),
                                 tensor.isLinearAttentionTransposed};
                };
                shapes.back().emplace_back(shapeOf(*sources[layer].first),
                                           shapeOf(*sources[layer].second));
                if (!linear) {
                    // The compressed index costs one FP32 row per compression group.
                    auto &budget = budgets[sources[layer].first->dataDeviceIds.front()];
                    ++budget.kvLayers;
                    // RetainQsaKvMemStorage keeps this allocation for one
                    // serving slot. The free-memory sample already excludes it.
                    if (tieredKv && maxBatch <= 1) {
                        if (const auto *storage = Qwen4GetKvMem(*sources[layer].first))
                            budget.retainedKv += storage->gpuBytes;
                    }
                    budget.additional += ((long long)indexerHeadDim * sizeof(float) + ratio - 1) / ratio;
                    if (pagedIndex) {
                        const int page = fullPageLen;
                        const int slots = std::max(1, maxBatch);
                        budget.additional += (2LL * slots * sizeof(float) + page - 1) / page;
                        budget.fixed += 2LL * ratio * (indexerHeadDim + 3) * sizeof(float);
                    }
                }
            }
        }
        const bool hasMtp = std::any_of(shapes.begin(), shapes.end(), [&](const auto &layers) {
            return layers.size() > (size_t)block_cnt;
        });
        // TP binds the draft weights and peer vocabulary shards on rank zero.
        // The parent may still own a configuration-only draft instance.
        const auto *servingDraft = targets.front().first->dflash.get();
        const int lookahead = servingDraft ? servingDraft->Lookahead()
            : (threadTpOwner && threadTpOwner->hasDFlash ? threadTpOwner->dflashLookahead
               : (hasMtp ? engineOptions.mtp : 0));
        const int linearSlots = std::max(1, maxBatch);
        long long totalBytesPerToken = 0, totalFixedBytes = 0;
        for (auto &[device, budget] : budgets) {
            budget.fixed = (budget.fixed + lookahead * budget.kv) * linearSlots;
            totalBytesPerToken += budget.kv;
            totalFixedBytes += budget.fixed;
            uint64_t reserve;
            if (autoWarmupRunning.load() && GetMoeCudaCacheReserve(device, reserve)) budget.expertReserve = reserve;
        }
        if (totalBytesPerToken == 0) return;
        // max_positions limits each request. The physical pool is shared by
        // all admitted requests and must honor their aggregate token budget.
        const long long speculativeSlots = (long long)lookahead * linearSlots;
        const bool autoCapacity = GetMaxTokens() <= 0 && !tieredKv;
        const bool reservePrefixTail = autoCapacity && PrefixCacheEnabled() && fullPageLen > 1;
        const auto poolPages = [&](long long tokens) {
            // Requests do not share their writable tail pages. Bound the sum
            // of their individually rounded page counts for any split of tokens.
            const long long slots = std::min<long long>(tokens, linearSlots);
            const long long rounding = (long long)lookahead + fullPageLen - 1;
            // A pinned, partially filled prompt page needs a private copy
            // when decode appends to it. Count that copy in the solver too.
            const long long tails = reservePrefixTail && tokens > slots * fullPageLen ? slots : 0;
            return tails + std::min(slots * ((max_positions + rounding) / fullPageLen),
                                    (tokens + slots * rounding) / fullPageLen);
        };
        long long capacity = std::min((long long)max_positions * linearSlots,
            (long long)std::numeric_limits<int>::max() - speculativeSlots);
        if (GetMaxTokens() > 0) capacity = std::min<long long>(capacity, GetMaxTokens());
        if (tokensLimit > 0) capacity = std::min<long long>(capacity, tokensLimit);
        if (tieredKv) capacity = tokensLimit;
        const long long fixedStateBytes = totalFixedBytes - speculativeSlots * totalBytesPerToken;
        const long long pageLimit = kvCacheLimit > 0 && !tieredKv
            ? std::max(0LL, kvCacheLimit - fixedStateBytes) / totalBytesPerToken / fullPageLen
            : std::numeric_limits<long long>::max();
        if (pageLimit != std::numeric_limits<long long>::max())
            capacity = std::min(capacity, pageLimit * fullPageLen);
        const int chunkRows = GetChunkedPrefillSize();
        // Plan for a resident verifier before warmup growth determines
        // whether the NVFP4 cache can actually hold every expert.
        const bool cacheNvfp4 = executionMode == ExecutionMode::Hybrid && (pagedIndex || tieredKv) &&
            std::all_of(budgets.begin(), budgets.end(), [](const auto &entry) {
                return entry.second.expertReserve.has_value();
            }) &&
            std::all_of(targets.begin(), targets.end(), [](const auto &target) {
                const auto &layers = target.first->weights;
                return !layers.empty() && std::all_of(layers.begin(), layers.end(), Qwen4HasNvfp4Experts);
            });
        const bool elasticNvfp4 = cacheNvfp4 && !tieredKv;
        const bool reserveGpuGraphs = executionMode == ExecutionMode::Gpu || cacheNvfp4;
        const bool continuation = chunkRows > 0 && std::min<long long>(capacity, max_positions) > chunkRows &&
                                  !GetKVCacheInCPU();
        const bool hybridPrefill = executionMode == ExecutionMode::Hybrid && !tieredKv &&
                                   !cacheNvfp4 && !engineOptions.strict;
        int fixedPrefixRecords = 0;
        if (continuation && (reserveGpuGraphs || hybridPrefill) && PrefixCacheEnabled()) {
            // The first warm chunk has no retained prefix checkpoints. Later
            // chunks coexist with recurrent snapshots and the next draft's inputs.
            // Guarantee a prompt per lane plus the incoming copy. When KV
            // grows, CommitServingPages can reclaim any spare checkpoints.
            int maxRecords = RecurrentPrefixMaxRecords(linearSlots);
            if (tieredKv) maxRecords = std::min(maxRecords, linearSlots == 1 ? kInplaceKvMemRecords : 2 * linearSlots);
            const bool elastic = autoCapacity && pagedIndex && maxRecords > linearSlots;
            if (elastic) fixedPrefixRecords = linearSlots;
            const long long records = elastic ? linearSlots : maxRecords;
            const long long limit = Qwen4PrefixSnapshotByteLimit(targets.size());
            for (auto &entry : budgets) {
                const auto &budget = entry.second;
                const long long perSnapshot = budget.fixed / linearSlots - lookahead * budget.kv;
                entry.second.continuedPrefill = std::min(limit, perSnapshot * (records + 1));
            }
            auto &root = *targets.front().first;
            if (root.dflash && !shapes.front().empty()) {
                auto &budget = budgets[shapes.front().front().first.device];
                budget.continuedPrefill += root.dflash->PrefillFeatureBytes(chunkRows, dataType);
            }
        }
        if (continuation && hybridPrefill) {
            // A split MoE stages routed rows on the GPU during prefill. The
            // continuation also holds FP32 HC planes beyond the warm chunk.
            for (auto &entry : budgets)
                entry.second.continuedPrefill += HcPrefillScratchBytes(chunkRows);
        }
        // Pipeline stages on different devices do not share a whole target graph.
        const bool wholeRank = std::all_of(shapes.begin(), shapes.end(), [](const auto &layers) {
            const int device = layers.front().first.device;
            return std::all_of(layers.begin(), layers.end(), [device](const auto &layer) {
                return layer.first.device == device && layer.second.device == device;
            });
        });
        const bool reserveVerify = servingDraft && wholeRank && lookahead > 0 && lookahead < 8 && pagedIndex &&
            reserveGpuGraphs && dataType == FLOAT16 && (!tieredKv || cacheNvfp4) &&
            GetBackendOptions().cudaGraph && HasDeviceEmbedding() && Qwen4CudaOnlyDeviceMap(deviceMap);
        const auto prefillRows = std::max(int64_t(lookahead) + 1, int64_t(chunkRows) + (hasMtp ? 1 : 0));
        // Graphs and request-local caches must die before measuring capacity.
        // Retain the warmed allocator workspaces, as paged AutoWarmup does.
        Qwen4CudaDeviceGuard deviceGuard;
        for (const auto &item : budgets) {
            Q4CudaSetDevice(item.first);
            ForceDeviceSync();
        }
        // Keep only the pinned QSA capacity from the final warmup, not its
        // history or GPU cache/graph allocations. Otherwise the first serving
        // request allocates two pinned buffers per attention layer again.
        // Each rank transfers at most one buffer pair per layer; consuming it
        // below moves ownership into one request rather than retaining a copy.
        std::vector<std::map<int, std::shared_ptr<QsaHostMirrorTransfer>>>
            hostMirrors(targets.size());
        for (size_t rank = 0; rank < targets.size(); ++rank) {
            auto *model = targets[rank].first;
            auto state = model->requestStates.find(&targets[rank].second->front().first);
            if (state == model->requestStates.end()) continue;
            auto retain = [&](RequestState &source) {
                if (source.causalServingCache && !tieredKv && pagedIndex) return;
                for (auto &item : source.indexerHostMirrorTransfers) {
                    if (!item.second || item.second.use_count() != 1) continue;
                    // All warmup devices were synchronized above, including
                    // the streams that wrote these host mirrors.
                    item.second->MarkDeviceSynchronized();
                    item.second->Rollback(0);
                    hostMirrors[rank].emplace(item.first, std::move(item.second));
                }
            };
            retain(state->second);
            if (state->second.mtpState) retain(state->second.mtpState->attentionState);
        }
        size_t allocatedBytes = 0;
        std::vector<std::shared_ptr<ServingCache>> reservations;
        for (const auto &target : targets) {
            auto reserved = std::make_shared<ServingCache>();
            if (tieredKv) {
                auto state = target.first->requestStates.find(&target.second->front().first);
                std::shared_ptr<KvMemCache> mtp;
                if (state != target.first->requestStates.end() && state->second.mtpState)
                    mtp = state->second.mtpState->key.kvMemCache;
                allocatedBytes += target.first->RetainQsaKvMemStorage(*target.second, mtp, *reserved);
            }
            reservations.push_back(std::move(reserved));
        }
        ClearWarmupCache(warmupCache);
        const auto freeBytes = Q4CudaGetFreeSizes();
        const auto deviceBytes = Q4CudaGetTotalSizes();
        // Charge the retained verifier outputs separately from shared QSA and
        // peak live-request state. Cap retained graph rows on smaller devices;
        // all TP ranks must make the same graph eviction decisions.
        const long long verifyRows = (int64_t(lookahead) + 1) * linearSlots;
        int linearLayers = 0;
        for (int layer = 0; layer < block_cnt; ++layer) linearLayers += IsLinearAttentionLayer(layer);
        for (const auto &entry : budgets) {
            if (entry.first < 0 || size_t(entry.first) >= freeBytes.size() ||
                size_t(entry.first) >= deviceBytes.size()) return;
        }
        long long retainedRows = 0;
        int graphStride = 0;
        if (reserveVerify) {
            const long long allBatches = int64_t(linearSlots) * (linearSlots + 1LL) / 2;
            // Verification and ordinary decode have separate shapes. Use the
            // same set on every TP rank, including the memory-limiting rank.
            long long laneLimit = allBatches;
            for (size_t rank = 0; rank < targets.size(); ++rank) {
                const auto &model = *targets[rank].first;
                const int dev = shapes[rank].front().first.device;
                const auto head = model.weight.weight.find("lm_head.weight");
                const long long vocab = head != model.weight.weight.end() && head->second.dims.size() == 2
                    ? head->second.dims.front() : Qwen4DictInt(weight.dicts, "vocab_size", 0);
                const long long channels = (2LL * model.num_k_heads + model.num_v_heads) * model.head_k_dim;
                auto &budget = budgets.at(dev);
                budget.linearRecordRow = linearLayers * (2 * channels + 4LL * model.num_v_heads);
                budget.linearUpdateRow = 1LL * linearLayers * model.num_v_heads *
                    (model.head_k_dim + model.head_v_dim + 1) * sizeof(float);
                // The last layer and the PLE/DFlash boundaries retain their HC
                // input. Other layer reads, logits and residuals reuse peak-sized storage.
                int sharedReads = 0;
                for (int next = 1; next < block_cnt; ++next)
                    if (next != pleLayer && !servingDraft->Captures(next)) ++sharedReads;
                budget.sharedGraphRow = 12LL * embed_dim * hcCount + 6LL * vocab + 4LL * embed_dim +
                    4LL * model.num_attention_heads * (indexerBudget + ratio - 1) + 2LL * sharedReads * embed_dim;
                budget.privateGraphRow = budget.linearRecordRow + 4LL * block_cnt * hcCount +
                    (2LL * (block_cnt - sharedReads) + 8) * embed_dim;
                if (tieredKv) continue;
                const long long optionalBytes = deviceBytes.at(dev) * (1.0 - GetGpuMemRatio());
                const long long qsaRowBytes = ((std::min<long long>(capacity, max_positions) +
                    lookahead + ratio - 1) / ratio + indexerBudget / ratio) * sizeof(float);
                const long long privateBudget = std::max(0LL, optionalBytes - verifyRows * (budget.sharedGraphRow + qsaRowBytes));
                laneLimit = std::min(laneLimit, privateBudget / budget.privateGraphRow / (lookahead + 2));
            }
            graphStride = tieredKv ? 0 : 1;
            // An explicit KV token limit still shares the device with the
            // verifier. Bound graph residency independently of KV sizing.
            if (!tieredKv && allBatches > laneLimit) {
                // Minimize resident rows, favoring power-of-two batches that
                // are common in serving. Include the configured limit exactly.
                for (int step = 2; step <= linearSlots; ) {
                    if (ServingCache::GraphBatchLanes(linearSlots, step) <
                        ServingCache::GraphBatchLanes(linearSlots, graphStride)) graphStride = step;
                    if (step > linearSlots / 2) break;
                    step *= 2;
                }
            }
            // KVMem keeps request-local refill tables and two sets of verification records.
            retainedRows = tieredKv ? 2 * verifyRows :
                ServingCache::GraphBatchLanes(linearSlots, graphStride) * (lookahead + 2LL);
        }
        const bool shareDraftScratch = graphStride == 1 &&
            linearSlots <= qwen4::BatchQsaPackCapacity() &&
            (targets.size() == 1 || servingDraft->HasTp2DraftHeads());
        for (auto &item : budgets) {
            const int device = item.first;
            auto &budget = item.second;
            // Match paged AutoWarmup: measured free memory already includes
            // weights, expert caches and warmed runtime workspaces. Charge
            // fixed states and delayed token-growing caches independently.
            long long configuredReserve =
                (long long)(deviceBytes[device] * (1.0 - GetGpuMemRatio()));
            // Respect the per-device auto limit while sizing KV and retained
            // state, before assigning the remaining bytes to expert slots.
            if (cacheNvfp4) configuredReserve = std::max(configuredReserve, *budget.expertReserve);
            const long long rawAvailable = freeBytes[device] - configuredReserve;
            const long long runtimeHeadroom = CudaCacheRuntimeHeadroom(deviceBytes[device], rawAvailable);
            auto qsaWorkspace = [&](long long poolTokens) -> long long {
                const int context = static_cast<int>(std::min<long long>(poolTokens, max_positions));
                return budget.kv > 0 ? qwen4::QsaPrefillWorkspaceBound(prefillRows, context, indexerBudget, ratio, targets.size() > 1) : 0;
            };
            auto sharedQsaBytes = [&](long long tokens) -> long long {
                if (!reserveVerify) return 0;
                if (tieredKv) {
                    // KVMem stores one score array per layer and request.
                    return budget.kvLayers * (lookahead + 1LL) * (long long)sizeof(float) *
                        ((tokens + speculativeSlots + linearSlots * (ratio - 1LL)) / ratio +
                         1LL * linearSlots * (indexerBudget / ratio));
                }
                const long long context = std::min<int64_t>(tokens + speculativeSlots, int64_t(max_positions) + lookahead);
                return verifyRows * ((context + ratio - 1) / ratio + indexerBudget / ratio) * sizeof(float);
            };
            long long graphBytes = reserveVerify
                ? retainedRows * budget.privateGraphRow + verifyRows * budget.sharedGraphRow : 0;
            if (reserveVerify) {
                // Rollback state and both deferred update slots can be live
                // together. They are owned by requests, independent of graphs.
                graphBytes += budget.fixed + 2 * verifyRows * budget.linearUpdateRow;
                const bool rootRank = device == shapes.front().front().first.device;
                const long long vocab = Qwen4DictInt(weight.dicts, "vocab_size", 0);
                graphBytes += servingDraft->DraftGraphBytes(device, rootRank, vocab, linearSlots, shareDraftScratch);
                if (graphStride == 1) {
                    // Only one complete target is live. Convolution/alpha/beta
                    // records wait for previous rollback readers before reuse.
                    graphBytes -= (retainedRows - verifyRows) * budget.linearRecordRow;
                }
                // HC prefill keeps wide FP32 residuals. Short-chunk graph warmup
                // and continuation requests can use different allocator blocks.
                graphBytes += HcPrefillScratchBytes(std::min<long long>(max_positions, std::max(0, chunkRows)));
            }
            if (servingDraft && device == shapes.front().front().first.device && (!tieredKv || reserveVerify))
                graphBytes += servingDraft->DFlashWindowReserveBytes(linearSlots, chunkRows);
            auto servingHeadroom = [&](long long tokens) {
                const long long graph = graphBytes + sharedQsaBytes(tokens);
                const long long scratch = qsaWorkspace(tokens);
                // Elastic serving consolidates idle warmup blocks into one arena.
                // Its runtime allowance is a floor for delayed allocations. The
                // retained graph and QSA prefill scratch can coexist.
                return elasticNvfp4 ? std::max(runtimeHeadroom, graph + scratch)
                                    : std::max(runtimeHeadroom, scratch) + graph;
            };
            auto spareAfterKV = [&](long long tokens) {
                if (tieredKv) {
                    // Only hot pages are device-resident. Each request also owns
                    // a page map, while staging is shared one layer at a time.
                    const Qwen4KvPoolBudget pool(tokens, linearSlots, lookahead + KvMemBackingSlack(kvMemConfig),
                                                 kvMemConfig.residentTokens);
                    const long long context = 1LL * kvMemConfig.maxTokens + lookahead;
                    const long long stage = kvCacheDataType == FP4_E2M1 ? context :
                        std::min<long long>(context, Qwen4KvMem::stageTokens);
                    // Long prompts need the continuation workspace alongside
                    // the verifier. Match the host-backed prefill estimate in
                    // hybrid_auto, including whole (unsharded) routed experts.
                    const long long inter = Qwen4DictInt(weight.dicts, "moe_intermediate_size", 0);
                    const long long width = 8LL * hcCount * embed_dim + 12LL * num_v_heads * head_v_dim +
                        num_experts_per_tok * (embed_dim + 3 * inter);
                    const long long continuation = tokens > chunkRows && cacheNvfp4 ?
                        prefillRows * width * sizeof(float) + qsaWorkspace(tokens) : 0;
                    const long long hotBytes = pool.hotTokens * budget.kv + pool.mapBytes * budget.kvLayers;
                    return rawAvailable - budget.fixed - std::max(0LL, hotBytes - budget.retainedKv) -
                        tokens * budget.additional - stage * budget.maxLayerKv - servingHeadroom(tokens) - continuation;
                }
                const long long rows = poolPages(tokens) * fullPageLen;
                const long long indexRows = pagedIndex ? rows : tokens;
                return rawAvailable - budget.fixed - (rows - speculativeSlots) * budget.kv -
                       indexRows * budget.additional - servingHeadroom(tokens);
            };
            // Check KV and scratch at the same candidate capacity. A short
            // request may fit even when a full chunk's workspace would not.
            if (autoCapacity || (!tieredKv && poolPages(capacity) > pageLimit)) {
                long long low = 0, high = capacity;
                while (low < high) {
                    const long long tokens = low + (high - low + 1) / 2;
                    if (poolPages(tokens) <= pageLimit &&
                        (!autoCapacity || spareAfterKV(tokens) >= (tokens > chunkRows ? budget.continuedPrefill : 0)))
                        low = tokens;
                    else
                        high = tokens - 1;
                }
                capacity = low;
            }
            const long long spare = spareAfterKV(capacity);
            budget.continuedPrefill = capacity > chunkRows ? std::clamp(spare, 0LL, budget.continuedPrefill) : 0;
            if (budget.expertReserve) {
                // Keep the solver's token target and all reservations intact.
                // The remaining ranks may lower capacity, never increase it.
                budget.expertHeadroom = servingHeadroom(capacity) + budget.continuedPrefill;
                budget.expertSlack = spare - budget.continuedPrefill -
                    std::max(0LL, *budget.expertReserve - configuredReserve);
            }
            if (reserveVerify)
                std::printf("[fastq4] Qwen4 GPU %d DFlash serving reserve: %.2f MiB, shared target QSA: %.2f MiB, retained graph rows: %lld.\n",
                    device, graphBytes / 1048576.0, sharedQsaBytes(capacity) / 1048576.0, retainedRows);
            const long long qsaScratch = qsaWorkspace(capacity);
            std::printf("[fastq4] Qwen4-Exp startup GPU %d: free=%.2f MiB, reserved=%.2f MiB, runtimeHeadroom=%.2f MiB, fixedCache=%.2f MiB, KV=%lld bytes/token, additionalCache=%lld bytes/token, QSA prefill bound=%.2f MiB.\n",
                device, freeBytes[device] / 1048576.0, configuredReserve / 1048576.0,
                std::max(runtimeHeadroom, qsaScratch) / 1048576.0, budget.fixed / 1048576.0,
                budget.kv, budget.additional, qsaScratch / 1048576.0);
        }
        if (capacity <= 0) {
            throw std::runtime_error("Qwen4-Exp has insufficient memory for startup KV reservation.");
        }
        for (size_t rank = 0; rank < targets.size(); ++rank) {
            auto &reserved = reservations[rank];
            const int device = shapes[rank].front().first.device;
            reserved->continuedPrefillBytes = capacity > chunkRows ? budgets[device].continuedPrefill : 0;
            if (elasticNvfp4) reserved->residentPlan = ResidentPlan::Elastic;
            reserved->qsaHostMirrors = std::move(hostMirrors[rank]);
            reserved->verifyLookahead = lookahead;
            reserved->graphBatchStride = graphStride;
            reserved->layers.resize(block_cnt);
            reserved->pageMetadata.resize(shapes[rank].size());
            reserved->fixedPrefixRecords = fixedPrefixRecords;
            for (int layer = 0; layer < (int)shapes[rank].size(); ++layer) {
                const bool linear = layer < block_cnt && IsLinearAttentionLayer(layer);
                auto &source = shapes[rank][layer];
                auto &destination = layer < block_cnt ? reserved->layers[layer] : reserved->mtp;
                // Full KV belongs to each tiered request, not a full-context
                // global GPU page pool. Fixed linear states keep their pool.
                if (tieredKv && !linear) continue;
                for (int component = 0; component < 2; ++component) {
                    const Shape &shape = component == 0 ? source.first : source.second;
                    auto &manager = component == 0 ? destination.first : destination.second;
                    manager = std::make_shared<Qwen4PagePool>();
                    Data &tensor = *manager;
                    tensor.dataType = shape.type;
                    tensor.UpdateUnitSize();
                    tensor.dataDevice = DataDevice::CUDA;
                    tensor.dataDeviceIds = {shape.device};
                    tensor.directMemory = true;
                    tensor.isLinearAttention = linear;
                    tensor.isLinearAttentionTransposed = shape.transposed;
                    Q4CudaSetDevice(shape.device);
                    const int pageLen = linear ? 1 : fullPageLen;
                    const int pages = linear ? linearSlots : static_cast<int>(poolPages(capacity));
                    std::vector<int> dimensions;
                    if (linear) {
                        dimensions = shape.dims;
                        dimensions.insert(dimensions.begin(), linearSlots);
                    } else {
                        dimensions = {pages, pageLen, shape.dims[0], shape.dims[2]};
                    }
                    manager->type = linear ? PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_MLP_CACHE
                                           : PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
                    manager->pageLen = pageLen;
                    tensor.Resize(dimensions);
                    manager->AllocatePages();
                    manager->SetMaxPages(pages);
                    if (!linear && component == 0 && pagedIndex) {
                        auto &aux = manager->auxiliaryPages;
                        aux = std::make_unique<Data>(FLOAT32);
                        aux->dataDevice = CUDA;
                        aux->dataDeviceIds = {shape.device};
                        aux->directMemory = true;
                        aux->Resize({pages, pageLen / ratio, indexerHeadDim});
                        aux->Allocate();
                        allocatedBytes += aux->GetBytes();
                        auto &meta = reserved->pageMetadata[layer];
                        meta = std::make_shared<Data>(FLOAT32);
                        meta->dataDevice = CUDA;
                        meta->dataDeviceIds = {shape.device};
                        meta->directMemory = true;
                        meta->Resize({linearSlots, 2 * pages + 2 * ratio * (indexerHeadDim + 3)});
                        meta->Allocate();
                        allocatedBytes += meta->GetBytes();
                    }
                    allocatedBytes += tensor.GetBytes();
                }
            }
        }
        for (size_t rank = 0; rank < targets.size(); ++rank) {
            targets[rank].first->servingCache = std::move(reservations[rank]);
        }
        tokensLimit = (int)capacity;
        // Recurrent slot ownership and worst-case per-request growth are
        // admitted together. The GPU page grants themselves last one forward.
        auto *admission = RequestAdmissionCache();
        const bool residentTopology = threadTpState ? !threadTpState->hybrid.hostMoe : budgets.size() == 1;
        // The two-rank peer sampler can stage host embedding rows in the
        // verifier and draft graphs without a device copy of the full table.
        const bool stagedTpMtp = threadTpState && threadTpState->peerMtp && threadTpState->devices.size() == 2;
        // Direct KVMem graphs key on the ordered request owners and validate
        // each lane's backing, refill tables and QSA index before replay.
        const bool tieredDp = tieredKv && threadTpState && threadTpState->attentionDp2;
        if (residentTopology && hasMtp && !dflash && !(threadTpState && threadTpState->hasDFlash) &&
            (executionMode == ExecutionMode::Gpu || GraphPolicy::HybridMtp(*this)) && dataType == FLOAT16 && !tieredDp &&
            GetBackendOptions().cudaGraph && (HasDeviceEmbedding() || stagedTpMtp)) {
            for (auto &target : targets) {
                target.first->servingCache->nativeMtpVerifiers.resize(linearSlots);
            }
        }
        admission->requestOwners.resize(linearSlots);
        if (tieredKv && !threadTpState && executionMode == ExecutionMode::Gpu &&
            linearSlots > 1 && PrefixCacheEnabled() &&
            KvMemPoolTokens(kvMemConfig) == int64_t(linearSlots) * kvMemConfig.maxTokens)
            admission->kvPrefixOwners.resize(linearSlots);
        maxBatch = linearSlots;
        FinishQsaKvMemWarmup();
        // The physical KV pool is now committed. Drop stale warmup graphs
        // before changing the slot counts captured by cache lookup kernels.
        if (std::any_of(budgets.begin(), budgets.end(),
                        [](const auto &item) { return item.second.expertSlack > 0; })) {
            for (const auto &target : targets) target.first->ClearServingBatchGraphs();
            for (const auto &item : budgets) {
                if (item.second.expertSlack <= 0) continue;
                const int dev = item.first;
                const auto *tables = &weights;
                if (threadTpState && threadTpState->hybrid.hybridEp) {
                    const auto &devices = threadTpState->devices;
                    auto rank = std::find(devices.begin(), devices.end(), dev) - devices.begin();
                    const auto &ep = threadTpState->hybrid.hybridEpWeights;
                    if (size_t(rank) >= ep.size()) continue;
                    tables = &ep[rank];
                }
                Q4CudaSetDevice(dev);
                Q4CudaGrowMoeCache(*tables, dev, item.second.expertSlack, item.second.expertHeadroom);
            }
        }
        // A fixed rank may also serve alongside a peer borrowing KV pages.
        // Publish the fixed batch route only if every rank is complete.
        if (cacheNvfp4 && num_experts_per_tok == 8 && GetBackendOptions().cudaGraph &&
            wholeRank && dataType == FLOAT16 && (servingDraft || !engineOptions.mtp) &&
            (!servingDraft || !threadTpState || threadTpState->hybrid.hybridEp)) {
            bool complete = true;
            for (size_t rank = 0; rank < targets.size(); ++rank) {
                auto &model = *targets[rank].first;
                Q4CudaSetDevice(shapes[rank].front().first.device);
                if (!model.CanUseResidentExperts() ||
                    !Q4CudaPrepareFixedExperts(model.weights, block_cnt)) complete = false;
            }
            if (complete)
                for (auto &target : targets) target.first->servingCache->residentPlan = ResidentPlan::Fixed;
        }
        std::printf("[fastq4] Qwen4-Exp startup KV capacity: %d tokens, %d fixed linear slots, page size %d, %.2f MiB CUDA storage.\n",
            tokensLimit, linearSlots, GetPageLen(), allocatedBytes / 1048576.0);
        std::fflush(stdout);
    }

    void Qwen4ExpModel::AppendAuxiliaryKVPagePools(std::vector<PagedCacheManager *> &pools) const {
        if (threadTpState) {
            for (const auto &rank : threadTpState->ranks) rank->AppendAuxiliaryKVPagePools(pools);
        } else if (servingCache) {
            if (servingCache->mtp.first) pools.push_back(servingCache->mtp.first.get());
            if (servingCache->mtp.second) pools.push_back(servingCache->mtp.second.get());
        }
    }

    PagedCacheManager *Qwen4ExpModel::GetPagedKVCacheManager(int layer, bool isKey) const {
        if (threadTpState && !threadTpState->ranks.empty()) {
            return threadTpState->ranks[0]->GetPagedKVCacheManager(layer, isKey);
        }
        if (!servingCache || layer < 0 || layer >= (int)servingCache->layers.size() || IsLinearAttentionLayer(layer)) return nullptr;
        const auto &pools = servingCache->layers[layer];
        return (isKey ? pools.first : pools.second).get();
    }

    std::vector<std::pair<int, PagedCacheManager *>> Qwen4ExpModel::GetPagedKVCacheManagers(
            int layer, bool isKey) const {
        std::vector<std::pair<int, PagedCacheManager *>> result;
        if (threadTpState) {
            for (const auto &rank : threadTpState->ranks) {
                auto local = rank->GetPagedKVCacheManagers(layer, isKey);
                result.insert(result.end(), local.begin(), local.end());
            }
        } else if (auto *pool = GetPagedKVCacheManager(layer, isKey)) {
            result.emplace_back(pool->dataDeviceIds.front(), pool);
        }
        return result;
    }

    bool Qwen4ExpModel::UsesNativeMtpServingGraphs() const {
        return servingCache && !servingCache->nativeMtpVerifiers.empty() &&
            (Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu || GraphPolicy::HybridMtp(*this));
    }

    void Qwen4ExpModel::OnExpertPagesShared() {
        if (threadTpState) {
            if (threadTpState->hybrid.hostMoe) PreCaptureServingGraphs();
            return;
        }
        if (!CanUseResidentExperts() || maxBatch != 1) return;
        Qwen4CudaDeviceGuard guard;
        ApplyDeviceMap(deviceMap, 1, block_cnt);
        if (!Q4CudaResidentExpertsReady(weights, block_cnt)) return;
        // Tune the partial-cache path on the original records before
        // binding canonical GPU views. Neither operation touches requests.
        Q4CudaWarmupElasticMoe(weights, block_cnt, num_experts_per_tok, engineOptions.mtp + 1);
        Q4CudaResidentExperts views;
        Q4CudaGetResidentExperts(weights, block_cnt, num_experts_per_tok, views);
    }

    bool Qwen4ExpModel::EnterResidentExperts(Qwen4ResidentExperts &resident) {
        ApplyDeviceMap(deviceMap, 1, block_cnt);
        // Private EP tables are already striped. Shared tables retain
        // global IDs and must match the rank that populated the cache.
        const bool shared = threadTpRank >= 0 && hybridEpWorld <= 1;
        // Avoid re-packing a full rank on every chunk while a peer has
        // loaned pages reclaimed by KV. Vote before changing any layout.
        const bool complete = threadTpRank < 0 || servingCache->residentPlan == ResidentPlan::Fixed ||
            ThreadTpAllTrue(Q4CudaResidentExpertsReady(weights, block_cnt));
        const bool ready = complete && Q4CudaGetResidentExperts(weights, block_cnt, num_experts_per_tok,
            resident, shared ? threadTpRank : 0, shared ? ThreadTpWorldSize() : 1);
        if (!complete || !ThreadTpAllTrue(ready)) {
            Q4CudaRestoreHybridExperts(weights, block_cnt);
            return false;
        }
        resident.Enter(this);
        return true;
    }

    bool Qwen4ExpModel::CanUseResidentExperts() const {
        return executionMode == ExecutionMode::Hybrid && servingCache && !threadTpState &&
            (threadTpRank < 0 || (threadTpOwner && threadTpOwner->hybrid.hostMoe && !threadTpOwner->attentionDp2)) &&
            attentionDpRank < 0 && deviceMap.size() == 1 &&
            Qwen4CudaOnlyDeviceMap(deviceMap) && !GetKVCacheInCPU() &&
            stagedNVFP4Layers.empty() && Q4CudaMoeCacheRequested() &&
            (mtpMoeWeights.size() <= 2 || draftMoePlan.backend == ExecutionMode::Gpu);
    }

    bool Qwen4ExpModel::CanBatchKvMem() const {
        if (!kvMemConfig.enabled || executionMode == ExecutionMode::Gpu) return true;
        const auto *cache = RequestAdmissionCache();
        return cache && cache->residentPlan == ResidentPlan::Fixed;
    }

    void Qwen4ExpModel::AcquireServingCache(
            std::vector<std::pair<Data, Data>> &cache, RequestState &state, int appendTokens, Qwen4PagedAppendBatch *batch) {
        if (!servingCache || GetKVCacheInCPU()) return;
        std::lock_guard<std::mutex> guard(stateMutex);
        Q4Check(cache.size() == servingCache->layers.size(), "Qwen4 cache layer count mismatch.\n");
        Qwen4CudaDeviceGuard deviceGuard;
        int slot = -1;
        auto attach = [&](int layer, ServingCache::Pools &pools, Data &key, Data &value,
                          bool linear, RequestState &owner) {
            Data *meta = layer < int(servingCache->pageMetadata.size())
                ? servingCache->pageMetadata[layer].get() : nullptr;
            float *base = meta && owner.causalServingCache && slot >= 0 ?
                static_cast<float*>(meta->cudaData) + uint64_t(slot) * meta->strides[0] : nullptr;
            for (int component = 0; component < 2; ++component) {
                auto &pool = component == 0 ? pools.first : pools.second;
                Data &tensor = component == 0 ? key : value;
                if (!pool) continue;
                if (linear && tensor.isPagedKVCache && tensor.pagedKVCacheData == pool.get()) continue;
                void *table = base ? base + component * pool->maxPages : nullptr;
                if (!linear && Qwen4IsPagedKV(tensor) && table && tensor.cudaData != table) {
                    Q4Check(tensor.pagedKVCacheData == pool.get(), "Qwen4 unexpected page pool.");
                    if (tensor.cudaData && !tensor.cudaDataBorrowed) {
                        Q4CudaSetDevice(pool->dataDeviceIds.front());
                        Q4CudaFree(tensor.cudaData);
                    }
                    tensor.cudaData = table;
                    tensor.cudaDataBorrowed = true;
                    Qwen4UpdatePageTable(tensor);
                }
                if (!linear && !tensor.dims.empty() && tensor.dims[1] != 0) continue;
                Q4CudaSetDevice(pool->dataDeviceIds.front());
                if (linear) {
                    const std::vector<int> dims(pool->dims.begin() + 1, pool->dims.end());
                    Qwen4AttachLinearSlot(*pool, tensor, dims, pool->isLinearAttentionTransposed);
                } else if (tensor.dims.empty() || tensor.dims[1] == 0) {
                    Qwen4AttachPagedCache(*pool, tensor, table);
                }
            }
            if (!base || !Qwen4IsPagedKV(key)) return;
            const int rows = key.dims[1] % indexerCompressRatio;
            const int axes = owner.UsesMediaPositions() ? 3 : 1;
            float *raw = base + 2 * pools.first->maxPages;
            Qwen4BindIndexTail(owner.indexerTailKeyTensors[layer], raw, *meta,
                               rows, indexerHeadDim, indexerCompressRatio, true);
            Qwen4BindIndexTail(owner.indexerTailPositionTensors[layer], raw + indexerCompressRatio * indexerHeadDim,
                               *meta, rows, axes, indexerCompressRatio, true);
            Qwen4BindPagedIndex(key, key.dims[1], PagedIndexTokenLimit(), owner.indexerBlockKeyTensors[layer]);
        };
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer)) continue;
            attach(layer, servingCache->layers[layer], cache[layer].first, cache[layer].second, true, state);
            if (slot < 0 && !cache[layer].first.pageIndex.empty()) slot = cache[layer].first.pageIndex.front();
        }
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer))
                attach(layer, servingCache->layers[layer], cache[layer].first, cache[layer].second, false, state);
        }
        if (state.mtpState && servingCache->mtp.first) {
            attach(block_cnt, servingCache->mtp, state.mtpState->key, state.mtpState->value, false, state.mtpState->attentionState);
            state.mtpState->attentionState.servingCache = servingCache;
        }
        state.servingCache = servingCache;
        Qwen4PagedAppendBatch single;
        PlanServingPages(batch ? *batch : single, cache, state, appendTokens);
        if (!batch) CommitServingPages(single);
    }

    void Qwen4ExpModel::PlanServingPages(Qwen4PagedAppendBatch &pages,
            std::vector<std::pair<Data, Data>> &cache, RequestState &state, int appendTokens) const {
        for (auto &layer : cache) {
            pages.Add(layer.first, appendTokens);
            pages.Add(layer.second, appendTokens);
        }
        if (state.mtpState && servingCache->mtp.first) {
            const int count = appendTokens + engineOptions.mtp;
            pages.Add(state.mtpState->key, count);
            pages.Add(state.mtpState->value, count);
        }
    }

    void Qwen4ExpModel::CommitServingPages(Qwen4PagedAppendBatch &pages) {
        if (!servingCache) return;
        bool ready = pages.TryReserve();
        if (!ready && pages.FitsCapacity()) {
            std::lock_guard<std::mutex> lock(prefixCacheMutex);
            do {
                auto victim = prefixSnapshots.end();
                std::pair<PrefixSnapshot::Priority, long long> best;
                for (auto it = prefixSnapshots.begin(); it != prefixSnapshots.end(); ++it) {
                    if (it->use_count() != 1) continue;
                    const auto score = std::make_pair(EvictionPriorityLocked(**it), (*it)->timestamp);
                    if (victim == prefixSnapshots.end() || score < best) {
                        best = score;
                        victim = it;
                    }
                }
                if (victim == prefixSnapshots.end()) break;
                prefixSnapshots.erase(victim);
                ready = pages.TryReserve();
            } while (!ready);
        }
        if (!ThreadTpAllTrue(ready))
            throw PagedKVExhausted("Qwen4: insufficient physical KV pages for the admitted batch.");
        pages.Commit();
    }

    void Qwen4ExpModel::HintPrefillTokens(const Data *cacheKey, const Data &allInputIds, int chunkSize) {
        if (!cacheKey || !pleDiskReader || chunkSize <= 0 || allInputIds.dims.size() != 2 ||
            allInputIds.dims[0] != 1 || allInputIds.dims[1] < 64 ||
            allInputIds.dataDevice != DataDevice::CPU || !allInputIds.cpuData ||
            allInputIds.dataType != DataType::FLOAT32) {
            return;
        }
        std::lock_guard<std::mutex> guard(this->stateMutex);
        auto &st = this->requestStates[cacheKey];
        const int total = allInputIds.dims[1];
        const float *vals = reinterpret_cast<const float *>(allInputIds.cpuData);
        st.pleHint.tokens.resize(total);
        for (int i = 0; i < total; ++i) st.pleHint.tokens[i] = int(vals[i] + 0.01f);
        st.pleHint.chunkSize = chunkSize;
        st.pleHint.cursor = 0;
        // Start the first disk read before the embedding layer.
        const int firstLen = std::min(total, chunkSize);
        int p1 = st.previousToken1 < 0 ? this->eosToken : st.previousToken1;
        int p2 = st.previousToken2 < 0 ? this->eosToken : st.previousToken2;
        std::vector<int32_t> firstRows;
        firstRows.reserve(size_t(firstLen) * this->ngramHeads);
        for (int i = 0; i < firstLen; ++i) {
            const int tok = st.pleHint.tokens[i];
            AppendPLEDiskRows(tok, p1, p2, firstRows);
        }
        st.pleHint.read = pleDiskReader->ReadAsync(firstRows);
    }

    void Qwen4ExpModel::WarmUp() {
        if (kvMemConfig.enabled) {
            ValidateKvMemModel(kvMemConfig);
            max_positions = kvMemConfig.maxTokens;
        }
        Prepare();
        const bool dp = SupportsPrefillBatching();
        if (dp) PrepareThreadTp();
        if (servingCache || (threadTpState && !threadTpState->ranks.empty() &&
            std::all_of(threadTpState->ranks.begin(), threadTpState->ranks.end(),
                [](const auto &rank) { return rank->servingCache != nullptr; }))) return;
        struct WarmupGuard {
            std::atomic<bool> &running;
            bool previous;
            explicit WarmupGuard(std::atomic<bool> &running)
                : running(running), previous(running.exchange(true)) {}
            ~WarmupGuard() { running.store(previous); }
        } warmupGuard(autoWarmupRunning);
        std::printf("Warmup Qwen4-Exp...\n");
        std::vector<std::pair<Data, Data>> cache;
        std::shared_ptr<const qwen4::PrefillL2Policy> prefillL2;
        enum class WarmupPass { Load, Sample, Measure, Retain };
        auto run = [&](int length, int decodeSteps, WarmupPass pass) {
            ClearWarmupCache(cache);
            for (int layer = 0; layer < this->block_cnt; layer++) {
                const DataType cacheType = this->IsLinearAttentionLayer(layer)
                    ? DataType::FLOAT32 : this->dataType;
                cache.emplace_back(Data(cacheType), Data(cacheType));
            }
            std::vector<float> positions(length);
            for (int i = 0; i < length; ++i) positions[i] = (float)i;
            std::vector<float> ids(length, 1.0f);
            if (pass == WarmupPass::Measure) {
                // Vary token IDs so the prefill trial also exercises expert routing.
                const int vocab = std::max(1, Qwen4DictInt(weight.dicts, "vocab_size", 1));
                uint32_t seed = 1;
                for (float &id : ids) { seed = seed * 1664525u + 1013904223u; id = float(seed % vocab); }
            }
            Data inputIds(DataType::FLOAT32, {1, length}, ids);
            Data positionIds(DataType::FLOAT32, {1, length}, positions);
            Data attentionMask;
            GenerationConfig config;
            config.input_token_length = length;
            config.output_token_limit = decodeSteps + 1;
            // Only a retained single-request cache can reuse the full backing.
            // Concurrent slots acquire their own storage on admission.
            if (kvMemConfig.enabled && (pass != WarmupPass::Retain || maxBatch > 1)) {
                // An accepted suffix can leave KV ahead of the token returned
                // by Forward. The draft needs its own lookahead on top of that.
                const int64_t end = int64_t(length) + decodeSteps + (decodeSteps ? KvMemLookahead() : 0);
                std::lock_guard<std::mutex> guard(stateMutex);
                requestStates[&cache.front().first].kvMemTokens = int(std::min<int64_t>(end, kvMemConfig.maxTokens));
            }
            if (pass == WarmupPass::Sample) {
                config.do_sample = true;
                config.top_k = 10;
                config.top_p = 0.8f;
            }
            const auto start = std::chrono::steady_clock::now();
            int token = Forward(inputIds, attentionMask, positionIds, cache, config);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            for (int step = 0; step < decodeSteps; ++step) {
                Data nextIds(DataType::FLOAT32, {1, 1}, {(float)token});
                Data nextPositions(DataType::FLOAT32, {1, 1}, {(float)(length + step)});
                token = Forward(nextIds, attentionMask, nextPositions, cache, config);
            }
            return ms;
        };
        try {
            // As in paged AutoWarmup, load lazy weights before warming the
            // configured prefill chunk and both serving sampling paths.
            // Populate real KV shapes on the attention owner so the scheduler
            // can derive its byte budget for DP just as it does for TP.
            run(dp ? std::max(1, std::min(64, max_positions)) : 1, 0, WarmupPass::Load);
            if (!dp && !GetKVCacheInCPU() && Qwen4CudaOnlyDeviceMap(deviceMap)) {
                WarmupNumaMoeWeights();
                int context = max_positions;
                if (GetMaxTokens() > 0) context = std::min(context, GetMaxTokens());
                if (tokensLimit > 0) context = std::min(context, tokensLimit);
                const int drafts = engineOptions.mtp;
                const int dflashLookahead = (threadTpState && threadTpState->hasDFlash)
                    ? threadTpState->dflashLookahead
                    : (dflash ? dflash->Lookahead() : 0);
                const int steps = std::min(2 * (drafts + 1), std::max(0, context - 1));
                const int sampleSteps = std::min(2 * (std::max(drafts, dflashLookahead) + 1), std::max(0, context - 1));
                // Fixed strict prefill probes, captures and replays the full
                // requested width below. Keep this eager weight/KV warmup
                // small to avoid retaining large buffers in decode graphs.
                const bool mappedInput = engineOptions.strict && embeddingRegistration;
                const int warmRows = (fastq4::MappedExperts::active() || mappedInput) ?
                    std::min(GetChunkedPrefillSize(), 512) : GetChunkedPrefillSize();
                const int length = std::max(1, std::min(warmRows, context - steps));
                std::printf("[fastq4] Qwen4-Exp runtime warmup: prefill %d tokens, decode %d steps, MTP %d.\n",
                    length, steps, drafts);
                std::fflush(stdout);
                run(std::min(length, 16), sampleSteps, WarmupPass::Sample);
                if (executionMode == ExecutionMode::Gpu && threadTpRank < 0) {
                    std::vector<int> devices;
                    if (threadTpState && !threadTpState->hybrid.hostMoe)
                        devices = threadTpState->devices;
                    else if (!threadTpState && deviceMap.size() == 1 && !cache.empty())
                        devices = cache.front().first.dataDeviceIds;
                    prefillL2 = qwen4::TunePrefillL2(devices, length, hcCount, embed_dim,
                        [&] { return run(length, 0, WarmupPass::Measure); });
                }
                run(length, steps, WarmupPass::Retain);
            }
            this->elementsInKVCachePerToken = 0;
            for (int layer = 0; layer < this->block_cnt; layer++) {
                if (!this->IsLinearAttentionLayer(layer) &&
                    cache[layer].first.dims.size() == 3) {
                    this->elementsInKVCachePerToken +=
                        cache[layer].first.dims[0] * cache[layer].first.dims[2] +
                        cache[layer].second.dims[0] * cache[layer].second.dims[2];
                }
            }
            if (!dp) ReserveServingCache(cache);
            const auto &reserved = threadTpState && !threadTpState->ranks.empty()
                ? threadTpState->ranks.front()->servingCache : servingCache;
            if (reserved) reserved->prefillL2 = std::move(prefillL2);
        } catch (...) {
            ClearWarmupCache(cache);
            throw;
        }
        ClearWarmupCache(cache);
        // Native MTP on TP shares capture scratch across shapes. Pinning even
        // one oversized prefill block there forces long prompts to allocate
        // again. Consolidate the idle warmup blocks before capture on each rank.
        const bool tp = threadTpState && !threadTpState->ranks.empty();
        const bool reservePrefillFirst = tp && threadTpState->ranks.front()->UsesNativeMtpServingGraphs();
        if (!reservePrefillFirst) PreCaptureServingGraphs();
        // Exchange routes vary between chunks. Reuse unpinned warmup storage
        // for the resulting expert shapes once decode graphs own their buffers.
        const bool gpu = executionMode == ExecutionMode::Gpu;
        const bool singleKv = kvMemConfig.enabled && maxBatch == 1 && !GetKVCacheInCPU() &&
                              (gpu || executionMode == ExecutionMode::Hybrid);
        const auto *admission = RequestAdmissionCache();
        // A layer split can stage routed rows on the GPU even when decode
        // uses CPU experts. Consolidate warmup blocks for the next chunk.
        const bool reuseIdle = gpu || (executionMode == ExecutionMode::Hybrid && !kvMemConfig.enabled) ||
                               GraphPolicy::StagedDecode(*this) ||
                               (admission && admission->residentPlan != ResidentPlan::None);
        auto forEachRank = [&](auto &&prepare) {
            if (tp) {
                for (auto &rank : threadTpState->ranks) prepare(*rank);
            } else {
                prepare(*this);
            }
        };
        // Strict replay pins its own graph buffers. Keep warmup blocks in
        // the CUDA pool where graph preflight can reuse or release them.
        // A separate eager arena would remain live but inaccessible to graphs.
        if (!engineOptions.strict && (singleKv || (reuseIdle && !GetKVCacheInCPU()))) {
            Qwen4CudaDeviceGuard guard;
            if (tp && threadTpState->devices.size() == 2 && !threadTpState->hybrid.hostMoe)
                Q4WarmTP2P2PAllReduce();
            forEachRank([reuseIdle](Qwen4ExpModel &rank) {
                if (!rank.servingCache) return;
                const auto &cache = *rank.servingCache;
                // KVMem has no paged allocation on full-attention layers.
                const auto &layers = cache.layers;
                auto page = std::find_if(layers.begin(), layers.end(), [](const auto &layer) {
                    return layer.first && layer.first->dataDeviceIds.size() == 1;
                });
                if (page == layers.end()) return;
                const int device = page->first->dataDeviceIds.front();
                Q4CudaSetDevice(device);
                Q4CudaSyncDevice(device);
                size_t continuation = cache.continuedPrefillBytes;
                if (!reuseIdle) {
                    // The hybrid KVMem pool retains hot KV separately. Budget
                    // concurrent recurrent snapshots and the same HC scratch
                    // as the verifier, within the measured spare capacity.
                    int64_t stateBytes = 0;
                    for (const auto &layer : layers) {
                        if (layer.first && layer.second && layer.first->isLinearAttention &&
                            layer.first->dataDeviceIds == page->first->dataDeviceIds)
                            stateBytes += layer.first->GetBytes() + layer.second->GetBytes();
                    }
                    const int copies = int(cache.kvMemStorage.count(rank.block_cnt)) +
                        (rank.PrefixCacheEnabled() ? std::min(kInplaceKvMemRecords, RecurrentPrefixMaxRecords(1)) + 1 : 0);
                    const int64_t rows = std::clamp(rank.GetChunkedPrefillSize(), 0, rank.kvMemConfig.maxTokens);
                    const int64_t scratch = rank.HcPrefillScratchBytes(rows);
                    continuation = std::min(stateBytes * copies + scratch,
                        std::max<int64_t>(0, Qwen4KvAvailableBytes(device)));
                }
                rank.prefillReservation = TakeIdleCudaPrefillWorkspace(continuation);
                if (rank.prefillReservation)
                    std::printf("[fastq4] Qwen4-Exp GPU %d: %.2f MiB of workspace for prefill allocations.\n",
                        device, rank.prefillReservation->Capacity() / 1048576.0);
            });
            if (tp) prefillReservation = threadTpState->ranks.front()->prefillReservation;
        }
        if ((singleKv || (gpu && maxBatch > 1 && kvMemConfig.enabled && !GetKVCacheInCPU())) &&
            kvMemConfig.maxTokens > Qwen4KvMem::deviceIndexTokens)
            ReserveKvMemIndices();
        if (reservePrefillFirst) PreCaptureServingGraphs();
        if (!threadTpState && threadTpRank < 0 && GetMoeCpuCacheBytes() &&
            std::any_of(weights.begin(), weights.end(), [](const auto &layer) {
                return layer.size() > 3 && layer[2] && layer[3] &&
                    layer[2]->isDiskWeight && layer[3]->isDiskWeight &&
                    layer[2]->dataType == DATA_GGUF_FORMAT && layer[3]->dataType == DATA_GGUF_FORMAT;
            })) {
            const uint64_t added = PreloadDiskMoeCache(weights);
            if (added) std::printf("[fastq4] Qwen4 disk GGUF RAM preload: %.2f MiB within configured cache budget.\n",
                added / double(1ULL << 20));
        }
#if defined(__GLIBC__)
        if (threadTpState) malloc_trim(0);
#endif
        std::printf("finish.\n");
    }

} // namespace q4core
