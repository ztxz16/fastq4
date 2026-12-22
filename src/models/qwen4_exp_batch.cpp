#include "qwen4_exp_batch_state.h"

namespace q4core {
// Request orchestration shares stateless math across concatenated row segments.
// Attention, rejection sampling and recurrent checkpoints keep request ownership.
    void Qwen4BatchView(Data &view, const Data &source, int start, int rows) {
        Q4Check(source.dims.size() == 3 && source.dims[0] == 1 &&
            start >= 0 && rows > 0 && rows <= source.dims[1] && start <= source.dims[1] - rows,
            "Qwen4 batch row view is out of range.");
        view.FakeFrom(source, (size_t)start * source.dims.back() * source.unitSize);
        view.Resize({1, rows, source.dims.back()});
    }

    void Qwen4BatchPack(const std::vector<Data*> &parts, Data &output) {
        Q4Check(!parts.empty(), "Qwen4 cannot concatenate an empty batch.");
        int rows = 0;
        for (auto *part : parts) {
            Q4Check(part->dims.size() == 3 && part->dims[0] == 1 &&
                part->dims.back() == parts.front()->dims.back() &&
                part->dataType == parts.front()->dataType,
                "Qwen4 batch tensors have incompatible shapes.");
            Q4Check(part->dims[1] > 0 && rows <= std::numeric_limits<int>::max() - part->dims[1],
                "Qwen4 batch row count exceeds tensor indexing capacity.");
            rows += part->dims[1];
        }
        output.CopyFrom(*parts.front());
        if (parts.size() == 1) return;
        output.Expansion({1, rows, output.dims.back()});
        for (size_t i = 1; i < parts.size(); ++i) CatDirect(output, *parts[i], 1);
    }

void Qwen4ExpModel::InvalidateServingBatchGraphs(const Data *key) {
    std::lock_guard<std::mutex> guard(stateMutex);
    auto state = requestStates.find(key);
    if (state != requestStates.end() && state->second.batchState)
        state->second.batchState->Remove(&state->second);
}

void Qwen4ExpModel::ClearServingBatchGraphs() {
    std::lock_guard<std::mutex> guard(stateMutex);
    servingBatchState.reset();
}

bool Qwen4ExpModel::HasCapturedIndirectGraph(int batch, int rowsPerRequest, bool draft) const {
    if (!servingBatchState || batch <= 0 || rowsPerRequest <= 0) return false;
    auto ph = servingBatchState->graphs.find(draft ? 0 : -1);
    if (ph == servingBatchState->graphs.end()) return false;
    auto it = ph->second.find(RequestBatchState::IndirectKey(batch, rowsPerRequest));
    if (it == ph->second.end()) return false;
    const auto &entry = it->second;
    const bool shortQsa = GraphPolicy::ShortQsa(*this, batch, rowsPerRequest);
    for (const auto &graph : entry.graphs[shortQsa])
        if (graph && graph->CanReplay()) return true;
    return false;
}

bool Qwen4ExpModel::HasPendingOutputTokens(const Data *cacheKey) const {
    if (!cacheKey) return false;
    if (threadTpState) return threadTpState->ReadMtpOutput(cacheKey, false).pendingToken >= 0;
    std::lock_guard<std::mutex> guard(const_cast<std::mutex&>(stateMutex));
    auto it = requestStates.find(cacheKey);
    return it != requestStates.end() && it->second.mtpState &&
           !it->second.mtpState->pendingOutputTokens.empty();
}

bool Qwen4ExpModel::RequestBatchState::UseIndirectQsa(const Qwen4ExpModel &m,
        const std::vector<ForwardState*> &frames, const std::vector<BatchedRequest*> &drafts) {
    if (!m.kvMemConfig.enabled || CanRebindKvMem(m)) return true;
    const bool tiered = m.maxBatch > 1 && GraphPolicy::SupportsIndirectKvMem(m);
    if (!drafts.empty()) return tiered && std::all_of(drafts.begin(), drafts.end(), [&](const auto *r) {
        const auto &mtp = *r->state->mtpState;
        return Qwen4GetKvMem(mtp.key) && mtp.attentionState.kvMemTokens > 0;
    });
    return !frames.empty() && std::all_of(frames.begin(), frames.end(), [&](const auto *frame) {
        const auto &f = *frame->work;
        if (size_t(m.kvCacheId) >= f.pastKeyValues.size()) return false;
        const auto &key = f.pastKeyValues[m.kvCacheId].first;
        return Qwen4IsPagedKV(key) ||
            (tiered && f.verificationCapture && Qwen4GetKvMem(key) && f.requestState->kvMemTokens > 0);
    });
}

// Each rank prepares its own softmax mass. GatherLogits synchronizes the
// peers before calling rank zero's verifier. An empty shard selects dense
// verification before any remote candidate memory is read.
std::function<bool()> Qwen4ExpModel::ThreadTpState::PrepareShardVerification(
        int rank, const ForwardWorkspace &f, BatchGraph *graph, const Data &logits, int rows) {
    auto &shard = verifyShards[rank];
    shard = {};
    const auto &cfg = f.generationConfig;
    const auto range = qwen4_tp::VocabRange(vocabSize, devices.size(), rank);
    const int width = range.second - range.first;
    if (!graph || graph->inGraphTopKBounded || logits.Count(0) != uint64_t(rows) * width ||
        cfg.thinking || cfg.output_logits || cfg.repeat_penalty != 1.f ||
        cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty() ||
        !Q4CudaMtpCanVerifyShards(devices.size(), rows, cfg.top_k, cfg.top_p) ||
        !qwen4::CanSampleMtpShards(devices, rank)) return {};
    if (rank == 0) {
        const auto &q = *f.requestState->mtpState;
        if (!q.MatchesSampledPrefix(*f.hostInputTokens, rows - 1, vocabSize)) return {};
        for (const Data *data : {&q.proposalLogits, &q.proposalLogsumexp, &q.sampledTokenIds})
            if (data->dataDevice != CUDA || !data->cudaData || data->dataDeviceIds.empty() ||
                data->dataDeviceIds.front() != devices.front()) return {};
    }
    auto &sampling = graph->Sampling();
    if (sampling.candidates.GetBytes() < size_t(rows) * Q4CudaLogitsTopKCapacity * sizeof(Q4CudaTopKCandidate))
        return {};
    // The dense fallback re-applies the same idempotent mask after gather.
    f.MaskMinimumLogits(static_cast<float *>(logits.cudaData), width, range.first);
    if (!Q4CudaMtpPrepareVerifyShard(shard, static_cast<const float *>(logits.cudaData),
            range.first, width, rows, static_cast<Q4CudaTopKCandidate *>(sampling.candidates.cudaData),
            sampling.scratch.cudaData, sampling.scratch.GetBytes(), cfg.temperature) || rank != 0) return {};
    return [this, &f, rows] {
        const auto &cfg = f.generationConfig;
        sharedVerifiedTokens.assign(1, std::vector<int>(rows, -1));
        int accepted = 0;
        if (!Q4CudaMtpVerifyShards(verifyShards.data(), verifyShards.size(), f.ProposalView(),
                vocabSize, rows, cfg.top_k, cfg.top_p, sharedVerifiedTokens.front().data(), accepted)) return false;
        sharedAcceptedFlags.assign(1, std::vector<unsigned char>(rows - 1, 0));
        std::fill_n(sharedAcceptedFlags.front().begin(), accepted, 1);
        return true;
    };
}

// Each rank selects the same scaled scores as the dense sampler. The global
// top-k is contained in the union of shard top-k lists, including ties.
void Qwen4ExpModel::SampleIndependentTpBatch(BatchGraph &graph,
        const std::vector<ForwardState*> &frames) {
    auto &tp = *threadTpOwner;
    auto &logits = graph.logits;
    const int rows = frames.size(), capacity = Q4CudaLogitsTopKCapacity;
    if (!tp.vocabSize || Qwen4TensorDumpDirectory()) return;
    const auto range = qwen4_tp::VocabRange(tp.vocabSize, tp.devices.size(), threadTpRank);
    const int width = range.second - range.first;
    std::vector<Q4CudaTopKRow> inputs;
    for (int i = 0; i < rows; ++i) {
        const auto &config = frames[i]->work->generationConfig;
        const float inv = 1.f / config.temperature;
        if (config.output_logits || config.IsSimpleGreedy() || config.top_k > capacity ||
            !std::isfinite(inv) || inv <= 0 || std::fabs(config.repeat_penalty - 1.f) > 1e-6 ||
            config.tool_call_token_mask || !config.tool_call_allowed_token_ids.empty()) return;
        inputs.push_back({static_cast<const float*>(logits.cudaData) + size_t(i) * width, inv});
    }
    const size_t scratch = Q4CudaLogitsTopKWorkspaceBytes(rows, width);
    const size_t count = size_t(rows) * capacity;
    const int device = tp.devices[threadTpRank];
    auto &sampling = graph.Sampling();
    bool ready = logits.dims == std::vector<int>({1, rows, width}) && width >= capacity &&
        scratch && (scratch+3)/4 <= INT_MAX && count <= INT_MAX/2 &&
        Qwen4PrepareDecodeGraphWorkspace(sampling.scratch, INT32, {int((scratch+3)/4)}, device) &&
        Qwen4PrepareDecodeGraphWorkspace(sampling.candidates, INT32, {int(count*2)}, device);
    if (!ThreadTpAllTrue(ready)) return;

    // Coalesce adjacent rows with the same mask into one launch.
    auto maskedIds = [&](int row) {
        const auto &f = *frames[row]->work;
        auto ids = f.MinOutputRows() ? f.MinimumIds(width, range.first) : std::vector<int>{};
        f.AppendThinkingIds(ids, width, range.first);
        return ids;
    };
    auto ids = maskedIds(0);
    for (int start = 0, next = 1; next <= rows; ++next) {
        auto following = next < rows ? maskedIds(next) : std::vector<int>{};
        if (next < rows && following == ids) continue;
        if (!ids.empty()) {
            Data span;
            Qwen4BatchView(span, logits, start, next-start);
            Q4ResetLogitsOfEOSAll(next-start, &span, ids);
        }
        start = next;
        ids = std::move(following);
    }

    auto *selected = static_cast<Q4CudaTopKCandidate*>(sampling.candidates.cudaData);
    ready = Q4CudaLogitsTopK(inputs.data(), rows, width, selected,
        sampling.scratch.cudaData, scratch);
    auto &shard = tp.topCandidates[threadTpRank];
    if (ready) {
        std::vector<Q4CudaTopKCandidate> host(count);
        Q4CudaCopyFromDeviceToHost(host.data(), selected, count * sizeof(*selected));
        shard.resize(count);
        for (size_t i = 0; i < count; ++i) {
            if (host[i].token < 0) { ready = false; break; }
            shard[i] = {range.first + host[i].token, host[i].score};
        }
    }
    if (!ThreadTpAllTrue(ready)) return;
    std::vector<std::pair<float,int>> merged;
    for (int row = 0; row < rows; ++row) {
        auto &f = *frames[row]->work;
        f.batchSampledToken = -1;
        if (threadTpRank != 0) continue;
        const int k = std::max(1, f.generationConfig.top_k);
        merged.clear();
        for (const auto &part : tp.topCandidates) for (int j = 0; j < k; ++j) {
            const auto &candidate = part[size_t(row)*capacity+j];
            merged.emplace_back(candidate.second, candidate.first);
        }
        std::partial_sort(merged.begin(), merged.begin()+k, merged.end(), [](auto a, auto b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        f.batchSampledToken = LLMSamplingSortedCandidates(merged, k, f.generationConfig.top_p);
    }
    tp.Barrier(); // Every shard remains live until rank zero finishes merging.
}

// The parent owns scheduler order and each rank owns its recurrent and KV state.
// Both ranks must use the same row ordering for reductions and vocabulary gather.
bool Qwen4ExpModel::TryThreadTpDecodeBatch(const std::vector<BatchedRequest*> &requests) {
    if (!threadTpState || requests.empty() ||
        !GetBackendOptions().cudaGraph || GetKVCacheInCPU() || !CanBatchKvMem() ||
        (dataType != FLOAT16 && dataType != BFLOAT16)) return false;
    // DFlash can replay a hybrid graph after KV reclaims pages. Its NVFP4
    // records stay read-only and all EP ranks must switch together.
    auto &tp = *threadTpState;
    const auto *cache = RequestAdmissionCache();
    const bool fixed = cache && cache->residentPlan == ResidentPlan::Fixed;
    // Fixed placement was validated on all ranks at startup. Only a
    // revocable cache needs the single-request path and a fresh eligibility check.
    const bool tryResident = fixed || (requests.size() == 1 && tp.hybrid.hostMoe && !tp.ranks.empty() &&
        (!tp.hasDFlash || (tp.hybrid.hybridEp && cache && cache->residentPlan == ResidentPlan::Elastic)) &&
        std::all_of(tp.ranks.begin(), tp.ranks.end(), [](const auto &rank) {
            return rank->CanUseResidentExperts();
        }));
    if (!tp.hasDFlash && engineOptions.mtp > 0 &&
        (tp.ranks.empty() || (!tryResident && !tp.ranks.front()->UsesNativeMtpServingGraphs()) ||
         !std::all_of(requests.begin(), requests.end(), [](const auto *r) { return r->verify; }))) return false;
    std::lock_guard<std::mutex> guard(tp.forwardMutex);
    std::vector<ThreadTpState::RequestCache*> slots;
    for (const auto *r : requests) {
        auto it = tp.caches.find(&r->cache->front().first);
        if (it == tp.caches.end() || !it->second || it->second->failed || r->state->UsesMediaPositions())
            return false;
        slots.push_back(it->second.get());
    }
    // Rank zero owns these views. Publish their committed lengths while the
    // device is still executing; the scheduler observes them after RunRanks.
    std::function<void()> publishKv = [&] {
        for (size_t i = 0; i < requests.size(); ++i) {
            if (!slots[i]->ownsRankZero) continue;
            for (int layer = 0; layer < block_cnt; ++layer) {
                auto &kv = slots[i]->ranks[0][layer], &view = requests[i]->cache->at(layer);
                Qwen4BorrowCudaTensor(kv.first, view.first, IsLinearAttentionLayer(layer), false);
                Qwen4BorrowCudaTensor(kv.second, view.second, IsLinearAttentionLayer(layer), false);
            }
        }
    };
    bool fallback = false;
    try {
        tp.RunRanks([&](int rank) {
            auto &model = *tp.ranks[rank];
            std::vector<BatchedRequest> local(requests.size());
            std::vector<BatchedRequest*> batch;
            for (size_t i = 0; i < requests.size(); ++i) {
                auto &r = local[i];
                auto &source = *requests[i];
                r.cache = rank == 0 && !slots[i]->ownsRankZero ? source.cache : &slots[i]->ranks[rank];
                r.state = &model.requestStates.at(&r.cache->front().first);
                r.input.CopyFrom(source.input); r.position.CopyFrom(source.position);
                if (!source.mask.dims.empty()) r.mask.CopyFrom(source.mask);
                r.config = source.config; r.lastTokens = source.lastTokens;
                r.verify = source.verify;
                if (rank == 0) r.logits = source.logits;
                batch.push_back(&r);
            }
            Qwen4ResidentExperts resident;
            // DFlash already has a batched hybrid verifier for incomplete ranks.
            const bool bound = tryResident && local.front().TryResidentDecode(model, resident);
            if (tryResident && !bound && (!tp.hasDFlash || kvMemConfig.enabled)) {
                if (rank == 0) fallback = true;
                return;
            }
            model.ForwardMtpBatch(batch, rank == 0 ? publishKv : std::function<void()>{});
            if (rank == 0) for (size_t i = 0; i < requests.size(); ++i)
                requests[i]->output = std::move(local[i].output);
        }, !tp.hasDFlash && engineOptions.mtp == 0,
           tp.pendingDraft.Active() && requests.size() == 1 && requests[0]->verify && tp.caches.size() == 1);
    } catch (...) {
        for (auto *slot : slots) slot->failed = true;
        throw;
    }
    return !fallback;
}

bool Qwen4ExpModel::TryForwardDecodeBatch(const Data &inputIds, const Data &attentionMask,
        const Data &positionIds, std::vector<std::pair<Data, Data>> &cache,
        RequestState &state, const GenerationConfig &config,
        const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits,
        int &token) {
    if (executionMode == ExecutionMode::Cpu || !GetBackendOptions().cudaGraph ||
        threadTpRank >= 0 || !CanBatchKvMem() ||
        state.UsesMediaPositions() || GetKVCacheInCPU() ||
        !Qwen4CudaOnlyDeviceMap(deviceMap) || inputIds.dims != std::vector<int>({1, 1}) ||
        cache.empty() || cache.front().first.dims.empty()) return false;
    const bool mtp = !state.mtpDisabled && MtpSupportsGenerationConfig(config);
    if (mtp) {
        const bool hasProposals = threadTpState ? threadTpState->ReadMtpOutput(&cache.front().first, false).hasProposals
                                               : state.mtpState && !state.mtpState->proposals.empty();
        if (!hasProposals) return false;
    }
    BatchedRequest request;
    request.cache = &cache;
    request.state = &state;
    request.verify = mtp;
    Qwen4ResidentExperts resident;
    if (CanUseResidentExperts() && HasDeviceEmbedding() &&
        (!mtp || !dflash || servingCache->residentPlan != ResidentPlan::None)) {
        request.TryResidentDecode(*this, resident);
    }
    if (Qwen4ResidentExperts::Mode(this) == ExecutionMode::Hybrid) {
        if (kvMemConfig.enabled && !threadTpState) return false;
        const bool tpGraph = threadTpState && (threadTpState->hybrid.hybridEp ||
            (threadTpState->hybrid.hostMoe && !threadTpState->hasDFlash && !threadTpState->ranks.empty() &&
             threadTpState->ranks.front()->CanUseResidentExperts()) ||
            (mtp && BatchGraph::HostTpVerify(*this)));
        const bool singleVerify = mtp && (dflash || (UsesNativeMtpServingGraphs() &&
            !Qwen4NeedsOrderedDecode(config))) && attentionDpRank < 0 && deviceMap.size() == 1;
        const bool exchangeGraph = !threadTpState && (hybridOwnedPp || singleVerify) && Qwen4HasExchangeExperts(weights);
        const bool singleDecode = !mtp && GraphPolicy::StagedDecode(*this);
        if (!tpGraph && !exchangeGraph && !singleDecode &&
            !(singleVerify && BatchGraph::LocalHybridTarget(*this))) return false;
    }
    if (!mtp && state.mtpState) {
        if (dflash && state.mtpState->dflashSession) dflash->ClearPendingProposal(*state.mtpState->dflashSession);
        state.mtpState->proposals.clear();
        state.mtpState->targetCheckpointPrepared = false;
    }
    request.config = &config;
    request.input.CopyFrom(inputIds);
    request.mask.CopyFrom(attentionMask);
    request.position.CopyFrom(positionIds);
    request.lastTokens = lastTokens;
    if (logits) request.logits = *logits;
    if (threadTpState) {
        if (!TryThreadTpDecodeBatch({&request})) return false;
    } else ForwardMtpBatch({&request});
    token = request.output.front();
    return true;
}

bool Qwen4ExpModel::PopPendingResponseToken(ResponseContext *context, int, int &token) {
    if (!context || context->pastKeyValues.empty() || threadTpRank >= 0)
        return false;
    if (threadTpState) {
        const auto output = threadTpState->ReadMtpOutput(&context->pastKeyValues.front().first, true);
        if (output.pendingToken < 0) return false;
        token = output.pendingToken;
        return true;
    }
    // Match serving-slot lock order. The scheduler checks stop tokens, output
    // limits and grammar after every published token and advances its position
    // once for each extra result. The next batch therefore sees one new anchor
    // per request, regardless of how many proposals each request accepted.
    std::lock_guard<std::mutex> servingGuard(decodeServingMutex);
    std::lock_guard<std::mutex> stateGuard(stateMutex);
    const Data *key = &context->pastKeyValues.front().first;
    const auto slot = decodeServingSlots.find(key);
    if (slot != decodeServingSlots.end()) key = &slot->second->cache.front().first;
    const auto found = requestStates.find(key);
    if (found == requestStates.end() || !found->second.mtpState ||
        found->second.mtpState->pendingOutputTokens.empty()) return false;
    auto &pending = found->second.mtpState->pendingOutputTokens;
    token = pending.front(); pending.pop_front();
    return true;
}

std::vector<int> Qwen4ExpModel::ForwardBatch(int batch, const Data &inputIds,
        const std::vector<Data*> &attentionMasks, const std::vector<Data*> &positionIds,
        const std::vector<int> &seqLens, std::vector<std::pair<Data*, Data*>> &pastKeyValues,
        const std::vector<GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits) {
    Q4Check(batch > 0 && batch == int(seqLens.size()) &&
        pastKeyValues.size() == size_t(batch) * block_cnt,
        "Qwen4 batched cache pointer count is invalid.");
    std::vector<std::vector<std::pair<Data, Data>>*> owners;
    {
        std::lock_guard<std::mutex> guard(stateMutex);
        for (int i = 0; i < batch; ++i) {
            auto found = requestStates.find(pastKeyValues[i * block_cnt].first);
            Q4Check(found != requestStates.end() && found->second.cacheOwner,
                "Qwen4 pointer batches require registered request caches; use ForwardRequests for owned cache vectors.");
            auto *owner = found->second.cacheOwner;
            for (int layer = 0; layer < block_cnt; ++layer)
                Q4Check(&owner->at(layer).first == pastKeyValues[i * block_cnt + layer].first &&
                    &owner->at(layer).second == pastKeyValues[i * block_cnt + layer].second,
                    "Qwen4 batched cache pointers do not belong to the same request.");
            owners.push_back(owner);
        }
    }
    return ForwardRequests(inputIds, attentionMasks, positionIds, seqLens, owners,
                           generationConfigs, lastTokens, logits);
}

std::vector<int> Qwen4ExpModel::ForwardRequests(
        const Data &inputIds, const std::vector<Data*> &attentionMasks,
        const std::vector<Data*> &positionIds, const std::vector<int> &seqLens,
        const std::vector<std::vector<std::pair<Data, Data>>*> &caches,
        const std::vector<GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits) {
    CudaPrefillReservationScope reservation(&prefillReservation);
    const size_t count = seqLens.size();
    Q4Check(count > 0 && caches.size() == count &&
        attentionMasks.size() == count && positionIds.size() == count &&
        generationConfigs.size() == count &&
        inputIds.dims.size() == 2 && inputIds.dims[0] == 1 &&
        inputIds.Count(0) == std::accumulate(seqLens.begin(), seqLens.end(), uint64_t(0)),
        "Qwen4 received an invalid request batch.");
    if (SupportsPrefillBatching())
        return ForwardDpRequests(inputIds, attentionMasks, positionIds, seqLens, caches,
                                 generationConfigs, lastTokens, logits);
    PrepareWeights();
    std::lock_guard<std::mutex> servingGuard(decodeServingMutex);
    std::vector<std::vector<std::pair<Data, Data>>*> bound;
    struct FailureGuard {
        Qwen4ExpModel &model;
        const std::vector<std::vector<std::pair<Data, Data>>*> &caches;
        bool completed = false;
        ~FailureGuard() {
            if (completed) return;
            for (auto *cache : caches) if (cache && !cache->empty()) {
                auto slot = model.decodeServingSlots.find(&cache->front().first);
                if (slot != model.decodeServingSlots.end() && slot->second) slot->second->failed = true;
            }
        }
    } failure{*this, caches};
    std::vector<std::unique_ptr<BatchedRequest>> storage;
    std::vector<BatchedRequest*> ready;
    const bool batchDecode = threadTpRank < 0 && CanBatchKvMem();
    // Nonresident experts cannot bind a GPU graph, but a local MTP verifier
    // can pack the target rows while each lane keeps its own KV and rollback.
    const bool hybridKvVerify = !batchDecode && kvMemConfig.enabled && !threadTpState &&
        threadTpRank < 0 && executionMode == ExecutionMode::Hybrid && !HasDFlashDraft() &&
        !hybridOwnedPp && attentionDpRank < 0 && deviceMap.size() == 1 &&
        Qwen4CudaOnlyDeviceMap(deviceMap) && !GetKVCacheInCPU();
    std::vector<int> result(count, -1);
    int offset = 0;
    std::set<const void*> owners;
    for (size_t i = 0; i < count; ++i) {
        Q4Check(seqLens[i] > 0 && caches[i] &&
            caches[i]->size() >= (size_t)block_cnt && positionIds[i] && owners.insert(caches[i]).second,
            "Qwen4 request batch has missing or duplicate request storage.");
        storage.emplace_back(new BatchedRequest);
        auto &r = *storage.back();
        r.cache = &BindDecodeServingCache(*caches[i]); bound.push_back(r.cache); r.config = &generationConfigs[i]; r.resultIndex = i;
        if (inputIds.dataDevice == CPU && inputIds.dataType == FLOAT32 && inputIds.cpuData &&
            !inputIds.multiDeviceData && inputIds.strides.back() == 1) {
            r.input.dataType = FLOAT32;
            r.input.Resize({1, seqLens[i]});
            r.input.Allocate(false);
            std::memcpy(r.input.cpuData, inputIds.cpuData + size_t(offset)*sizeof(float), r.input.GetBytes());
        } else {
            Split(inputIds, 1, offset, offset + seqLens[i], r.input);
        }
        offset += seqLens[i];
        r.position.CopyFrom(*positionIds[i]);
        if (attentionMasks[i]) r.mask.CopyFrom(*attentionMasks[i]);
        if (i < lastTokens.units.size()) r.lastTokens.units.push_back(lastTokens.units[i]);
        if (logits && i < logits->size()) r.logits.push_back((*logits)[i]);
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            r.state = &requestStates[&r.cache->front().first];
            requestStates[&caches[i]->front().first].cacheOwner = caches[i];
        }
        const bool usesMtp = !r.state->mtpDisabled && MtpSupportsGenerationConfig(*r.config);
        if (threadTpState) {
            const auto output = threadTpState->ReadMtpOutput(&r.cache->front().first, true);
            if (output.pendingToken >= 0) {
                result[i] = output.pendingToken;
                continue;
            }
            r.verify = usesMtp && output.hasProposals;
        } else if (auto *mtp = r.state->mtpState.get()) {
            if (!mtp->pendingOutputTokens.empty()) {
                result[i] = mtp->pendingOutputTokens.front();
                mtp->pendingOutputTokens.pop_front();
                continue;
            }
            if (!usesMtp) {
                mtp->proposals.clear();
                mtp->targetCheckpointPrepared = false;
            }
            r.verify = usesMtp && !mtp->proposals.empty();
        }
        const bool scalarTpMtp = threadTpState && !threadTpState->hasDFlash && engineOptions.mtp > 0 &&
            !r.verify;
        // Decode requests may have different positions and accepted prefix lengths.
        if (!(batchDecode || (hybridKvVerify && r.verify)) || seqLens[i] != 1 || scalarTpMtp ||
            r.state->UsesMediaPositions() || (usesMtp && !r.verify) || IsSinglePrefillTail(*r.state, *r.config)) {
            result[i] = ForwardBatchInternal(1, r.input, r.mask, r.position, *r.cache,
                *r.config, r.lastTokens, r.logits.empty() ? nullptr : &r.logits)[0];
        } else {
            ready.push_back(&r);
        }
    }
    // Preserve row bindings when scheduler handle order changes or slots serve
    // new clients. Sampling/results still use each request's resultIndex.
    std::sort(ready.begin(), ready.end(), [](const auto *a, const auto *b) {
        return std::less<const Data*>()(&a->cache->front().first, &b->cache->front().first);
    });
    bool batched = false;
    if (threadTpState && !ready.empty()) {
        batched = TryThreadTpDecodeBatch(ready);
    } else if (ready.size() > 1) {
        batched = true;
        Qwen4ResidentExperts resident;
        if (servingCache && servingCache->residentPlan == ResidentPlan::Fixed)
            batched = EnterResidentExperts(resident);
        if (batched) ForwardMtpBatch(ready);
    }
    for (auto *r : ready) {
        result[r->resultIndex] = batched ? r->output.front() :
            ForwardBatchInternal(1, r->input, r->mask, r->position, *r->cache,
                *r->config, r->lastTokens, r->logits.empty() ? nullptr : &r->logits)[0];
    }
    for (size_t i = 0; i < count; ++i) PublishDecodeServingCache(*caches[i], *bound[i]);
    failure.completed = true;
    return result;
}

    void Qwen4ExpModel::ConfigureAttentionParallel(int size) {
        if (size == 1) {
            if (SupportsPrefillBatching()) throw std::invalid_argument("Cannot change a configured Qwen4 attention DP layout");
            return;
        }
        if (size != 2 || !threadTpState || threadTpState->devices.size() != 2 ||
            !threadTpState->routedExpertEp2 || threadTpState->hybrid.hostMoe || !threadTpState->ranks.empty())
            throw std::invalid_argument("Qwen4 attention DP2 requires two GPU EP ranks before warmup");
        if (kvMemConfig.enabled || GetKVCacheInCPU())
            throw std::invalid_argument("Qwen4 attention DP2 requires device-local KV");
        if (engineOptions.mtp > 0)
            throw std::invalid_argument("Qwen4 attention DP2 supports ordinary or DFlash2 decoding only");
        if (saveHistoryChat) throw std::invalid_argument("History caching is not supported with Qwen4 attention DP2");
        if (engineOptions.prefix)
            throw std::invalid_argument("Prefix cache is not supported with Qwen4 attention DP2");
        threadTpState->attentionDp2 = true;
    }

    const char *Qwen4ExpModel::AttentionParallelMediaError() const {
        return SupportsPrefillBatching() ? "Qwen4 attention DP2 supports text-only requests"
                                        : nullptr;
    }

    bool Qwen4ExpModel::SetSaveHistoryChat(bool save) {
        return !(save && SupportsPrefillBatching()) && ModelRuntime::SetSaveHistoryChat(save);
    }

    bool Qwen4ExpModel::SupportsPrefillBatching() const {
        return threadTpState && threadTpState->attentionDp2;
    }

    bool Qwen4ExpModel::AgreeGraph(bool value) {
        return attentionDpRank >= 0 ? attentionDpExpertGroup->AllTrue(attentionDpRank, value)
                                    : ThreadTpAllTrue(value);
    }

    void Qwen4ExpModel::BindDpGraphPair(BatchGraph &graph) {
        auto &tp = *attentionDpExpertGroup;
        const int rank = attentionDpRank;
        tp.dpGraphIds[rank] = graph.dpGeneration;
        if (rank == 0) ++tp.dpGraphClock;
        tp.Barrier();
        // NCCL captures are collective. Eviction or a pointer change on one
        // rank invalidates the other half even when its local shape is unchanged.
        if (!graph.dpGeneration || tp.dpGraphIds[1 - rank] != graph.dpGeneration) {
            graph.Reset();
            graph.dpGeneration = tp.dpGraphClock;
        }
        graph.tpModel = this;
    }

    void Qwen4ExpModel::RunDpPeerExperts() {
        auto &tp = *attentionDpExpertGroup;
        Qwen4MtpGdnModeGuard verifyMode(tp.dpVerifyWave);
        auto experts = [&] {
            Data unused;
            for (int layer = 0; layer < block_cnt; ++layer) RunDpExperts(layer, nullptr, unused);
        };
        if (!tp.dpVerifyWave || !AgreeGraph(GetBackendOptions().cudaGraph)) {
            experts();
            return;
        }
        const int rows = tp.dpRows[1 - attentionDpRank];
        if (!servingBatchState) servingBatchState = std::make_shared<RequestBatchState>();
        auto &entry = servingBatchState->Select(1, RequestBatchState::IndirectKey(1, rows), maxBatch);
        if (!entry) entry = std::make_shared<BatchGraph>();
        auto &graph = *entry;
        graph.device = graph.recorder.device = tp.devices[attentionDpRank];
        BindDpGraphPair(graph);
        if (graph.CanReplay()) {
            Q4Check(graph.Replay(), "Qwen4 DP peer expert graph replay failed");
        } else {
            graph.Begin();
            graph.Dense(0, experts);
            graph.Seal("peer verify", rows, true);
        }
    }

    void Qwen4ExpModel::RunDpExperts(int layer, const Data *input, Data &output) {
        auto &tp = *attentionDpExpertGroup;
        const int r = attentionDpRank;
        struct Restore {
            int &rank;
            ThreadTpState *&owner;
            ThreadTpState *previousOwner;
            int previousRank;
            ~Restore() { rank = previousRank; owner = previousOwner; }
        } restore{threadTpRank, threadTpOwner, threadTpOwner, threadTpRank};
        threadTpOwner = &tp;
        threadTpRank = r;
        Data full;
        // Experts are partitioned by expert ID; the shared expert stays tensor-parallel.
        // Both ranks evaluate their partial MoE for the same row order. Reduce-scatter
        // returns just the rows belonging to the next rank-local attention layer.
        const bool paired = tp.dpRows[0] && tp.dpRows[1];
        const bool ragged = paired && tp.dpRows[0] != tp.dpRows[1];
        Qwen4ReduceScatterScope scatter(paired && !ragged);
        if (ragged) {
            const int total = tp.dpRows[0] + tp.dpRows[1];
            Q4Check(input && input->dims == std::vector<int>({1, tp.dpRows[r], embed_dim}) &&
                int64_t(total) * embed_dim <= INT_MAX &&
                qwen4::PrepareOutput(full, input->dataType, {1, total, embed_dim}, tp.devices[r]),
                "Qwen4 DP ragged expert input shape mismatch");
            const size_t offset = r ? size_t(tp.dpRows[0]) * embed_dim * full.unitSize : 0;
            Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                static_cast<uint8_t *>(full.cudaData) + offset, input->cudaData, input->GetBytes()) &&
                Q4NcclAllGatherVInplace(full.cudaData, {tp.dpRows[0] * embed_dim, tp.dpRows[1] * embed_dim},
                                             full.dataType, tp.devices[r]), "Qwen4 DP ragged all-gather failed");
        } else if (paired) {
            Q4Check(input && ThreadTpAllGatherRows(*input, full), "DP2 expert input all-gather failed.");
        } else {
            const int root = tp.dpRows[0] ? 0 : 1;
            // The peer records this layer's actual dtype. Replay uses the
            // captured broadcast buffers without executing this host exchange.
            if (input) tp.dpInputType[r] = input->dataType;
            tp.Barrier();
            full.dataType = tp.dpInputType[root];
            full.UpdateUnitSize();
            full.dataDevice = DataDevice::CUDA;
            full.dataDeviceIds = {tp.devices[r]};
            full.Resize({1, tp.dpRows[root], embed_dim});
            full.Allocate(false);
            if (input) {
                Q4Check(input->GetBytes() == full.GetBytes() &&
                    Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(full.cudaData, input->cudaData, full.GetBytes()),
                    "Qwen4 DP expert input copy failed.");
            }
            ThreadTpBroadcastFromRank(full, root);
        }
        Data world;
        RunGpuMoE(targetMoePlans[layer], full, ragged ? world : output, true, nullptr, nullptr, {});
        if (ragged) {
            Data local;
            Qwen4BatchView(local, world, r ? tp.dpRows[0] : 0, tp.dpRows[r]);
            output.CopyFrom(local);
        }
    }

    std::vector<int> Qwen4ExpModel::ForwardDpRequests(const Data &ids, const std::vector<Data*> &masks,
            const std::vector<Data*> &positions, const std::vector<int> &lengths,
            const std::vector<DpCache*> &caches, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &last, std::vector<std::vector<float>*> *logits) {
        auto &tp = *threadTpState;
        std::lock_guard<std::mutex> lock(tp.forwardMutex);
        PrepareThreadTp();
        Q4Check(ids.dataDevice == CPU && ids.dataType == FLOAT32 && ids.cpuData,
                        "Qwen4 DP2 expects packed CPU token ids.");
        std::vector<int> result(lengths.size(), -1);
        std::vector<int> queues[2];
        std::vector<int> offsets(lengths.size());
        std::vector<int> proposals(lengths.size(), 0);
        int load[2] = {};
        for (const auto &entry : tp.dpOwners) ++load[entry.second];
        int offset = 0;
        for (size_t i = 0; i < lengths.size(); ++i) {
            const auto *key = &caches.at(i)->front().first;
            auto owner = tp.dpOwners.find(key);
            if (owner == tp.dpOwners.end()) {
                int rank = load[0] == load[1] ? tp.nextDpOwner : (load[0] < load[1] ? 0 : 1);
                ++load[rank];
                tp.nextDpOwner = 1 - rank;
                owner = tp.dpOwners.emplace(key, rank).first;
            }
            offsets[i] = offset;
            offset += lengths[i];
            if (tp.hasDFlash && lengths[i] == 1) {
                auto &model = *tp.ranks[owner->second];
                const auto state = model.requestStates.find(key);
                if (state != model.requestStates.end() && state->second.mtpState) {
                    auto &mtp = *state->second.mtpState;
                    if (!mtp.pendingOutputTokens.empty()) {
                        result[i] = mtp.pendingOutputTokens.front();
                        mtp.pendingOutputTokens.pop_front();
                        continue;
                    }
                    if (!state->second.mtpDisabled && model.MtpSupportsGenerationConfig(configs[i]))
                        proposals[i] = int(mtp.proposals.size());
                }
            }
            queues[owner->second].push_back((int)i);
        }
        auto runBatch = [&](int r, size_t first, size_t count) {
            auto &model = *tp.ranks[r];
            std::vector<BatchedRequest> local(count);
            std::vector<BatchedRequest*> batch;
            batch.reserve(count);
            for (size_t row = 0; row < count; ++row) {
                const int i = queues[r][first + row];
                auto &req = local[row];
                req.cache = caches[i];
                req.state = &model.requestStates.at(&req.cache->front().first);
                req.config = &configs[i];
                req.resultIndex = i;
                req.verify = proposals[i] > 0;
                req.input.CopyFrom(Data(FLOAT32, {1, 1},
                    std::vector<float>{reinterpret_cast<const float*>(ids.cpuData)[offsets[i]]}));
                req.position.CopyFrom(*positions[i]);
                if (masks[i]) req.mask.CopyFrom(*masks[i]);
                if (i < int(last.units.size())) req.lastTokens.units.push_back(last.units[i]);
                if (logits && i < int(logits->size())) req.logits.push_back((*logits)[i]);
                batch.push_back(&req);
            }
            model.ForwardMtpBatch(batch);
            for (const auto &req : local) result[req.resultIndex] = req.output.at(0);
        };
        size_t next[2] = {};
        while (next[0] < queues[0].size() || next[1] < queues[1].size()) {
            size_t verifyCount[2] = {};
            for (int r = 0; r < 2; ++r) {
                while (next[r] + verifyCount[r] < queues[r].size()) {
                    const int i = queues[r][next[r] + verifyCount[r]];
                    if (proposals[i] == 0 ||
                        proposals[i] != proposals[queues[r][next[r]]]) break;
                    ++verifyCount[r];
                }
            }
            tp.dpVerifyWave = verifyCount[0] || verifyCount[1];
            if (tp.dpVerifyWave) {
                for (int r = 0; r < 2; ++r) {
                    int width = verifyCount[r] ? proposals[queues[r][next[r]]] : 0;
                    auto &model = *tp.ranks[r];
                    if (const float minP = model.DraftMinProbability(); minP > 0.f && verifyCount[r]) {
                        auto stateAt = [&](size_t j) -> MtpRuntimeState& {
                            const int i = queues[r][next[r] + j];
                            return *model.requestStates.at(&caches[i]->front().first).mtpState;
                        };
                        for (size_t j = 0; j < verifyCount[r]; ++j)
                            width = model.ConfidentDrafts(stateAt(j), width, minP);
                        for (size_t j = 0; j < verifyCount[r]; ++j)
                            stateAt(j).proposals.resize(width);
                    }
                    tp.dpRows[r] = int(verifyCount[r]) * (1 + width);
                }
                tp.RunRanks([&](int r) {
                    if (verifyCount[r]) runBatch(r, next[r], verifyCount[r]);
                    else tp.ranks[r]->RunDpPeerExperts();
                });
                next[0] += verifyCount[0];
                next[1] += verifyCount[1];
                continue;
            }
            // Verification above consumes every queue head that has proposals.
            // Ordinary decode batches equal numbers of continuations on both ranks.
            size_t pairs = 0;
            while (!tp.hasDFlash && next[0] + pairs < queues[0].size() && next[1] + pairs < queues[1].size()) {
                bool decode = true;
                for (int r = 0; r < 2; ++r) {
                    const int i = queues[r][next[r] + pairs];
                    decode &= lengths[i] == 1 && tp.ranks[r]->requestStates.count(&caches[i]->front().first) != 0;
                }
                if (!decode) break;
                ++pairs;
            }
            if (pairs > 1) {
                tp.dpRows[0] = tp.dpRows[1] = int(pairs);
                tp.RunRanks([&](int r) {
                    runBatch(r, next[r], pairs);
                });
                next[0] += pairs;
                next[1] += pairs;
                continue;
            }
            int slot[2] = {-1, -1};
            for (int r = 0; r < 2; ++r)
                if (next[r] < queues[r].size()) slot[r] = queues[r][next[r]];
            // The existing pairwise collectives require equal row counts. Unequal
            // chunks run separately without padding requests or migrating their KV.
            if (slot[0] >= 0 && slot[1] >= 0 && lengths[slot[0]] != lengths[slot[1]]) slot[1] = -1;
            for (int r = 0; r < 2; ++r) {
                tp.dpRows[r] = slot[r] >= 0 ? lengths[slot[r]] : 0;
                if (slot[r] >= 0) ++next[r];
            }
            tp.RunRanks([&](int r) {
                auto &model = *tp.ranks[r];
                const int i = slot[r];
                if (i < 0) {
                    model.RunDpPeerExperts();
                    return;
                }
                const float *first = reinterpret_cast<const float*>(ids.cpuData) + offsets[i];
                std::vector<float> values(first, first + lengths[i]);
                Data localIds(FLOAT32, {1, lengths[i]}, values);
                Data mask, pos;
                if (masks.at(i)) mask.CopyFrom(*masks[i]);
                pos.CopyFrom(*positions.at(i));
                LastTokensManager history;
                if (i < (int)last.units.size()) history.units.push_back(last.units[i]);
                std::vector<std::vector<float>*> out{logits && i < (int)logits->size() ? (*logits)[i] : nullptr};
                if (tp.hasDFlash) {
                    result[i] = model.ForwardBatchInternal(1, localIds, mask, pos,
                        *caches.at(i), configs.at(i), history, &out).at(0);
                } else {
                    std::vector<int> host(values.begin(), values.end());
                    result[i] = model.ForwardTarget(1, localIds, mask, pos, *caches.at(i), configs.at(i), history,
                        &out, nullptr, nullptr, nullptr, nullptr, false, false, false, &host).at(0);
                }
            });
        }
        return result;
    }

    void Qwen4ExpModel::VerifyNativeMtpLogits(const std::vector<ForwardWorkspace*> &lanes, Data &logits,
                                              const std::function<void()> &submitted) {
        const int batch = int(lanes.size()), rows = lanes.front()->inputIds.dims[1], drafts = rows - 1;
        const int vocab = logits.dims.back(), device = Q4CudaGetDevice();
        Q4Check(drafts > 0 && logits.Count(0) == size_t(batch) * rows * vocab,
                        "Qwen4 native MTP target rows are out of sync.");
        std::vector<Q4MtpProposalView> views;
        std::vector<float> temperatures, topPs;
        std::vector<int> topKs;
        for (auto *f : lanes) {
            auto &q = *f->requestState->mtpState;
            Q4Check(f->hostInputTokens && q.MatchesSampledPrefix(*f->hostInputTokens, drafts, vocab),
                "Qwen4 native MTP verification requires the distribution and IDs of the actual draft.");
            for (Data *data : {&q.proposalLogits, &q.proposalLogsumexp, &q.sampledTokenIds})
                data->ToDevice(CUDA, std::vector<int>{device});
            views.push_back(f->ProposalView());
            temperatures.insert(temperatures.end(), rows, std::max(f->generationConfig.temperature, 1.0e-6f));
            topKs.insert(topKs.end(), rows, f->generationConfig.top_k);
            topPs.insert(topPs.end(), rows, f->generationConfig.top_p);
        }
        auto &first = *lanes.front();
        auto &slot = first.mtpVerifierSlot ? *first.mtpVerifierSlot : first.requestState->mtpState->verificationSampler;
        auto verifier = std::move(slot);
        if (!verifier) {
            // The first plan serves the packed batch. Other lanes only
            // verify their own rows when a batch splits or drains.
            const bool packed = servingCache && !servingCache->nativeMtpVerifiers.empty() &&
                &slot == &servingCache->nativeMtpVerifiers.front();
            const int capacity = (engineOptions.mtp + 1) * (packed ? std::max(1, maxBatch) : 1);
            const bool dynamicHybrid = executionMode == ExecutionMode::Hybrid && !threadTpState &&
                !kvMemConfig.enabled && engineOptions.minP != 0 && GetBackendOptions().cudaGraph;
            verifier.reset(Q4CudaMtpCreateVerifier(capacity, dynamicHybrid), Q4CudaMtpDestroyVerifier);
        }
        Q4Check(Q4CudaMtpVerifierEnqueue(verifier.get(), static_cast<float*>(logits.cudaData),
            views.data(), temperatures.data(), topKs.data(), topPs.data(), batch, drafts, vocab, GetBackendOptions().cudaGraph),
            "Qwen4 native MTP sampling submission failed.");
        if (submitted) submitted();
        std::vector<int> ids(size_t(batch) * rows), accepted(batch);
        Q4Check(Q4CudaMtpVerifierResolve(verifier.get(), ids.data(), accepted.data()),
                        "Qwen4 native MTP rejection sampling failed.");
        slot = std::move(verifier);
        for (int i = 0; i < batch; ++i) {
            Q4Check(accepted[i] >= 0 && accepted[i] <= drafts, "Invalid MTP acceptance length.");
            auto &f = *lanes[i];
            f.allVerificationTokens->assign(ids.begin() + i * rows, ids.begin() + (i + 1) * rows);
            f.verificationAccepted->assign(drafts, 0);
            std::fill_n(f.verificationAccepted->begin(), accepted[i], 1);
        }
    }

} // namespace q4core
