#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "qwen4_exp_batch_state.h"

namespace q4core {
// Single-device decode I/O owned by BatchGraph. The caller retains its
// request state and the ordinary embedding/sampler remain valid fallbacks.

struct Qwen4ExpModel::BatchGraph::DecodeEmbedding {
    struct DeviceProposalRow {
        const void *tokensCuda = nullptr;
        int32_t anchor = 0;
        int startRow = 0;
        int slots = 0;
    };
    Data *weight = nullptr;
    std::vector<int32_t> tokens;
    std::vector<DeviceProposalRow> deviceProposalRows;

    bool Prepare(Qwen4ExpModel &model, const std::vector<ForwardState*> &frames) {
        const bool staged = frames.size() == 1 && !frames.front()->work->verificationCapture &&
            GraphPolicy::StagedDecode(model);
        const bool localHybrid = staged || Qwen4ResidentExperts::Get(&model) || (BatchGraph::LocalHybridTarget(model) &&
            std::all_of(frames.begin(), frames.end(), [](auto *frame) { return frame->work->verificationCapture != nullptr; }));
        if (frames.empty() || (!localHybrid && model.executionMode != ExecutionMode::Gpu) ||
            model.threadTpState || GetKVCacheInCPU() ||
            !GetBackendOptions().cudaGraph || !model.HasDeviceEmbedding() ||
            Qwen4TensorDumpDirectory()) return false;
        const bool nativeMtp = model.UsesNativeMtpServingGraphs();
        const bool verify = model.dflash || (model.threadTpOwner && model.threadTpOwner->hasDFlash) || nativeMtp;
        for (auto *frame : frames) {
            const auto &f = *frame->work;
            if (f.prefill || f.precomputedEmbedding || !f.hostInputTokens ||
                f.inputIds.dims.size() != 2 || f.inputIds.dims[0] != 1 || f.inputIds.dims[1] < 1 ||
                f.hostInputTokens->size() != size_t(f.inputIds.dims[1])) return false;
            // Both verifiers supply the anchor followed by proposals in target row order.
            if (f.verificationCapture) {
                if (!verify) return false;
                // Preserve the existing KVMem path for ordered verification.
                if (model.kvMemConfig.enabled && (!nativeMtp || Qwen4NeedsOrderedDecode(f.generationConfig))) return false;
            } else if (f.inputIds.dims[1] != 1) return false;
        }
        ApplyDeviceMap(model.deviceMap, 1, model.block_cnt);
        const int device = Q4CudaGetDevice();
        auto &table = model.weight[model.languagePrefix + "embed_tokens.weight"];
        if (!RequestBatchState::CanCaptureEmbedding(table, device) ||
            table.dims.size() != 2 || table.dims[1] != model.embed_dim) return false;
        if (table.dataType == DATA_GGUF_FORMAT) {
            if (model.hcCount < 1 || table.dims[1] % ggml_blck_size((ggml_type)table.ggmlType)) return false;
            int available = 65535 / model.hcCount;
            for (auto *frame : frames)
                if ((available -= frame->work->inputIds.dims[1]) < 0) return false;
        } else if (!qwen4::DenseOn(table, {device})) return false;
        const std::string local = "cuda:" + std::to_string(device);
        auto localPlacement = [&](const auto &entry) { return entry.first == "cuda" || entry.first == local; };
        if (model.deviceMap.empty() || !std::all_of(model.deviceMap.begin(), model.deviceMap.end(), localPlacement) ||
            (!localHybrid && !std::all_of(model.moeDeviceMap.begin(), model.moeDeviceMap.end(), localPlacement)) ||
            model.targetMoePlans.size() != size_t(model.block_cnt) ||
            (!localHybrid && !std::all_of(model.targetMoePlans.begin(), model.targetMoePlans.end(),
                [](const auto &plan) { return plan.backend == ExecutionMode::Gpu; }))) return false;
        for (auto *frame : frames) {
            auto &f = *frame->work;
            RequestState *reqState = f.requestState;
            if (!reqState && !f.pastKeyValues.empty()) {
                std::lock_guard<std::mutex> guard(model.stateMutex);
                auto it = model.requestStates.find(&f.pastKeyValues[0].first);
                if (it != model.requestStates.end()) reqState = &it->second;
            }
            const int rowStart = int(tokens.size());
            if (reqState && reqState->activeDeviceProposalTokens && f.inputIds.dims[1] > 1) {
                deviceProposalRows.push_back({
                    reqState->activeDeviceProposalTokens,
                    reqState->activeDeviceProposalAnchor,
                    rowStart,
                    f.inputIds.dims[1] - 1
                });
            }
            tokens.insert(tokens.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
            auto &view = f.hiddenBuffers[0];
            view.FreeSpace();
            view.dataDevice = CUDA;
            view.dataDeviceIds = {device};
            view.dataType = FLOAT32;
            view.UpdateUnitSize();
            view.Resize({1, f.inputIds.dims[1], model.hcCount * model.embed_dim});
            f.packedEmbeddingReady = true;
        }
        weight = &table;
        return true;
    }

    void Stage(BatchGraph *graph, Data &hidden, int groups, int tpRank = -1, bool allowPeerBcast = false) {
        if (!weight) return;
        if (graph) {
            if (!deviceProposalRows.empty()) {
                if (deviceProposalRows.size() == 1 && deviceProposalRows[0].startRow == 0 &&
                    int(tokens.size()) == deviceProposalRows[0].slots + 1) {
                    const auto &row = deviceProposalRows[0];
                    if (allowPeerBcast && row.slots >= 1 && row.slots <= 7) {
                        void *savedEv = qwen4DeferredAsyncProposalEvent;
                        if (tpRank == 0) {
                            Qwen4WaitDeferredAsyncProposalEvent();
                        } else {
                            qwen4DeferredAsyncProposalEvent = nullptr;
                        }
                        if (qwen4::TrySyncPeerProposals(
                                graph->device, tpRank, row.anchor, row.tokensCuda,
                                graph->tokenUpload.storage.cudaData, row.slots)) {
                            return;
                        }
                        if (tpRank != 0) qwen4DeferredAsyncProposalEvent = savedEv;
                    }
                    graph->tokenUpload.Upload(graph->tokenUpload.storage, &row.anchor, sizeof(int32_t));
                    Qwen4WaitDeferredAsyncProposalEvent();
                    Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        static_cast<int32_t *>(graph->tokenUpload.storage.cudaData) + 1,
                        row.tokensCuda, size_t(row.slots) * sizeof(int32_t)),
                        "Qwen async proposal token upload failed");
                } else {
                    graph->tokenUpload.Upload(graph->tokenUpload.storage, tokens.data(), tokens.size() * sizeof(int32_t));
                    Qwen4WaitDeferredAsyncProposalEvent();
                    auto *dstBase = static_cast<int32_t *>(graph->tokenUpload.storage.cudaData);
                    std::vector<void *> dsts;
                    std::vector<const void *> srcs;
                    std::vector<size_t> bytes;
                    dsts.reserve(deviceProposalRows.size());
                    srcs.reserve(deviceProposalRows.size());
                    bytes.reserve(deviceProposalRows.size());
                    for (const auto &row : deviceProposalRows) {
                        dsts.push_back(dstBase + row.startRow + 1);
                        srcs.push_back(row.tokensCuda);
                        bytes.push_back(size_t(row.slots) * sizeof(int32_t));
                    }
                    Q4Check(Q4CudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                        dsts.data(), srcs.data(), bytes.data(), int(dsts.size())),
                        "Qwen batched async proposal token upload failed");
                }
                return;
            }
            graph->tokenUpload.Upload(graph->tokenUpload.storage, tokens.data(), tokens.size()*sizeof(int32_t));
            return;
        }
        if (!deviceProposalRows.empty()) {
            Qwen4WaitDeferredAsyncProposalEvent();
            Q4CudaSyncCurrentThreadStream();
            for (const auto &row : deviceProposalRows) {
                if (row.startRow + row.slots + 1 <= int(tokens.size())) {
                    tokens[row.startRow] = row.anchor;
                    Q4CudaCopyFromDeviceToHost(tokens.data() + row.startRow + 1,
                        const_cast<void *>(row.tokensCuda), size_t(row.slots) * sizeof(int32_t));
                }
            }
        }
        const int rows = int(tokens.size()), dim = weight->dims[1];
        Data ids(FLOAT32, {1, rows}, std::vector<float>(tokens.begin(), tokens.end())), embedding;
        Embedding(ids, *weight, embedding);
        if (embedding.dataType != FLOAT32) ToDataType(embedding, FLOAT32);
        embedding.Reshape({1, rows, 1, dim});
        Repeat(embedding, 2, groups, hidden);
        hidden.Reshape({1, rows, groups * dim});
        weight = nullptr;
    }
};

namespace {
    // A pending DFlash block may be wider than this verification. Both local
    // and sharded sampling must consume exactly the same prefix of tokens and q.
    bool Qwen4ReadDraftPrefix(const DFlashDeviceProposalView &view, int count, int topK,
                              QwenDFlashSession &session, const std::vector<int> *input, bool poll) {
        if (!view.hostTokens || !view.hostIds || !view.hostProbs || view.slots < count ||
            count <= 0 || topK <= 0 || view.topK != topK || !input || int(input->size()) != count + 1)
            return false;
        if (view.readyEvent) {
            if (poll) {
                for (int i = 0; !Q4CudaEventComplete(view.readyEvent); ++i) {
                    if (i > 2000000) { Q4CudaEventSynchronize(view.readyEvent); break; }
#if defined(__x86_64__) || defined(_M_X64)
                    for (int p = 0; p < 32; ++p) _mm_pause();
#endif
                }
            } else {
                Q4CudaEventSynchronize(view.readyEvent);
            }
        }
        auto &q = session.proposal;
        q.proposalTokens.assign(view.hostTokens, view.hostTokens + count);
        q.proposalCandidateIds.assign(view.hostIds, view.hostIds + size_t(count) * topK);
        q.proposalCandidateProbs.assign(view.hostProbs, view.hostProbs + size_t(count) * topK);
        // The batch owns the host rows. The anchor at offset zero stays intact.
        std::copy_n(view.hostTokens, count, const_cast<std::vector<int> &>(*input).begin() + 1);
        return true;
    }

}

std::vector<std::vector<int>> Qwen4ExpModel::ForwardTargetBatch(
        const std::vector<ForwardState*> &frames, const std::function<void()> &publishKv) {
    Q4Check(!frames.empty(), "Qwen4 target batch is empty.");
    std::vector<Data*> initial;
    std::vector<int> starts;
    int rows = 0;
    Data hidden[2], carriedInput, carriedInjection, finalHidden, logits;
    bool packedEmbedding = false;
    const auto *resident = Qwen4ResidentExperts::Get(this);
    const auto targetMode = resident ? ExecutionMode::Gpu : executionMode;
    // A mixed batch can follow a previously all-resident single request.
    if (targetMode == ExecutionMode::Hybrid && CanUseResidentExperts())
        Q4CudaRestoreHybridExperts(weights, block_cnt);
    BatchGraph::DecodeEmbedding decodeEmbedding;
    const bool dpVerify = attentionDpRank >= 0 && dflash && frames.front()->work->verificationCapture;
    packedEmbedding = decodeEmbedding.Prepare(*this, frames);
    // The GPU can stage native proposals exactly as DFlash does. The host
    // needs the IDs only for rollback and checking the sampled prefix.
    auto resolveMtpInput = [&] {
        auto &f = *frames.front()->work;
        auto *r = f.pendingMtpInput;
        if (!r) return;
        auto &p = threadTpOwner->pendingDraft;
        // Each rank's stream already waits for checkpoint restoration.
        // The CPU can start disk PLE as soon as the ID readback completes.
        Q4CudaEventSynchronize(p.idsReady);
        p.Publish(threadTpRank);
        r->PublishProposalPrefix(eosToken, threadTpRank == 0);
        r->state->activeDeviceProposalTokens = nullptr;
        f.pendingMtpInput = nullptr;
        decodeEmbedding.deviceProposalRows.clear();
        decodeEmbedding.tokens.assign(r->tokens.begin(), r->tokens.end());
    };
    if (frames.front()->work->pendingMtpInput &&
        !ThreadTpAllTrue(packedEmbedding && (threadTpRank != 0 || pleDiskReader ||
            (pinnedPleCtx && int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim)))) resolveMtpInput();
    // Keep one contiguous CUDA residual from token lookup through graph staging.
    // Individual frames still own KV reservation, PLE history and prefix state.
    if (!packedEmbedding && frames.size() > 1 && targetMode == ExecutionMode::Gpu && HasDeviceEmbedding() &&
        !Qwen4TensorDumpDirectory() && Qwen4CudaOnlyDeviceMap(deviceMap) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            const auto &f = *frame->work;
            return !f.prefill && !f.precomputedEmbedding && !f.verificationCapture &&
                f.hostInputTokens && f.hostInputTokens->size() == 1 && f.inputIds.dims[1] == 1;
        })) {
        ApplyDeviceMap(deviceMap, 1, block_cnt);
        auto &w = weight[languagePrefix + "embed_tokens.weight"];
        if (w.dataDevice == CUDA && !w.lockInCPU && !w.multiDeviceData &&
            w.dataDeviceIds == std::vector<int>{Q4CudaGetDevice()} && w.dataType == BFLOAT16) {
            std::vector<float> tokens;
            for (auto *frame : frames) tokens.push_back(frame->work->hostInputTokens->front());
            Data ids(FLOAT32, {1, int(tokens.size())}, tokens), embedding;
            Embedding(ids, w, embedding);
            embedding.Reshape({1, int(tokens.size()), 1, embed_dim});
            Repeat(embedding, 2, hcCount, hidden[0]);
            hidden[0].Reshape({1, int(tokens.size()), hcCount * embed_dim});
            for (size_t i = 0; i < frames.size(); ++i) {
                Qwen4BatchView(frames[i]->work->hiddenBuffers[0], hidden[0], i, 1);
                frames[i]->work->packedEmbeddingReady = true;
            }
            packedEmbedding = true;
        }
    }
    bool allVerifying = true;
    Qwen4PagedAppendBatch pages;
    for (auto *frame : frames) {
        PrepareForward(*frame->work, &pages);
        auto &f = *frame->work;
        Q4Check(f.firstLayer == 0 && f.endLayer == block_cnt && !f.prefill,
            "Qwen4 target batch requires complete request segments.");
        allVerifying = allVerifying && f.allVerificationTokens != nullptr;
        starts.push_back(rows); rows += f.inputIds.dims[1];
        initial.push_back(f.hiddenStates);
    }
    CommitServingPages(pages);
    if (!packedEmbedding) Qwen4BatchPack(initial, hidden[0]);
    HybridMoeDecodeGroup expertSteps;
    const bool independentDecode = rows == int(frames.size()) &&
        std::all_of(frames.begin(), frames.end(), [](auto *frame) {
            return frame->work->inputIds.dims[1] == 1 && !frame->work->verificationCapture;
        });
    BatchGraph *lastGraph = nullptr;
    const bool nativeMtp = UsesNativeMtpServingGraphs();
    const int uniformVerifyRows = frames.front()->work->inputIds.dims[1];
    const bool verifyShape = uniformVerifyRows >= 2 && qwen4MtpDecodeEquivalentTarget &&
        uniformVerifyRows <= (nativeMtp ? 9 : 8);
    // TP with host embeddings and single-device Exchange can both stage the
    // residual before replay and bind request state independently of the graph.
    const bool stagedTpVerify = verifyShape && threadTpRank >= 0 && attentionDpRank < 0 &&
        threadTpOwner && (threadTpOwner->hasDFlash || nativeMtp) && !decodeEmbedding.weight;
    const bool localHybridVerify = verifyShape && BatchGraph::LocalHybridTarget(*this);
    const bool stagedDecode = independentDecode && rows == 1 && GraphPolicy::StagedDecode(*this);
    // Exchange also supports formats that cannot use the fused local MoE tail.
    const bool hybridVerify = localHybridVerify || (verifyShape && targetMode == ExecutionMode::Hybrid && dflash &&
        threadTpRank < 0 && attentionDpRank < 0 && deviceMap.size() == 1 && Qwen4HasExchangeExperts(weights));
    const bool tpHybridRankGraph = targetMode == ExecutionMode::Hybrid && threadTpRank >= 0 &&
        (hybridEpWorld > 1 || (verifyShape && BatchGraph::HostTpVerify(*this, rows)));
    bool useIndirectVerifyGraph = (independentDecode ||
        (verifyShape && (decodeEmbedding.weight || dpVerify || stagedTpVerify || hybridVerify))) &&
        (targetMode == ExecutionMode::Gpu || tpHybridRankGraph || hybridVerify || stagedDecode) &&
        !GetKVCacheInCPU() &&
        (dataType == FLOAT16 || (targetMode == ExecutionMode::Gpu && dataType == BFLOAT16)) &&
        linearConvKernel == 4 && head_k_dim == 128 && head_v_dim == 128 &&
        frames.size() <= 65535 && Qwen4CudaOnlyDeviceMap(deviceMap);
    bool shortQsa = useIndirectVerifyGraph && GraphPolicy::ShortQsa(*this, frames.size(), uniformVerifyRows);
    for (size_t i = 0; useIndirectVerifyGraph && i < frames.size(); ++i) {
        const auto &f = *frames[i]->work;
        shortQsa &= qwen4::QsaFitsIndexBudget(f.qsaPreviousLength, uniformVerifyRows, indexerBudget);
        if (f.inputIds.dims[1] != uniformVerifyRows || !f.qsaDeviceCompatibleMask ||
            f.pastKeyValues.size() < size_t(block_cnt) ||
            (!independentDecode && (!f.verificationCapture || !f.verificationCapture->runtimeCheckpoint))) {
            useIndirectVerifyGraph = false;
        }
    }
    RequestBatchState::Key graphKey;
    if (useIndirectVerifyGraph && RequestBatchState::UseIndirectQsa(*this, frames)) {
        graphKey = RequestBatchState::IndirectKey(frames.size(), uniformVerifyRows);
    } else {
        for (auto *frame : frames) {
            graphKey.push_back(uint64_t(uintptr_t(frame->work->requestState)));
            graphKey.push_back(frame->work->inputIds.dims[1]);
        }
    }
    const bool dpWave = dpVerify && attentionDpExpertGroup->dpVerifyWave;
    if (dpWave) {
        // Peer row count determines both the collective and its payload.
        graphKey.push_back(0);
        graphKey.push_back(attentionDpExpertGroup->dpRows[1 - attentionDpRank]);
    }
    // A pipeline counts as one verification only if every stage replays.
    bool allStagesReplayed = true, capturedStage = false;
    Qwen4MtpGdnModeGuard mtpMode(true, independentDecode);
    GgufVerifyScope ggufVerification(allVerifying && frames.size() > 1);
    // Captured pointers never migrate between devices. Each PP stage owns its
    // input/output and cache capture; only the residual crosses stage boundaries.
    std::vector<std::unique_ptr<Data>> stageInputs;
    for (int firstLayer = 0; firstLayer < block_cnt;) {
        const auto placement = SelectDeviceFromMap(deviceMap, firstLayer + 1, block_cnt);
        int endLayer = firstLayer + 1;
        while (endLayer < block_cnt &&
            SelectDeviceFromMap(deviceMap, endLayer + 1, block_cnt) == placement) ++endLayer;
        ApplyDeviceMap(deviceMap, firstLayer + 1, block_cnt);
        Data *stageInput = &hidden[0];
        // Executor placement and CUDA's current device are separate state.
        const bool cudaStage = placement.empty() ? (decodeEmbedding.weight || hidden[0].dataDevice == CUDA)
            : placement == "cuda" || placement.rfind("cuda:", 0) == 0;
        const int stageDevice = placement.rfind("cuda:", 0) == 0
            ? std::stoi(placement.substr(5)) : Q4CudaGetDevice();
        if (!decodeEmbedding.weight && cudaStage && (hidden[0].dataDevice != CUDA ||
            hidden[0].dataDeviceIds != std::vector<int>{stageDevice})) {
            if (hidden[0].dataDevice == CUDA && !hidden[0].dataDeviceIds.empty()) {
                Q4CudaSetDevice(hidden[0].dataDeviceIds.front());
                Q4CudaSyncCurrentThreadStream();
            }
            // Graph outputs are borrowed views. Give the peer transfer owned
            // storage without moving or invalidating the preceding graph.
            stageInputs.emplace_back(new Data);
            stageInput = stageInputs.back().get();
            stageInput->CopyFrom(hidden[0]);
            stageInput->ToDevice(CUDA, std::vector<int>{stageDevice});
        }
        if (cudaStage) Q4CudaSetDevice(stageDevice);
        std::vector<Data> parts(frames.size());
        initial.clear();
        if (decodeEmbedding.weight) {
            for (auto *frame : frames) initial.push_back(frame->work->hiddenStates);
        } else
        for (size_t i = 0; i < frames.size(); ++i) {
            Qwen4BatchView(parts[i], *stageInput, starts[i], frames[i]->work->inputIds.dims[1]);
            initial.push_back(&parts[i]);
        }
        const bool stageIndirectVerify = useIndirectVerifyGraph && firstLayer == 0 && endLayer == block_cnt;
        auto materializeRecurrent = [&](ForwardWorkspace &f) {
            auto *checkpoint = f.verificationCapture ? f.verificationCapture->runtimeCheckpoint : nullptr;
            if (checkpoint && checkpoint->deferredRecurrentStorage) {
                FlushDeferredLinearCommit(*f.requestState, f.pastKeyValues);
                EnsureTargetRecurrentStorage(f.pastKeyValues, *checkpoint);
            }
        };
        if (!stageIndirectVerify)
            for (auto *frame : frames) materializeRecurrent(*frame->work);
        const size_t tieredWidths = stageIndirectVerify && kvMemConfig.enabled && nativeMtp
            ? servingCache->verifyLookahead + 1 : 0;
        auto &ownedGraph = frames.front()->work->requestState->batchState->Select(
            -1 - firstLayer, graphKey, maxBatch, servingCache.get(), shortQsa, tieredWidths);
        BatchGraph *graph = PrepareBatchGraph(ownedGraph, frames, {}, initial, firstLayer, endLayer, stageInput,
                decodeEmbedding.weight != nullptr, stageIndirectVerify)
            ? ownedGraph.get() : nullptr;
        if (dpWave && !AgreeGraph(graph != nullptr)) graph = nullptr;
        if (threadTpRank >= 0) {
            // Whole and segmented graphs issue different TP collectives. If a
            // peer cannot use the same mode, all ranks take the eager path.
            if (!ThreadTpAllTrue(graph && decodeEmbedding.weight) &&
                !ThreadTpAllTrue(graph && !decodeEmbedding.weight)) graph = nullptr;
            if (graph && !ThreadTpAllTrue(!graph->changed) && !graph->changed) graph->Reset();
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            auto &f = *frames[i]->work;
            const bool graphWillConsumeDeferred = graph && graph->indirectVerify && !independentDecode &&
                i < graph->requests.size() && graph->requests[i]->attention.verification.usedDeferredLinearCommit;
            if (!graphWillConsumeDeferred) materializeRecurrent(f);
            if (!graphWillConsumeDeferred && f.requestState && f.requestState->deferredLinearCommitted > 0) {
                FlushDeferredLinearCommit(*f.requestState, f.pastKeyValues);
            }
        }
        if (frames.front()->work->pendingMtpInput &&
            !ThreadTpAllTrue(graph && graph->indirectVerify && !pleDiskReader)) resolveMtpInput();
        if (!graph) {
            decodeEmbedding.Stage(graph, hidden[0], hcCount);
            Qwen4WaitDeferredAsyncProposalEvent();
        }
        bool independentPinnedPle = false;
        DiskEmbeddingRowReader::Ticket pendingDiskPleTicket;
        bool hasPendingDiskPle = false;
        float pendingDiskPleTable[256];
        size_t pendingDiskPleBytes = 0;
        auto finishPendingDiskPle = [&](bool runDecode) {
            if (!hasPendingDiskPle) return;
            const auto &raw = pendingDiskPleTicket.values.get();
            Q4Check(raw.size() == pendingDiskPleBytes, "Qwen packed disk PLE size mismatch");
            std::memcpy(graph->rawPle.host, raw.data(), pendingDiskPleBytes);
            graph->rawPle.Submit(graph->rawPle.storage, pendingDiskPleBytes);
            if (runDecode) {
                Q4Check(Q4CudaDecodeFp8Lookup(
                    static_cast<uint8_t *>(graph->rawPle.storage.cudaData),
                    static_cast<float *>(graph->pleEmbeddings.cudaData),
                    int(pendingDiskPleBytes), pendingDiskPleTable),
                    "Qwen packed disk PLE FP8 decode failed");
            }
            hasPendingDiskPle = false;
        };
        if (graph && pleLayer >= firstLayer && pleLayer < endLayer &&
            independentDecode && threadTpRank <= 0) {
            graph->usePinnedPle = false;
            if (!frames.empty() && decodeEmbedding.weight && !pleDiskReader &&
                int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim &&
                EnsurePinnedPleContext(stageDevice)) {
                const int batch = int(frames.size());
                Q4Check(Qwen4PrepareDecodeGraphWorkspace(graph->pleEmbeddings, FLOAT32,
                    {1, batch, pleEmbedDim}, stageDevice), "Qwen pinned independent PLE staging failed");
                std::vector<int32_t> hists(size_t(batch) * 2);
                for (int b = 0; b < batch; ++b) {
                    auto &f = *frames[b]->work;
                    int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                    int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                    hists[size_t(b) * 2] = p1;
                    hists[size_t(b) * 2 + 1] = p2;
                    int tok = -1;
                    bool hasTok = false;
                    if (f.hostInputTokens && !f.hostInputTokens->empty()) {
                        tok = f.hostInputTokens->front();
                        hasTok = true;
                    } else if (f.inputIds.dataDevice == CPU && f.inputIds.cpuData &&
                               f.inputIds.dataType == FLOAT32 && !f.inputIds.dims.empty()) {
                        tok = int(reinterpret_cast<const float *>(f.inputIds.cpuData)[0]);
                        hasTok = true;
                    }
                    if (hasTok) {
                        f.requestState->processedTokens.push_back(tok);
                        AdvancePLEHistory(tok, eosToken, p1, p2);
                        f.requestState->previousToken1 = p1;
                        f.requestState->previousToken2 = p2;
                    }
                }
                graph->pleHistoryUpload.Upload(graph->pleHistoryUpload.storage, hists.data(), hists.size() * sizeof(int32_t));
                graph->usePinnedPle = true;
                independentPinnedPle = true;
            }
        }
        if (graph && pleLayer >= firstLayer && pleLayer < endLayer && !independentPinnedPle &&
            !(independentDecode && threadTpRank <= 0 && (graph->ConsumeSampledPLE(frames, eosToken) ||
                (decodeEmbedding.weight && graph->PrepareCurrentPle(*this, frames))))) {
            std::vector<float> pleRows;
            if (independentDecode && threadTpRank <= 0) pleRows.reserve(size_t(rows) * pleEmbedDim);
            bool batchPinnedPle = false;
            if (!independentDecode && threadTpRank <= 0) {
                    graph->usePinnedPle = false;
                bool canPinned = decodeEmbedding.weight &&
                    !pleDiskReader && int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim &&
                    EnsurePinnedPleContext(stageDevice);
                if (canPinned && frames.size() > 1) {
                    for (auto *frame : frames) {
                        const auto &f = *frame->work;
                        if (!f.hostInputTokens || int(f.hostInputTokens->size()) != f.inputIds.dims[1]) {
                            canPinned = false;
                            break;
                        }
                    }
                }
                if (canPinned) {
                    std::vector<int32_t> hists(frames.size() * 2);
                    for (size_t i = 0; i < frames.size(); ++i) {
                        auto &f = *frames[i]->work;
                        Data &embedding = graph->requests[i]->ple;
                        Q4Check(Qwen4PrepareDecodeGraphWorkspace(embedding, FLOAT32,
                            {1, f.inputIds.dims[1], ngramHeads * ngramHeadDim}, stageDevice),
                            "Qwen batch PLE staging allocation failed");
                        int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                        int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                        hists[2 * i] = p1;
                        hists[2 * i + 1] = p2;
                        if (f.requestState->activeDeviceProposalTokens) {
                            f.requestState->deferredPinnedPleAdvance = true;
                        } else if (f.hostInputTokens && int(f.hostInputTokens->size()) == f.inputIds.dims[1]) {
                            for (int tok : *f.hostInputTokens) AdvancePLEHistory(tok, eosToken, p1, p2);
                            f.requestState->previousToken1 = p1;
                            f.requestState->previousToken2 = p2;
                            f.requestState->processedTokens.insert(f.requestState->processedTokens.end(),
                                f.hostInputTokens->begin(), f.hostInputTokens->end());
                        }
                    }
                    if (frames.size() > 1 || graph->indirectVerify) {
                        Q4Check(Qwen4PrepareDecodeGraphWorkspace(
                            graph->pleEmbeddings, FLOAT32, {1, rows, pleEmbedDim}, stageDevice),
                            "Qwen batch PLE combined staging allocation failed");
                    }
                    graph->pleHistoryUpload.Upload(graph->pleHistoryUpload.storage,
                        hists.data(), hists.size() * sizeof(int32_t));
                    graph->usePinnedPle = true;
                    batchPinnedPle = true;
                }
            }
            graph->usePackedDiskPle = false;
            // Strict replay supplies decoded PLE rows and requires a single executable graph.
            if (!engineOptions.strict && !batchPinnedPle && !independentDecode && threadTpRank <= 0 &&
                pleDiskReader && !frames.empty() &&
                int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim) {
                const std::string pleEmbPrefix = languagePrefix + "layers." + std::to_string(pleLayer) +
                    ".ple.ple_embedding.ngram_embedding.";
                auto shardIt = weight.weight.find(pleEmbPrefix + "shard_0.weight");
                auto scaleIt = weight.weight.find(pleEmbPrefix + "weight_scale");
                bool canPackDiskPle = shardIt != weight.weight.end() && scaleIt != weight.weight.end() &&
                    shardIt->second.isDiskWeight && shardIt->second.dataType == DataType::FP8_E4M3 &&
                    pleNgramDiskWeight.isDiskWeight && pleNgramDiskWeight.dataType == DataType::FP8_E4M3 &&
                    scaleIt->second.cpuData != nullptr && size_t(rows) * size_t(pleEmbedDim) <= size_t(INT_MAX);
                for (size_t i = 0; i < frames.size() && canPackDiskPle; ++i) {
                    const auto &f = *frames[i]->work;
                    if (!f.hostInputTokens || int(f.hostInputTokens->size()) != f.inputIds.dims[1] ||
                        (frames.size() != 1 && f.plePrefetch.values.valid())) {
                        canPackDiskPle = false;
                    }
                }
                if (canPackDiskPle) {
                    if (scaleIt->second.dataDevice != DataDevice::CPU) scaleIt->second.ToDevice(DataDevice::CPU);
                    if (scaleIt->second.dataType != DataType::FLOAT32) ToDataType(scaleIt->second, DataType::FLOAT32);
                    const float pleScaleVal = *reinterpret_cast<const float *>(scaleIt->second.cpuData);
                    static const FP8E4M3ToFP32Manager fp8Decoder;
                    for (int t = 0; t < 256; ++t) pendingDiskPleTable[t] = fp8Decoder.dict[t] * pleScaleVal;
                    std::shared_ptr<MtpRuntimeState::DiskPlePrefetchBatch> matchedPrefetch;
                    if (!frames.empty() && frames[0]->work->requestState->mtpState &&
                        frames[0]->work->requestState->mtpState->plePrefetchBatch &&
                        frames[0]->work->requestState->mtpState->plePrefetchBatch->ticket.values.valid() &&
                        frames[0]->work->requestState->mtpState->plePrefetchBatch->requests == frames.size()) {
                        matchedPrefetch = frames[0]->work->requestState->mtpState->plePrefetchBatch;
                        for (size_t i = 0; i < frames.size(); ++i) {
                            const auto &f = *frames[i]->work;
                            const auto *mtp = f.requestState->mtpState.get();
                            const int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                            const int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                            if (!mtp || mtp->plePrefetchBatch != matchedPrefetch ||
                                mtp->plePrefetchSlot != i ||
                                mtp->plePrefetchP1 != p1 || mtp->plePrefetchP2 != p2 ||
                                mtp->plePrefetchTokens != *f.hostInputTokens) {
                                matchedPrefetch.reset();
                                break;
                            }
                        }
                    }
                    std::vector<int32_t> allDiskRows;
                    if (!matchedPrefetch) allDiskRows.reserve(size_t(rows) * ngramHeads);
                    for (auto *frame : frames) {
                        auto &f = *frame->work;
                        auto &state = *f.requestState;
                        if (state.mtpState) state.mtpState->plePrefetchBatch.reset();
                        int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                        int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                        for (int token : *f.hostInputTokens) {
                            if (matchedPrefetch) AdvancePLEHistory(token, eosToken, p1, p2);
                            else AppendPLEDiskRows(token, p1, p2, allDiskRows);
                        }
                        state.previousToken1 = p1;
                        state.previousToken2 = p2;
                        state.processedTokens.insert(state.processedTokens.end(),
                            f.hostInputTokens->begin(), f.hostInputTokens->end());
                    }
                    auto &prefetch = frames.front()->work->plePrefetch;
                    if (matchedPrefetch) {
                        pendingDiskPleTicket = std::move(matchedPrefetch->ticket);
                    } else if (frames.size() == 1 && prefetch.values.valid() && prefetch.rows == allDiskRows) {
                        pendingDiskPleTicket = std::move(prefetch);
                    } else {
                        pendingDiskPleTicket = pleDiskReader->ReadAsync(allDiskRows);
                    }
                    pendingDiskPleBytes = size_t(rows) * size_t(pleEmbedDim);
                    graph->rawPle.device = stageDevice;
                    graph->rawPle.ReserveHost(pendingDiskPleBytes);
                    Q4Check(
                        Qwen4PrepareDecodeGraphWorkspace(graph->rawPle.storage, INT8, {int(pendingDiskPleBytes)}, stageDevice) &&
                        Qwen4PrepareDecodeGraphWorkspace(graph->pleEmbeddings, FLOAT32, {1, rows, pleEmbedDim}, stageDevice),
                        "Qwen packed disk PLE workspace allocation failed");
                    graph->usePackedDiskPle = true;
                    hasPendingDiskPle = true;
                }
            }
            if (!batchPinnedPle && !hasPendingDiskPle) for (size_t i = 0; i < frames.size(); ++i) {
                auto &f = *frames[i]->work;
                if (threadTpRank > 0) {
                    if (f.requestState->activeDeviceProposalTokens) {
                        f.requestState->deferredPinnedPleAdvance = true;
                    } else {
                        auto &history = f.requestState->processedTokens;
                        history.insert(history.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
                    }
                    continue;
                }
                if (independentDecode) {
                    auto row = PLEEmbeddingRows(f.inputIds, *f.requestState, f.hostInputTokens, &f.plePrefetch);
                    pleRows.insert(pleRows.end(), row.begin(), row.end());
                    continue;
                }
                Data &embedding = graph->requests[i]->ple;
                Q4Check(Qwen4PrepareDecodeGraphWorkspace(embedding, FLOAT32,
                    {1, f.inputIds.dims[1], ngramHeads * ngramHeadDim}, stageDevice),
                    "Qwen batch PLE staging allocation failed");
                bool stagedPle = false;
                if (!stagedPle && frames.size() == 1 && !pleDiskReader && f.hostInputTokens &&
                    int(f.hostInputTokens->size()) == f.inputIds.dims[1] &&
                    int64_t(ngramHeads) * ngramHeadDim == pleEmbedDim) {
                    std::vector<std::array<int, 3>> keys;
                    keys.reserve(f.hostInputTokens->size());
                    int p1 = f.requestState->previousToken1 < 0 ? eosToken : f.requestState->previousToken1;
                    int p2 = f.requestState->previousToken2 < 0 ? eosToken : f.requestState->previousToken2;
                    for (int tok : *f.hostInputTokens) {
                        keys.push_back({tok, p1, p2});
                        AdvancePLEHistory(tok, eosToken, p1, p2);
                    }
                    stagedPle = StagePackedPLE(keys, graph->rawPle, embedding,
                        {1, int(keys.size()), pleEmbedDim}, stageDevice, false);
                    if (stagedPle) {
                        f.requestState->previousToken1 = p1;
                        f.requestState->previousToken2 = p2;
                        f.requestState->processedTokens.insert(f.requestState->processedTokens.end(),
                            f.hostInputTokens->begin(), f.hostInputTokens->end());
                    }
                }
                if (!stagedPle) {
                    PreparePLEEmbedding(*initial[i], f.inputIds, *f.requestState, embedding,
                        f.hostInputTokens, &f.plePrefetch);
                }
            }
            if (!pleRows.empty()) {
                auto &embedding = graph->pleEmbeddings;
                Q4Check(pleRows.size() == size_t(rows) * pleEmbedDim &&
                    Qwen4PrepareDecodeGraphWorkspace(embedding, FLOAT32, {1, rows, pleEmbedDim}, stageDevice),
                    "Qwen batch PLE embedding shape mismatch.");
                graph->pleUpload.device = stageDevice;
                graph->pleUpload.Upload(embedding, pleRows.data(), embedding.GetBytes());
            }
        }
        if (graph && pleLayer >= firstLayer && pleLayer < endLayer) {
            // Only rank zero reads PLE. Finish disk I/O before any peer can
            // submit collectives and invalidate the same graph on all ranks.
            if (threadTpRank >= 0) finishPendingDiskPle(true);
            const bool sameLayout = graph->usePinnedPle == graph->capturedPinnedPle &&
                                    graph->usePackedDiskPle == graph->capturedPackedDiskPle;
            if (!ThreadTpAllTrue(sameLayout) && !graph->changed) graph->Reset();
            graph->capturedPinnedPle = graph->usePinnedPle;
            graph->capturedPackedDiskPle = graph->usePackedDiskPle;
        }
        if (dpWave && graph) BindDpGraphPair(*graph);
        lastGraph = graph;
        if (!graph && stageInput != &hidden[0]) {
            hidden[0].FreeSpace();
            hidden[0].CopyFrom(*stageInput);
        }
    auto captureDraftRows = [&](int layer, Data &input, bool borrow = false) {
        for (size_t i = 0; i < frames.size(); ++i) {
            auto &f = *frames[i]->work;
            if (!f.verificationCapture) continue;
            Data part;
            Qwen4BatchView(part, input, starts[i], f.inputIds.dims[1]);
            dflash->Capture(*f.requestState->mtpState->dflashSession, layer, part,
                            borrow);
        }
    };
    const auto fusion = qwen4::DecodeFusion::Current();
    const bool stagedVerifyGraph = graph && (graph->indirectVerify || kvMemConfig.enabled) && stagedTpVerify;
    if (graph) {
        const bool allowPeerBcast =
            (threadTpRank >= 0 && threadTpOwner &&
             (threadTpOwner->devices.size() == 2 || threadTpOwner->devices.size() == 4) &&
             (threadTpOwner->sharedAsyncActive || frames.front()->work->pendingMtpInput) &&
             targetMode == ExecutionMode::Gpu &&
             frames.size() == 1 && fusion.peerTransport() &&
             qwen4::CanFuseDecodeHyperMix(graph->device, dataType, rows, hcCount, embed_dim, hcLowRank, true));
        decodeEmbedding.Stage(graph, hidden[0], hcCount, threadTpRank, allowPeerBcast);
        Qwen4WaitDeferredAsyncProposalEvent();
    }
    const bool stageReplayed = graph && graph->CanReplay();
    if (stageReplayed) {
        if (!stagedDecode && !resident) {
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                auto &table = weights[layer];
                if (expertSteps.Begin(graph->device, table.data(), table.size(), num_experts_per_tok)) break;
            }
        }
        if (graph->HasSplitPleGraph() && hasPendingDiskPle) {
            Q4Check(Q4CudaGraphLaunch(graph->residentExec),
                "Qwen cross-request target graph part0 replay failed");
            finishPendingDiskPle(false);
            Q4Check(Q4CudaGraphLaunch(graph->residentExecPart1),
                "Qwen cross-request target graph part1 replay failed");
            flrt::paths::replay(graph->paths);
        } else {
            finishPendingDiskPle(true);
            Q4Check(graph->Replay(), "Qwen cross-request target graph replay failed");
        }
    } else
    {
    allStagesReplayed = false;
    bool doPrecomputeDFlash = false;
    bool doTp4DFlashFc = false;
    if (graph) {
        graph->dflashPreValid = false;
        graph->dflashPreRows = 0;
        const bool preAllowedRank = (threadTpRank < 0) || (threadTpRank == 0);
        bool allVerifyWithDFlash = preAllowedRank && (decodeEmbedding.weight || stagedVerifyGraph) && dflash && !dflash->IsDSpine2() &&
            !frames.empty() && firstLayer == 0 && endLayer == block_cnt &&
            rows >= 1 && rows <= (threadTpRank < 0 && frames.size() == 1 ? 8 : 64);
        for (size_t i = 0; i < frames.size() && allVerifyWithDFlash; ++i) {
            const auto *w = frames[i]->work.get();
            if ((!w->verificationCapture && !strictFlashTail) || !w->requestState || !w->requestState->mtpState ||
                !w->requestState->mtpState->dflashSession) {
                allVerifyWithDFlash = false;
            }
        }
        if (allVerifyWithDFlash) {
            dflash->EnsureBound(*this, graph->device);
            doPrecomputeDFlash = dflash->PreparePrecomputeScratch(
                graph->device, rows,
                graph->dflashPreComb, graph->dflashPreProj, graph->dflashPreProjBf16,
                graph->dflashPreCtx, graph->dflashPreHalf, graph->dflashPreAllKvFp16,
                graph->dflashPreAllKv);
        }
        if (threadTpOwner && (threadTpOwner->devices.size() == 2 || threadTpOwner->devices.size() == 4) &&
            fusion.peerTransport() &&
            firstLayer == 0 && endLayer == block_cnt) {
            bool localOk = (rows == 8 && !frames.empty() && !Qwen4TensorDumpDirectory());
            if (threadTpRank == 0) {
                localOk = localOk && doPrecomputeDFlash && dflash &&
                    !dflash->Captures(0) && (pleLayer < 0 || !dflash->Captures(pleLayer)) &&
                    dflash->PrepareSm70Tp4Fc(graph->device);
                threadTpOwner->votes[0] = localOk ? 1 : 0;
            }
            threadTpOwner->Barrier();
            doTp4DFlashFc = localOk && (threadTpOwner->votes[0] != 0);
            threadTpOwner->Barrier();
        }
        const bool verifyingBatch = std::any_of(frames.begin(), frames.end(),
            [](const ForwardState *frame) { return frame->work->verificationCapture != nullptr; });
        int graphMinWarmups = 1;
        if (verifyingBatch && !graph->indirectVerify) {
            size_t peak = peakVerifyBatch.load(std::memory_order_relaxed);
            while (peak < frames.size() && !peakVerifyBatch.compare_exchange_weak(
                    peak, frames.size(), std::memory_order_relaxed)) {}
            if (frames.size() < peak) graphMinWarmups = 12;
        }
        graph->Begin(graphMinWarmups);
        if (stagedDecode && !graph->staged) graph->staged = std::make_unique<HostNVFP4Graph>();
    }
    int current = 0;
    bool hasCarriedRead = false;
    std::vector<AttentionBatchRow> attentionRows;
    attentionRows.reserve(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        auto &f = *frames[i]->work;
        attentionRows.push_back({starts[i], f.inputIds.dims[1], f.pastKeyValues, *f.requestState,
            f.attentionMask, f.positionIds, f.qsaDeviceCompatibleMask, f.decodeReserveTokens,
            f.verificationCapture});
        if (graph) {
            auto &row = attentionRows.back();
            auto &request = *graph->requests[i];
            row.graph = &request.attention;
            row.graphDevice = graph->device;
            row.width = request.width;
            if (row.capture) row.capture = &row.graph->verification;
        }
    }
    // DP ranks capture the same EP collective sequence inside their local target graphs.
    const bool flatWholeGraph = graph && targetMode != ExecutionMode::Hybrid && (decodeEmbedding.weight || dpWave || stagedVerifyGraph);
    const int graphHeadWidth = [&]() -> int {
        if (!graph || endLayer != block_cnt || !allVerifying || Qwen4TensorDumpDirectory() ||
            !fusion.graphHead(rows, threadTpRank < 0)) return 0;
        if (threadTpOwner) {
            if (threadTpOwner->vocabSize <= 0) return 0;
            const auto range = qwen4_tp::VocabRange(
                threadTpOwner->vocabSize, int(threadTpOwner->devices.size()), threadTpRank);
            return range.second - range.first;
        }
        if (!fusion.boundedHead()) return 0;
        const auto &dims = weight["lm_head.weight"].dims;
        return dims.size() == 2 ? dims[0] : 0;
    }();
    auto runLayerRange = [&](int rangeBegin, int rangeEnd, bool runHead) {
    const int tokensPerRequest = frames.empty() ? 0 : frames.front()->work->inputIds.dims[1];
    const bool uniformHistory = graph && graph->reuseLayerScratch && graph->indirectVerify &&
        threadTpRank < 0 && fusion.groupedPle(tokensPerRequest) &&
        std::all_of(frames.begin(), frames.end(), [&](const auto &frame) {
            return frame->work->inputIds.dims[1] == tokensPerRequest;
        });
    int pleGatherRegion = 0;
    bool pleGatherPrelaunched = false;
    if (rangeBegin == 0 && pleLayer == 1 && rangeEnd > 1 && graph && flatWholeGraph &&
        threadTpRank <= 0 && !independentDecode && graph->indirectVerify && (frames.size() == 1 || uniformHistory) &&
        graph->usePinnedPle && graph->pleEmbeddings.cudaData &&
        graph->pleEmbeddings.dims == std::vector<int>({1, rows, pleEmbedDim})) {
        pleGatherRegion = Q4CudaGraphBeginIndependentRegion();
    }
    // With host-routed TP there is one real host boundary per layer. Capture
    // everything after it up to the next route publication in one segment.
    const bool joinSegments = graph && graph->hostTpVerify && !flatWholeGraph && attentionDpRank < 0;
    // Put the last residual and mixer on the vocabulary branch. These small
    // kernels let the cache transfer start before a full-device head GEMV.
    const bool stageFinalMix = graph && graph->staged && runHead && rangeEnd == block_cnt &&
        rangeEnd > rangeBegin && endLayer == block_cnt && !flatWholeGraph;
    bool finalFusedMix = false;
    auto nextMixPrefix = [&](int layer) {
        return layer + 1 == block_cnt
            ? languagePrefix + "hyper_connection_mixer."
            : languagePrefix + "layers." + std::to_string(layer + 1) + ".attn_hyper_connection.";
    };
    // The PLE boundary publishes FP32. Fused local layers may publish FP16.
    // Reusing the same Data across types would reacquire borrowed scratch
    // during capture and leave it live when the graph is pinned.
    auto graphMoeOutput = [&](int layer) -> Data & {
        if (flatWholeGraph && threadTpRank < 0 && attentionDpRank < 0 &&
            (layer + 1 == pleLayer || (layer + 1 == endLayer && endLayer < block_cnt)))
            return graph->layers[layer].output;
        return graph->LayerScratch(layer).output;
    };
    auto graphTail = [&](int layer, bool deferMoeReduce, bool fuseLocalMoeTailHyperMix) {
        auto *scratch = &graph->LayerScratch(layer);
        auto &next = scratch->afterAttention;
        auto &mlpOutput = graphMoeOutput(layer);
        auto &mlpInjection = scratch->injection;
        const bool joinInMixer = fuseLocalMoeTailHyperMix && !scratch->moe.result.sharedOutput.dims.empty();
        if (attentionDpRank < 0 && !joinInMixer) graph->Join(*scratch);
        if (threadTpRank >= 0 && attentionDpRank < 0 && !flatWholeGraph) ThreadTpAllReduce(mlpOutput);
        if (layer + 1 == pleLayer || (layer + 1 == endLayer && endLayer < block_cnt)) {
            HyperCombine(next, mlpOutput, mlpInjection, scratch->residual);
            return;
        }
        const bool isFinal = layer + 1 == block_cnt;
        const std::string prefix = nextMixPrefix(layer);
        const int hyperMixDev = graph->device;
        const bool w2Prepushed = qwen4::ConsumeExpertDownPush();
        if (deferMoeReduce || fuseLocalMoeTailHyperMix) {
            if (qwen4::TryFusedDecodeHyperMix(
                    next, &mlpOutput, nullptr, &mlpInjection,
                    weight[prefix + "hc_norm.weight"],
                    weight[prefix + "input_mix_weight_down.weight"],
                    weight[prefix + "input_mix_weight_up.weight"],
                    isFinal ? nullptr : &weight[prefix + "block_inject_weight.weight"],
                    &scratch->residual, graph->layers[layer].readInput,
                    isFinal ? nullptr : &graph->layers[layer].readInjection,
                    isFinal ? FLOAT32 : dataType, hcCount, rms_norm_eps, hyperMixDev,
                    deferMoeReduce, deferMoeReduce && w2Prepushed,
                    joinInMixer ? &scratch->moe.result.sharedOutput : nullptr)) {
                return;
            }
            if (joinInMixer) graph->Join(*scratch);
            if (deferMoeReduce) ThreadTpAllReduce(mlpOutput);
        }
        HyperRead(next, prefix, graph->layers[layer].readInput,
                  isFinal ? nullptr : &graph->layers[layer].readInjection,
                  &mlpOutput, &mlpInjection, &scratch->residual, isFinal ? FLOAT32 : dataType);
    };
    for (int layer = rangeBegin; layer < rangeEnd; ++layer) {
        ApplyDeviceMap(deviceMap, layer + 1, block_cnt);
        Data localInput, localInjection, localOutput, fusedMlpInput;
        bool fusedAttnHyperMix = false;
        auto *scratch = graph ? &graph->LayerScratch(layer) : nullptr;
        auto &residual = graph ? (layer > firstLayer ? graph->LayerScratch(layer-1).residual : graph->hidden) : hidden[current];
        auto &next = scratch ? scratch->afterAttention : hidden[1-current];
        auto &mlpInput = scratch ? scratch->input : localInput;
        auto &mlpInjection = scratch ? scratch->injection : localInjection;
        auto &mlpOutput = graph ? graphMoeOutput(layer) : localOutput;
        auto *const localExperts = flatWholeGraph && threadTpRank < 0 && attentionDpRank < 0
            ? (resident ? resident->layers[layer] : targetMoePlans[layer].weights) : nullptr;
        // A segmented hybrid graph may replay the attention subgraph but
        // still need to decide how to consume the output of the expert stage.
        const int hyperMixDev = graph ? graph->device
            : (residual.dataDeviceIds.empty() ? Q4CudaGetDevice() : residual.dataDeviceIds.front());
        auto canLocalMix = [&] {
            return qwen4::CanFuseDecodeHyperMix(hyperMixDev, dataType, rows, hcCount, embed_dim,
                                              hcLowRank, false, localExperts);
        };
        auto canPeerMix = [&] {
            return threadTpRank >= 0 && threadTpOwner && targetMode == ExecutionMode::Gpu &&
                qwen4::CanFuseDecodeHyperMix(hyperMixDev, dataType, rows, hcCount, embed_dim, hcLowRank, true);
        };
        auto dense = [&] {
        if (joinSegments && layer > rangeBegin) graphTail(layer - 1, false, false);
        if (layer == firstLayer && graph && !flatWholeGraph && decodeEmbedding.weight)
            Q4Check(qwen4::RepeatDecodeEmbedding(graph->tokenUpload.storage,
                *decodeEmbedding.weight, graph->hidden, hcCount), "Qwen graph embedding failed");
        bool shardedPleDone = false;
        bool peerMixAfterPle = false;
        if (layer == pleLayer && pleGatherRegion) {
            auto &f0 = *frames[0]->work;
            Q4CudaGraphMarkParallelFirstDone(pleGatherRegion);
            Q4CudaGraphMarkParallelSecondBegin(pleGatherRegion);
            Q4Check(Q4CudaQwen4GatherPinnedPle(
                pinnedPleCtx,
                static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[0],
                static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData),
                static_cast<float *>(graph->pleEmbeddings.cudaData) + size_t(starts[0]) * pleEmbedDim,
                f0.inputIds.dims[1], int(frames.size())),
                "Qwen batched pinned GPU PLE gather failed");
            Q4CudaGraphMarkParallelJoin(pleGatherRegion);
            pleGatherRegion = 0;
            pleGatherPrelaunched = true;
        }
        if (layer == pleLayer) {
            bool grouped = false;
            if (threadTpRank <= 0 && independentDecode && graph && graph->usePinnedPle) {
                Q4Check(Q4CudaQwen4GatherPinnedPleIndependent(
                    pinnedPleCtx, graph->tokenUpload.storage.cudaData,
                    graph->pleHistoryUpload.storage.cudaData,
                    graph->pleEmbeddings.cudaData, int(frames.size())),
                    "Qwen pinned GPU PLE gather failed");
            }
            if (graph) graph->pleHistoryInPlace = false;
            if (threadTpRank <= 0 && independentDecode && graph) {
                std::vector<const Data *> states;
                states.reserve(frames.size());
                for (size_t i = 0; i < frames.size(); ++i) {
                    if (graph->indirectVerify) {
                        states.push_back(&graph->requests[i]->pleConvHistoryIn);
                    } else {
                        auto &state = *frames[i]->work->requestState;
                        const int slot = state.pleConvHistoryIndex;
                        states.push_back(slot == 0 || slot == 1 ? state.pleConvHistoryTensors[slot].get() : nullptr);
                    }
                }
                const std::string prefix = languagePrefix + "layers." + std::to_string(layer) + ".ple.";
                auto &conv = weight[prefix + "conv1d.weight"];
                grouped = qwen4::TryBatchPle(residual, weight[prefix + "key_proj.weight"],
                    weight[prefix + "value_proj.weight"], conv, weight[prefix + "norm_conv.weight"], states,
                    pleEmbedDim, hcCount, pleConvKernel, ngramSize, rms_norm_eps,
                    [&](Data &key, Data &query, Data &value) {
                        ProjectPLEInputs(prefix, graph->pleEmbeddings, residual, key, query, value);
                    });
                graph->pleHistoryInPlace = grouped;
            }
            auto projectPle = [&](const std::string &prefix, Data &embedding, Data &key, Data &value) {
                Data *weights[] = {&weight[prefix + "key_proj.weight"], &weight[prefix + "value_proj.weight"]};
                Data *outputs[] = {&key, &value};
                if (!qwen4::TryFusedDecodeProjections(embedding, weights, outputs, 2)) {
                    Linear(embedding, *weights[0], Data(), key);
                    Linear(embedding, *weights[1], Data(), value);
                }
            };
            if (!grouped && graph && !independentDecode && graph->indirectVerify &&
                frames.size() == 1 && threadTpRank >= 0 && threadTpOwner && targetMode == ExecutionMode::Gpu &&
                fusion.shardedPle(dataType, rows, hcCount, pleConvKernel, ngramSize, pleEmbedDim)) {
                const std::string plePrefix = languagePrefix + "layers." + std::to_string(layer) + ".ple.";
                Data &kpW = weight[plePrefix + "key_proj.weight"];
                Data &vpW = weight[plePrefix + "value_proj.weight"];
                const auto plan = qwen4::SelectPleSharding(kpW, vpW, residual, graph->device, rows, pleEmbedDim);
                bool localOk = plan != qwen4::PleSharding::None &&
                    qwen4::CanFuseDecodeHyperMix(graph->device, dataType, rows, hcCount, embed_dim, hcLowRank, true);
                Data *source = nullptr;
                if (localOk && threadTpRank == 0) {
                    if (graph->usePinnedPle || graph->usePackedDiskPle) source = &graph->pleEmbeddings;
                    else if (plan == qwen4::PleSharding::Direct) source = &graph->requests[0]->ple;
                    localOk = (source && source->cudaData && source->dataType == FLOAT32 &&
                        source->dims == std::vector<int>({1, rows, pleEmbedDim}) &&
                        graph->requests[0]->pleConvHistoryIn.cudaData &&
                        graph->requests[0]->pleConvHistoryOut.cudaData);
                }
                if (ThreadTpAllTrue(localOk)) {
                    if (threadTpRank == 0) {
                        auto &f0 = *frames[0]->work;
                        if (graph->usePinnedPle && !pleGatherPrelaunched) {
                            Q4Check(Q4CudaQwen4GatherPinnedPle(
                                pinnedPleCtx,
                                static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[0],
                                static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData),
                                static_cast<float *>(graph->pleEmbeddings.cudaData) + size_t(starts[0]) * pleEmbedDim,
                                f0.inputIds.dims[1]),
                                "Qwen batched pinned GPU PLE gather failed");
                        }
                        auto *cap0 = f0.verificationCapture ? &graph->requests[0]->attention.verification : nullptr;
                        if (cap0) cap0->pleInput.CopyFrom(residual);
                        Data &convW = weight[plePrefix + "conv1d.weight"];
                        if (convW.dataType != FLOAT32) {
                            convW.ToDevice(DataDevice::CPU);
                            ToDataType(convW, FLOAT32);
                        }
                        convW.ToDevice(CUDA, residual.dataDeviceIds);
                        Data &nkW = weight[plePrefix + "norm_key.weight"];
                        Data &nqW = weight[plePrefix + "norm_query.weight"];
                        Data &ncW = weight[plePrefix + "norm_conv.weight"];
                        nkW.ToDevice(CUDA, residual.dataDeviceIds);
                        nqW.ToDevice(CUDA, residual.dataDeviceIds);
                        ncW.ToDevice(CUDA, residual.dataDeviceIds);
                        Data preKey, preVal;
                        Q4Check(qwen4::TryShardedPle(
                            source, kpW, vpW, residual,
                            &preKey, &preVal, &nkW, &nqW, &ncW, &convW,
                            &graph->requests[0]->pleConvHistoryIn,
                            &graph->requests[0]->pleConvHistoryOut,
                            cap0 ? &cap0->pleNormalized : nullptr,
                            hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device),
                            "Qwen sharded PLE rank 0 failed");
                    } else {
                        Q4Check(qwen4::TryShardedPle(
                            nullptr, kpW, vpW, residual,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr,
                            hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device),
                            "Qwen sharded PLE peer rank failed");
                    }
                    grouped = true;
                    shardedPleDone = true;
                    peerMixAfterPle = plan == qwen4::PleSharding::Staged;
                }
            }
            if (threadTpRank <= 0 && !grouped && graph && !independentDecode &&
                ((graph->usePinnedPle && (frames.size() > 1 || graph->indirectVerify)) || graph->usePackedDiskPle) &&
                graph->pleEmbeddings.cudaData &&
                graph->pleEmbeddings.dims == std::vector<int>({1, rows, pleEmbedDim})) {
                if (graph->usePinnedPle && !pleGatherPrelaunched) {
                    const size_t lanes = uniformHistory ? frames.size() : 1;
                    for (size_t i = 0; i < frames.size(); i += lanes) {
                        auto &f = *frames[i]->work;
                        Q4Check(Q4CudaQwen4GatherPinnedPle(
                            pinnedPleCtx,
                            static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[i],
                            static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData) + 2 * i,
                            static_cast<float *>(graph->pleEmbeddings.cudaData) + size_t(starts[i]) * pleEmbedDim,
                            f.inputIds.dims[1], int(lanes)),
                            "Qwen batched pinned GPU PLE gather failed");
                    }
                }
                const std::string plePrefix = languagePrefix + "layers." + std::to_string(layer) + ".ple.";
                bool ranGroupedPle = false;
                Data preKey, preVal;
                bool hasPreProj = false;
                if ((frames.size() == 1 || uniformHistory) && graph->indirectVerify && fusion.groupedPleTail(dataType)) {
                    auto *cap0 = frames[0]->work->verificationCapture ? &graph->requests[0]->attention.verification : nullptr;
                    if (frames.size() > 1) graph->fusedPleInput.CopyFrom(residual);
                    else if (cap0) cap0->pleInput.CopyFrom(residual);
                    Data &convW = weight[plePrefix + "conv1d.weight"];
                    if (convW.dataType != FLOAT32) {
                        convW.ToDevice(DataDevice::CPU);
                        ToDataType(convW, FLOAT32);
                    }
                    convW.ToDevice(CUDA, residual.dataDeviceIds);
                    Data &nkW = weight[plePrefix + "norm_key.weight"];
                    Data &nqW = weight[plePrefix + "norm_query.weight"];
                    Data &ncW = weight[plePrefix + "norm_conv.weight"];
                    nkW.ToDevice(CUDA, residual.dataDeviceIds);
                    nqW.ToDevice(CUDA, residual.dataDeviceIds);
                    ncW.ToDevice(CUDA, residual.dataDeviceIds);
                    projectPle(plePrefix, graph->pleEmbeddings, preKey, preVal);
                    hasPreProj = true;
                    if (qwen4::TryFusedPleTail(
                            preKey, residual, preVal,
                            nkW, nqW, ncW, convW,
                            graph->requests[0]->pleConvHistoryIn,
                            graph->requests[0]->pleConvHistoryOut,
                            frames.size() > 1 ? &graph->fusedPleNorm : (cap0 ? &cap0->pleNormalized : nullptr),
                            nullptr, hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device, int(frames.size()))) {
                        if (frames.size() > 1) {
                            for (size_t i = 0; i < frames.size(); ++i) {
                                auto &capture = graph->requests[i]->attention.verification;
                                Qwen4BatchView(capture.pleInput, graph->fusedPleInput, starts[i], tokensPerRequest);
                                Qwen4BatchView(capture.pleNormalized, graph->fusedPleNorm, starts[i], tokensPerRequest);
                            }
                        }
                        ranGroupedPle = true;
                        grouped = true;
                    }
                }
                if (!ranGroupedPle) {
                Data allKey, allQuery, allVal;
                if (hasPreProj) {
                    allVal.FakeFrom(preVal, 0);
                    allVal.Resize(preVal.dims);
                    GroupedRMSNorm(preKey, weight[plePrefix + "norm_key.weight"], allKey);
                    GroupedRMSNorm(residual, weight[plePrefix + "norm_query.weight"], allQuery);
                } else {
                    ProjectPLEInputs(plePrefix, graph->pleEmbeddings, residual, allKey, allQuery, allVal);
                }
                ToDataType(allQuery, allKey.dataType);
                ToDataType(allVal, allKey.dataType);
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    const int n = f.inputIds.dims[1];
                    Data part, kPart, qPart, vPart, ple;
                    Qwen4BatchView(part, residual, starts[i], n);
                    Qwen4BatchView(kPart, allKey, starts[i], n);
                    Qwen4BatchView(qPart, allQuery, starts[i], n);
                    Qwen4BatchView(vPart, allVal, starts[i], n);
                    auto *capture = f.verificationCapture ? &graph->requests[i]->attention.verification : nullptr;
                    if (capture) capture->pleInput.CopyFrom(part);
                    RunPLEFromProjected(kPart, qPart, vPart, part, *f.requestState, ple,
                        capture ? &capture->pleNormalized : nullptr, true,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryIn : nullptr,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryOut : nullptr);
                    AddTo(part, ple);
                }
                grouped = true;
                }
            }
            if (threadTpRank <= 0 && !grouped) for (size_t i = 0; i < frames.size(); ++i) {
                auto &f = *frames[i]->work;
                Data part, ple;
                Qwen4BatchView(part, residual, starts[i], f.inputIds.dims[1]);
                auto *capture = graph && f.verificationCapture
                    ? &graph->requests[i]->attention.verification : f.verificationCapture;
                if (capture) capture->pleInput.CopyFrom(part);
                if (graph) {
                    Data row;
                    if (independentDecode) {
                        Qwen4BatchView(row, graph->pleEmbeddings, starts[i], 1);
                    }
                    else if (graph->usePinnedPle) {
                        Q4Check(Q4CudaQwen4GatherPinnedPle(
                            pinnedPleCtx,
                            static_cast<const int32_t *>(graph->tokenUpload.storage.cudaData) + starts[i],
                            static_cast<const int32_t *>(graph->pleHistoryUpload.storage.cudaData) + 2 * i,
                            graph->requests[i]->ple.cudaData, f.inputIds.dims[1]),
                            "Qwen pinned GPU PLE gather failed");
                    }
                    bool ranFusedPle = false;
                    if (!independentDecode && graph->indirectVerify && fusion.pleTail()) {
                        const std::string plePrefix = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";
                        Data &convW = weight[plePrefix + "conv1d.weight"];
                        if (convW.dataType != FLOAT32) {
                            convW.ToDevice(DataDevice::CPU);
                            ToDataType(convW, FLOAT32);
                        }
                        convW.ToDevice(CUDA, part.dataDeviceIds);
                        Data pleKey, pleVal;
                        projectPle(plePrefix, graph->requests[i]->ple, pleKey, pleVal);
                        if (qwen4::TryFusedPleTail(
                                pleKey, part, pleVal,
                                weight[plePrefix + "norm_key.weight"],
                                weight[plePrefix + "norm_query.weight"],
                                weight[plePrefix + "norm_conv.weight"],
                                convW,
                                graph->requests[i]->pleConvHistoryIn,
                                graph->requests[i]->pleConvHistoryOut,
                                capture ? &capture->pleNormalized : nullptr,
                                nullptr, hcCount, pleConvKernel, ngramSize, rms_norm_eps, graph->device)) {
                            ranFusedPle = true;
                        }
                    }
                    if (ranFusedPle) continue;
                    RunPLEProjection(independentDecode ? row : graph->requests[i]->ple, part, *f.requestState, ple,
                        capture ? &capture->pleNormalized : nullptr, true,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryIn : nullptr,
                        graph->indirectVerify ? &graph->requests[i]->pleConvHistoryOut : nullptr);
                }
                else
                RunPLE(part, f.inputIds, *f.requestState, ple, f.hostInputTokens,
                    &f.plePrefetch, capture ? &capture->pleNormalized : nullptr);
                AddTo(part, ple);
            }
            if (threadTpRank >= 0 && !shardedPleDone) {
                if (!graph && threadTpRank > 0) for (auto *frame : frames) {
                    auto &f = *frame->work;
                    auto &history = f.requestState->processedTokens;
                    history.insert(history.end(), f.hostInputTokens->begin(), f.hostInputTokens->end());
                }
                Q4NcclBroadcast(residual.cudaData, residual.Count(0), residual.dataType,
                    threadTpOwner->devices.front(), threadTpOwner->devices[threadTpRank]);
            }
            hasCarriedRead = false;
        }
        const std::string prefix = languagePrefix + "layers." + std::to_string(layer) + ".";
        const std::string attn = prefix + "attn_hyper_connection.";
        const std::string mlp = prefix + "mlp_hyper_connection.";
        Data attentionInput, injection, attentionOutput;
        auto borrow = [](Data &out, Data &in) {out.FakeFrom(in,0);out.Resize(in.dims);};
        const bool canReadMix = fusion.hyperRead(rows, graph && graph->indirectVerify &&
            allVerifying && threadTpRank < 0) && canLocalMix();
        const bool peerMix = canPeerMix();
        if (graph && layer > firstLayer && layer != pleLayer) {
            borrow(attentionInput, graph->layers[layer-1].readInput);
            borrow(injection, graph->layers[layer-1].readInjection);
        } else
        if (hasCarriedRead) {
            borrow(attentionInput,carriedInput); borrow(injection,carriedInjection);
        } else {
            if (!canReadMix || !qwen4::TryFusedDecodeHyperMix(
                    residual, nullptr, nullptr, nullptr,
                    weight[attn + "hc_norm.weight"],
                    weight[attn + "input_mix_weight_down.weight"],
                    weight[attn + "input_mix_weight_up.weight"],
                    &weight[attn + "block_inject_weight.weight"],
                    nullptr, attentionInput, &injection, dataType, hcCount, rms_norm_eps, hyperMixDev,
                    peerMix && (layer != pleLayer || peerMixAfterPle)))
            HyperRead(residual,attn,attentionInput,&injection,nullptr,nullptr,nullptr,dataType);
        }
        if (dflash && dflash->Captures(layer)) {
            if (graph) {
                if (layer == firstLayer || layer == pleLayer)
                    graph->layers[layer].dflashBoundaryInput.CopyFrom(attentionInput);
            } else
                captureDraftRows(layer, attentionInput);
        }
        hasCarriedRead = false;
        Data deferredAttnCore;
        const bool isLinear = IsLinearAttentionLayer(layer);
        Data &attnOutProjW = weight[prefix + (isLinear ? "linear_attn.out_proj.weight" : "self_attn.o_proj.weight")];
        // Quantized projections run in their native layout. Their projected
        // partial rows can still be reduced once inside the peer mixer.
        const bool deferAttnReduce = peerMix && attnOutProjW.dataType == DATA_GGUF_FORMAT;
        const bool tryDeferAttnProj = (peerMix || (threadTpRank < 0 && canReadMix)) &&
            fusion.deferAttention(attnOutProjW.dataType, rows, threadTpRank < 0) &&
            (!isLinear || !GdnOutputUsesTiledLayout(attnOutProjW));
        if (isLinear) {
            RunBatchGdn(layer, attentionInput, attentionRows, independentDecode, attentionOutput,
                graph ? graph->ConvSpecDevice(layer) : nullptr,
                graph ? graph->GdnSpecDevice(layer) : nullptr,
                tryDeferAttnProj ? &deferredAttnCore : nullptr, deferAttnReduce);
        } else {
            Data *pagedMeta = nullptr;
            if (graph) pagedMeta = &graph->layers[layer].pagedQsaMeta;
            RunBatchQsa(layer, attentionInput, attentionRows, pagedMeta, attentionOutput,
                graph ? graph->QsaPackDevice(layer) : nullptr,
                graph ? graph->QsaMaxCap(layer) : 0,
                tryDeferAttnProj ? &deferredAttnCore : nullptr, deferAttnReduce);
        }
        fusedAttnHyperMix = false;
        if (deferAttnReduce || (tryDeferAttnProj && deferredAttnCore.cudaData)) {
            DataType mlpHyperMixOutType = FLOAT32;
            // Keep the usual FP32 routing input for materialized GGUF projections.
            if (!deferAttnReduce && graph && flatWholeGraph && targetMode == ExecutionMode::Gpu) {
                const auto &shared = weight[targetMoePlans[layer].mlpPrefix + "shared_expert.gateup_proj.weight"];
                mlpHyperMixOutType = qwen4::SelectMoeInput(localExperts, shared.dataType, dataType, embed_dim,
                                                          rows, allVerifying, hyperMixDev);
            }
            Data &hyperMixMixedDst = mlpHyperMixOutType == FLOAT32 ? mlpInput : fusedMlpInput;
            fusedAttnHyperMix = qwen4::TryFusedDecodeHyperMix(
                residual, deferAttnReduce ? &attentionOutput : &deferredAttnCore,
                deferAttnReduce ? nullptr : &attnOutProjW, &injection,
                weight[mlp + "hc_norm.weight"],
                weight[mlp + "input_mix_weight_down.weight"],
                weight[mlp + "input_mix_weight_up.weight"],
                &weight[mlp + "block_inject_weight.weight"],
                &next, hyperMixMixedDst, &mlpInjection, mlpHyperMixOutType, hcCount, rms_norm_eps, hyperMixDev,
                peerMix);
            if (!fusedAttnHyperMix) {
                if (!deferAttnReduce) Linear(deferredAttnCore, attnOutProjW, Data(), attentionOutput);
                if (threadTpRank >= 0) ThreadTpAllReduce(attentionOutput);
            }
        }
        if (!fusedAttnHyperMix)
        HyperRead(residual,mlp,mlpInput,&mlpInjection,&attentionOutput,&injection,&next);
        if (graph && attentionDpRank < 0) graph->Route(*this, targetMoePlans[layer], *scratch);
        };
        if (graph && !flatWholeGraph) graph->Dense(layer*3, dense); else
        dense();
        current = 1 - current;
        if (targetMode == ExecutionMode::Hybrid && !(graph && graph->staged) && mlpInput.dataDevice == CUDA)
            expertSteps.Begin(Q4CudaGetDevice(), weights[layer].data(),
                weights[layer].size(), num_experts_per_tok);
        // One route and expert invocation for every request segment. Cache
        // admission, dynamic routing and NUMA small-batch dispatch see all rows.
        const bool carryMix = graph && attentionDpRank < 0 && layer + 1 != pleLayer &&
            !(layer + 1 == endLayer && endLayer < block_cnt);
        const bool deferMoeReduce = carryMix && flatWholeGraph && canPeerMix() &&
            (!nativeMtp || fusion.deferMtpMoeReduce(weight[nextMixPrefix(layer) + "input_mix_weight_down.weight"].dataType));
        const bool fuseLocalMoeTailHyperMix = carryMix && threadTpRank < 0 &&
            (flatWholeGraph || stagedDecode || (localHybridVerify && graph->indirectVerify)) && canLocalMix();
        if (graph && attentionDpRank >= 0) {
            // Reduce-scatter can swap its output allocation. The residual reads a stable address.
            Data reduced;
            RunDpExperts(layer, &mlpInput, reduced);
            Q4Check(Qwen4PrepareDecodeGraphWorkspace(mlpOutput, reduced.dataType, reduced.dims, graph->device) &&
                Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(mlpOutput.cudaData, reduced.cudaData, reduced.GetBytes()),
                "Qwen4 DP graph could not publish expert output.");
        } else if (graph && flatWholeGraph) {
            if (deferMoeReduce) qwen4::ArmExpertDownPush(true);
            Data &moeIn = (fusedAttnHyperMix && fusedMlpInput.cudaData) ? fusedMlpInput : mlpInput;
            RunMoE(targetMoePlans[layer], moeIn, mlpOutput, !(deferMoeReduce || fuseLocalMoeTailHyperMix));
        } else if (graph) graph->Experts(*this, layer*3+1, targetMoePlans[layer], *scratch,
            frames.front()->work->requestState->batchState->experts[layer]); else
        RunMoE(layer, mlpInput, mlpOutput, true, nullptr, nullptr, {},
            &frames.front()->work->requestState->batchState->experts[layer]);
        auto tail = [&] {
        if (graph) {
            graphTail(layer, deferMoeReduce, fuseLocalMoeTailHyperMix);
            return;
        }
        if (layer + 1 == block_cnt) {
            HyperRead(hidden[current],languagePrefix+"hyper_connection_mixer.",finalHidden,nullptr,
                &mlpOutput,&mlpInjection,&hidden[1-current]);
            if (dflash && dflash->IsDSpine2()) captureDraftRows(block_cnt, finalHidden);
        } else if (layer + 1 != pleLayer &&
            SelectDeviceFromMap(deviceMap, layer + 1, block_cnt) ==
            SelectDeviceFromMap(deviceMap, layer + 2, block_cnt)) {
            HyperRead(hidden[current],languagePrefix+"layers."+std::to_string(layer+1)+".attn_hyper_connection.",
                carriedInput,&carriedInjection,&mlpOutput,&mlpInjection,&hidden[1-current],dataType);
            hasCarriedRead = true;
        } else {
            HyperCombine(hidden[current], mlpOutput, mlpInjection, hidden[1 - current]);
        }
        };
        if (graph && !flatWholeGraph) {
            if (stageFinalMix && layer + 1 == block_cnt) finalFusedMix = fuseLocalMoeTailHyperMix;
            else
            if (!joinSegments || layer + 1 == rangeEnd) graph->Dense(layer*3+2, tail);
        } else
        tail();
        current = 1 - current;
    }
    auto head = [&] {
        Data &headInput = graph ? graph->layers[block_cnt - 1].readInput : finalHidden;
        Data &output = graph ? graph->logits : logits;
        const int dflashPreRegion = (graph && doPrecomputeDFlash && fusion.separateDraftRegion())
            ? Q4CudaGraphBeginIndependentRegion() : 0;
        auto publishTopK = [&](int width) {
            graph->inGraphTopKValid = true;
            graph->inGraphTopKInv = 1.0f;
            graph->inGraphTopKRows = rows;
            graph->inGraphTopKWidth = width;
            if ((doPrecomputeDFlash || doTp4DFlashFc) && graph->inGraphTopKReadyEvent)
                graph->inGraphTopKEventValid = Q4CudaEventRecordExternalCurrentThread(graph->inGraphTopKReadyEvent);
        };
        bool boundedHeadDone = false;
        if (graph) {
            graph->inGraphTopKValid = false;
            graph->inGraphTopKBounded = false;
            graph->inGraphTopKCertK = 0;
            graph->inGraphTopKEventValid = false;
            if (graphHeadWidth > 0 && output.dataDevice == CUDA && output.dataType == FLOAT32 && output.cudaData && !output.dims.empty()) {
                const int width = graphHeadWidth;
                const int capacity = Q4CudaLogitsTopKCapacity;
                const bool okIg = (width >= capacity && output.dims.back() == width &&
                                   output.Count(0) == uint64_t(rows) * width);
                const size_t igCandCount = size_t(rows) * capacity;
                const size_t igCopyBytes = igCandCount * sizeof(Q4CudaTopKCandidate);
                auto &igSampling = graph->Sampling();
                if (okIg && igSampling.candidates.cudaData &&
                    igSampling.candidates.GetBytes() >= igCopyBytes &&
                    igSampling.pinnedHost && igSampling.pinnedBytes >= igCopyBytes) {
                    auto *igSel = static_cast<Q4CudaTopKCandidate *>(igSampling.candidates.cudaData);
                    constexpr int kCertK = 32;
                    if (qwen4::TryBoundedExactHeadTopK(headInput, weight["lm_head.weight"], igSel,
                            rows, width, kCertK, graph->device) &&
                        Q4CudaCopyFromDeviceToHostAsyncCurrentThread(igSampling.pinnedHost, igSel, igCopyBytes)) {
                        graph->inGraphTopKBounded = true;
                        graph->inGraphTopKCertK = kCertK;
                        boundedHeadDone = true;
                        publishTopK(width);
                    }
                }
            }
        }
        if (!boundedHeadDone) {
            const auto headType = weight["lm_head.weight"].dataType;
            if (headInput.dataType == FLOAT32 &&
                (headType == FLOAT16 || headType == BFLOAT16 || (allVerifying && headType == FP8_E4M3))) {
                ProjectTargetLogits(headInput, output, allVerifying);
            } else {
                Data projected;
                Linear(headInput, weight["lm_head.weight"], Data(), projected);
                ToDataType(projected, output, FLOAT32);
            }
        }
        if (graph && !boundedHeadDone) {
            // A sampled native proposal needs full softmax mass as well as
            // candidates. Select once, after applying this request's masks.
            const bool sampleShards = threadTpOwner && threadTpOwner->peerMtp && !threadTpOwner->hasDFlash &&
                frames.size() == 1 && !frames.front()->work->generationConfig.IsSimpleGreedy();
            if (!sampleShards && fusion.peerTopK(rows) && threadTpOwner && threadTpOwner->vocabSize > 0 &&
                allVerifying && !Qwen4TensorDumpDirectory() &&
                output.dataDevice == CUDA && output.dataType == FLOAT32 && output.cudaData && !output.dims.empty()) {
                const int worldSize = int(threadTpOwner->devices.size());
                const auto range = qwen4_tp::VocabRange(threadTpOwner->vocabSize, worldSize, threadTpRank);
                const int width = range.second - range.first;
                const int capacity = Q4CudaLogitsTopKCapacity;
                const bool okIg = (width >= capacity && output.dims.back() == width &&
                                   output.Count(0) == uint64_t(rows) * width);
                const size_t igScratchBytes = okIg ? Q4CudaLogitsTopKWorkspaceBytes(rows, width) : 0;
                const size_t igCandCount = size_t(rows) * capacity;
                const size_t igCopyBytes = igCandCount * sizeof(Q4CudaTopKCandidate);
                auto &igSampling = graph->Sampling();
                if (okIg && igScratchBytes > 0 && igSampling.scratch.cudaData &&
                    igSampling.scratch.GetBytes() >= igScratchBytes &&
                    igSampling.candidates.cudaData &&
                    igSampling.candidates.GetBytes() >= igCopyBytes &&
                    igSampling.pinnedHost && igSampling.pinnedBytes >= igCopyBytes) {
                    std::vector<Q4CudaTopKRow> igRows(rows);
                    for (int r = 0; r < rows; ++r) {
                        igRows[r] = {static_cast<const float *>(output.cudaData) + size_t(r) * width, 1.0f};
                    }
                    auto *igSel = static_cast<Q4CudaTopKCandidate *>(igSampling.candidates.cudaData);
                    if (Q4CudaLogitsTopK(igRows.data(), rows, width, igSel,
                            igSampling.scratch.cudaData, igScratchBytes) &&
                        Q4CudaCopyFromDeviceToHostAsyncCurrentThread(igSampling.pinnedHost, igSel, igCopyBytes)) {
                        publishTopK(width);
                    }
                }
            }
        }
        if (graph && doPrecomputeDFlash) {
            if (dflashPreRegion) {
                Q4CudaGraphMarkParallelFirstDone(dflashPreRegion);
                Q4CudaGraphMarkParallelSecondBegin(dflashPreRegion);
            }
            std::vector<Data> preFeatures;
            preFeatures.reserve(16);
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (!dflash->Captures(layer)) continue;
                Data &src = (layer == firstLayer || layer == pleLayer)
                    ? graph->layers[layer].dflashBoundaryInput
                    : graph->layers[layer - 1].readInput;
                preFeatures.emplace_back();
                Qwen4BatchView(preFeatures.back(), src, starts[0], rows);
            }
            const bool preOk = dflash->PrecomputeAllKv(
                graph->device, rows, preFeatures,
                graph->dflashPreComb, graph->dflashPreProj, graph->dflashPreProjBf16,
                graph->dflashPreCtx, graph->dflashPreHalf, graph->dflashPreAllKvFp16,
                graph->dflashPreAllKv, doTp4DFlashFc);
            if (dflashPreRegion) {
                Q4CudaGraphMarkParallelJoin(dflashPreRegion);
            }
            if (preOk) {
                graph->dflashPreValid = true;
                graph->dflashPreRows = rows;
            }
        }
        else if (graph && doTp4DFlashFc && threadTpRank > 0 && threadTpOwner && threadTpOwner->ranks[0]->dflash) {
            auto *rootDflash = threadTpOwner->ranks[0]->dflash.get();
            std::vector<Data> preFeatures;
            preFeatures.reserve(16);
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (!rootDflash->Captures(layer)) continue;
                Data &src = graph->layers[layer - 1].readInput;
                preFeatures.emplace_back();
                Qwen4BatchView(preFeatures.back(), src, starts[0], rows);
            }
            Q4Check(qwen4::TryDraftFcPeerShard(graph->device, rows, preFeatures,
                                                        rootDflash->sm70FcPeerShards[graph->device]),
                            "Qwen DFlash FC peer shard failed");
        }
    };
    if (graph && !flatWholeGraph) {
        if (runHead && endLayer == block_cnt) graph->Dense(block_cnt*3, [&] {
            if (graph->staged) return graph->staged->OverlapCacheUpdate([&] {
                if (stageFinalMix) graphTail(block_cnt-1, false, finalFusedMix);
                head();
            });
            head();
        });
    } else
    if (runHead && endLayer == block_cnt) head();
    };
    if (graph && graphHeadWidth > 0 && !graph->residentExec) {
        const int width = graphHeadWidth;
        const int capacity = Q4CudaLogitsTopKCapacity;
        // A captured D2H node retains both addresses. Allocate the shared
        // sampler for the whole serving pool before the first shape captures.
        auto &igSampling = graph->Sampling();
        const int samplerRows = std::max(rows, igSampling.reservedRows);
        const size_t igScratchBytes = Q4CudaLogitsTopKWorkspaceBytes(samplerRows, width);
        const size_t igCandCount = size_t(samplerRows) * capacity;
        if (igScratchBytes > 0 && (igScratchBytes + 3) / 4 <= INT_MAX && igCandCount <= INT_MAX / 2) {
            Qwen4PrepareDecodeGraphWorkspace(igSampling.scratch, INT32, {int((igScratchBytes + 3) / 4)}, graph->device);
            Qwen4PrepareDecodeGraphWorkspace(igSampling.candidates, INT32, {int(igCandCount * 2)}, graph->device);
            igSampling.EnsurePinnedHost(igCandCount * sizeof(Q4CudaTopKCandidate));
            if ((doPrecomputeDFlash || doTp4DFlashFc) && !graph->inGraphTopKReadyEvent) {
                Qwen4CudaDeviceGuard eg({graph->device});
                graph->inGraphTopKReadyEvent = Q4CudaEventCreate();
            }
        }
    }
    // TP peers must capture the same number of segments in the same order.
    const bool splitFlatPle = flatWholeGraph && !threadTpOwner && !dpWave && hasPendingDiskPle &&
                              pleLayer > firstLayer && pleLayer < endLayer;
    auto embedGraphTokens = [&] {
        if (decodeEmbedding.weight)
            Q4Check(qwen4::RepeatDecodeEmbedding(graph->tokenUpload.storage,
                *decodeEmbedding.weight, graph->hidden, hcCount), "Qwen graph embedding failed");
    };
    if (graph && threadTpOwner && targetMode == ExecutionMode::Gpu &&
        fusion.peerPrepack(rows, embed_dim) && !Q4CudaGraphIsCapturingFast()) {
        const int dev = graph->device;
        const bool wantIndirectQsa = (graph->QsaPackDevice(firstLayer) != nullptr ||
            [&]() {
                for (int l = firstLayer; l < endLayer; ++l) {
                    if (!IsLinearAttentionLayer(l) && graph->QsaPackDevice(l) != nullptr) return true;
                }
                return false;
            }());
        // A rank owns its weights and executes one layer range at a time.
        auto &doneBits = prepackedPeerLayerRanges[{firstLayer, endLayer}];
        const uint32_t needBits = 1u | (wantIndirectQsa ? 2u : 4u);
        if ((doneBits & needBits) != needBits) {
            if ((doneBits & 1u) == 0) {
                qwen4::PreparePeerDecodeWorkspace(dev);
                for (int l = firstLayer; l < endLayer; ++l) {
                    const std::string pfx = languagePrefix + "layers." + std::to_string(l) + ".";
                    const std::string attnPfx = pfx + "attn_hyper_connection.";
                    const std::string mlpPfx = pfx + "mlp_hyper_connection.";
                    const bool isLin = IsLinearAttentionLayer(l);
                    const Data &outProjW = weight[pfx + (isLin ? "linear_attn.out_proj.weight" : "self_attn.o_proj.weight")];
                    const bool canDeferOp = fusion.deferAttention(outProjW.dataType, rows, false) &&
                        (!isLin || !GdnOutputUsesTiledLayout(outProjW));
                    qwen4::PreparePeerHyperMixWeights(
                        dev, true,
                        weight[attnPfx + "input_mix_weight_down.weight"],
                        weight[attnPfx + "input_mix_weight_up.weight"],
                        &weight[attnPfx + "block_inject_weight.weight"],
                        nullptr);
                    if (l == pleLayer) {
                        qwen4::PreparePeerHyperMixWeights(
                            dev, false,
                            weight[attnPfx + "input_mix_weight_down.weight"],
                            weight[attnPfx + "input_mix_weight_up.weight"],
                            &weight[attnPfx + "block_inject_weight.weight"],
                            nullptr);
                    }
                    qwen4::PreparePeerHyperMixWeights(
                        dev, true,
                        weight[mlpPfx + "input_mix_weight_down.weight"],
                        weight[mlpPfx + "input_mix_weight_up.weight"],
                        &weight[mlpPfx + "block_inject_weight.weight"],
                        canDeferOp ? &outProjW : nullptr);
                    qwen4::PreparePeerMoeWeights(
                        dev,
                        weight[pfx + "mlp.gate.weight"],
                        weight[pfx + "mlp.shared_expert.gateup_proj.weight"],
                        weight[pfx + "mlp.shared_expert.down_proj.weight"]);
                    if (isLin) {
                        const Data *gdnW[4] = {
                            &weight[pfx + "linear_attn.in_proj_qkv.weight"],
                            &weight[pfx + "linear_attn.in_proj_z.weight"],
                            &weight[pfx + "linear_attn.in_proj_b.weight"],
                            &weight[pfx + "linear_attn.in_proj_a.weight"]
                        };
                        qwen4::PreparePeerProjectionWeights(dev, gdnW, 4);
                    }
                }
                if (endLayer == block_cnt) {
                    const std::string mixPfx = languagePrefix + "hyper_connection_mixer.";
                    qwen4::PreparePeerHyperMixWeights(
                        dev, true,
                        weight[mixPfx + "input_mix_weight_down.weight"],
                        weight[mixPfx + "input_mix_weight_up.weight"],
                        nullptr, nullptr);
                    qwen4::PrewarmBoundedHead(weight["lm_head.weight"], dev);
                }
            }
            if ((wantIndirectQsa && (doneBits & 2u) == 0) || (!wantIndirectQsa && (doneBits & 4u) == 0)) {
                for (int l = firstLayer; l < endLayer; ++l) {
                    if (IsLinearAttentionLayer(l)) continue;
                    const std::string attnPfx = languagePrefix + "layers." + std::to_string(l) + ".self_attn.";
                    if (wantIndirectQsa) {
                        const Data *qsaW[4] = {
                            &weight[attnPfx + "q_proj.weight"],
                            &weight[attnPfx + "k_proj.weight"],
                            &weight[attnPfx + "v_proj.weight"],
                            &weight[attnPfx + "indexer.index_qk_proj.weight"]
                        };
                        qwen4::PreparePeerProjectionWeights(dev, qsaW, 4);
                    } else {
                        const Data *qsaW[3] = {
                            &weight[attnPfx + "q_proj.weight"],
                            &weight[attnPfx + "k_proj.weight"],
                            &weight[attnPfx + "v_proj.weight"]
                        };
                        qwen4::PreparePeerProjectionWeights(dev, qsaW, 3);
                    }
                }
            }
            doneBits |= needBits;
            threadTpOwner->Barrier();
        }
    }
    if (splitFlatPle) {
        if (threadTpRank < 0) graph->PrepareCandidates(frames, weight["lm_head.weight"].dims.front());
        graph->Dense(0, [&] {
            embedGraphTokens();
            runLayerRange(firstLayer, pleLayer, false);
        });
        finishPendingDiskPle(false);
        graph->Dense(1, [&] {
            Q4Check(Q4CudaDecodeFp8Lookup(
                static_cast<uint8_t *>(graph->rawPle.storage.cudaData),
                static_cast<float *>(graph->pleEmbeddings.cudaData),
                int(pendingDiskPleBytes), pendingDiskPleTable),
                "Qwen packed disk PLE FP8 decode failed");
            runLayerRange(pleLayer, endLayer, true);
            if (threadTpRank < 0) graph->CollectCandidates();
        });
    } else if (flatWholeGraph) {
        finishPendingDiskPle(true);
        if (endLayer == block_cnt && fusion.boundedHead()) {
            qwen4::PrewarmBoundedHead(weight["lm_head.weight"], graph->device);
        }
        if (threadTpRank < 0) graph->PrepareCandidates(frames, weight["lm_head.weight"].dims.front());
        graph->Dense(0, [&] {
            embedGraphTokens();
            runLayerRange(firstLayer, endLayer, true);
            if (threadTpRank < 0) graph->CollectCandidates();
        });
    } else {
        finishPendingDiskPle(true);
        runLayerRange(firstLayer, endLayer, true);
    }
    if (graph) {
        const bool verifying = std::any_of(frames.begin(), frames.end(),
            [](const ForwardState *frame) { return frame->work->verificationCapture != nullptr; });
        if (attentionDpRank < 0 || dpWave) graph->Seal(verifying ? "verify" : "decode", rows, flatWholeGraph, splitFlatPle);
    }
    }
    if (graph) {
        if (graph->staged) graph->staged->Finish();
        // Retire the expert mailbox before sampling, as the single-request
        // graph does. Admissions retain their reader/event dependencies and
        // may overlap host sampling and preparation of the next request batch.
        const bool sampledVerification = std::any_of(frames.begin(), frames.end(), [](const ForwardState *frame) {
            return frame->work->verificationAccepted && !frame->work->generationConfig.IsSimpleGreedy();
        });
        if (sampledVerification && endLayer == block_cnt) {
            for (auto *frame : frames)
                frame->work->samplingSubmitted = [&expertSteps, device = graph->device] { expertSteps.Finish(device); };
        } else expertSteps.Finish(graph->device);
        if (dflash) {
            for (int layer = firstLayer; layer < endLayer; ++layer) {
                if (dflash->Captures(layer))
                    captureDraftRows(layer, layer == firstLayer || layer == pleLayer ?
                        graph->layers[layer].dflashBoundaryInput : graph->layers[layer - 1].readInput, true);
            }
            if (dflash->IsDSpine2() && endLayer == block_cnt)
                captureDraftRows(block_cnt, graph->layers[block_cnt - 1].readInput, true);
            if (!frames.empty()) {
                const bool preOkAll = graph->dflashPreValid && graph->dflashPreRows == rows;
                for (size_t i = 0; i < frames.size(); ++i) {
                    const auto *w = frames[i]->work.get();
                    if (w->verificationCapture && w->requestState && w->requestState->mtpState &&
                        w->requestState->mtpState->dflashSession) {
                        auto &sess = *w->requestState->mtpState->dflashSession;
                        if (sess.spine) {
                            const auto &selected = graph->requests[i]->attention.qsaSelectedWorkspaces;
                            for (const auto &[layer, indices] : selected)
                                if (layer >= firstLayer && layer < endLayer)
                                    dflash->CaptureIndices(sess, layer, indices);
                        }
                        if (preOkAll) dflash->SetPrecomputedAllKv(sess, graph->dflashPreAllKv, graph->dflashPreRows);
                        else dflash->ClearPrecomputedAllKv(sess);
                    }
                }
            }
        }
        qwen4DeferredPleCommit.deferRequested = (threadTpOwner != nullptr && endLayer == block_cnt &&
            !frames.empty() && frames.front()->work->verificationCapture != nullptr);
        FinishBatchGraph(*graph, frames, {});
        qwen4DeferredPleCommit.deferRequested = false;
        if (endLayer == block_cnt) Qwen4BorrowCudaStorage(logits, graph->logits);
        hidden[0].FreeSpace();
        Qwen4BorrowCudaStorage(hidden[0], graph->LayerScratch(endLayer - 1).residual);
    }
        if (graph && !stageReplayed && graph->CanReplay()) capturedStage = true;
        firstLayer = endLayer;
    }
    if (allVerifying && threadTpRank <= 0 && attentionDpRank <= 0)
        flrt::paths::verification(rows, allStagesReplayed, capturedStage);
    auto *graph = lastGraph;
    resolveMtpInput();
    if (publishKv) publishKv();
    if (graph && independentDecode && (graph->residentExec || (threadTpOwner && graph->complete)))
        graph->StageNextInputs(frames, indexerBudget, indexerCompressRatio);
    if (graph && independentDecode && threadTpOwner) {
        SampleIndependentTpBatch(*graph, frames);
        if (!graph->usePinnedPle) graph->StageSampledPLE(*this, frames);
    } else if (graph && independentDecode && !frames.empty()) {
        graph->SampleCandidates(frames);
    }
    if (threadTpOwner && threadTpOwner->vocabSize > 0 && !frames.empty() &&
        frames.front()->work->verificationCapture &&
        logits.dataDevice == CUDA && logits.dataType == FLOAT32 && !logits.multiDeviceData &&
        logits.cudaData != nullptr && !logits.dims.empty() && logits.dims.back() > 0 &&
        !Qwen4TensorDumpDirectory()) {
        auto &tp = *threadTpOwner;
        const int commonSeq = frames[0]->work->inputIds.dims[1];
        const bool allSampled = std::all_of(frames.begin(), frames.end(), [](const auto *frame) {
            return !frame->work->generationConfig.IsSimpleGreedy();
        });
        const bool nativeSampled = !tp.hasDFlash && allSampled;
        bool allVerifying = commonSeq > 1 && rows == int(frames.size()) * commonSeq && commonSeq <= 32;
        for (size_t i = 0; i < frames.size() && allVerifying; ++i) {
            const auto &f = *frames[i]->work;
            if (f.inputIds.dims[1] != commonSeq || starts[i] != int(i) * commonSeq ||
                !f.allVerificationTokens || !f.hostInputTokens || int(f.hostInputTokens->size()) != commonSeq ||
                !f.requestState || !f.requestState->mtpState) {
                allVerifying = false;
            } else if (!f.generationConfig.IsSimpleGreedy()) {
                // Mixed native batches use each lane's verifier. DFlash owns its session on rank zero.
                const bool canVerify = tp.hasDFlash ? threadTpRank != 0 || f.requestState->mtpState->dflashSession
                                                    : nativeSampled;
                allVerifying = f.verificationAccepted && canVerify;
            }
        }
        const int worldSize = int(tp.devices.size());
        const auto range = qwen4_tp::VocabRange(tp.vocabSize, worldSize, threadTpRank);
        const int width = range.second - range.first;
        const int capacity = Q4CudaLogitsTopKCapacity;
        const int device = tp.devices[threadTpRank];
        bool canSparse = graph != nullptr && allVerifying && !nativeSampled && width >= capacity &&
            logits.dims.back() == width && logits.Count(0) == uint64_t(rows) * width;
        std::vector<Q4CudaTopKRow> topkInputs;
        if (canSparse) topkInputs.reserve(rows);
        for (size_t i = 0; i < frames.size() && canSparse; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            const bool greedy = cfg.IsSimpleGreedy();
            const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
            const int reserved = f.CandidateMaskSize(false);
            if (cfg.output_logits || (!greedy && (cfg.top_k <= 0 || cfg.top_k > capacity - reserved || !f.verificationAccepted)) ||
                !std::isfinite(inv) || inv <= 0.0f || std::fabs(cfg.repeat_penalty - 1.0f) > 1e-6f ||
                cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty()) {
                canSparse = false;
                break;
            }
            for (int r = 0; r < commonSeq; ++r) {
                topkInputs.push_back({static_cast<const float *>(logits.cudaData) + size_t(starts[i] + r) * width, inv});
            }
        }
        const size_t scratchBytes = canSparse ? Q4CudaLogitsTopKWorkspaceBytes(rows, width) : 0;
        const size_t candCount = size_t(rows) * capacity;
        auto *sampling = graph ? &graph->Sampling() : nullptr;
        canSparse = canSparse && sampling != nullptr && scratchBytes > 0 && (scratchBytes + 3) / 4 <= INT_MAX &&
            candCount <= INT_MAX / 2 &&
            Qwen4PrepareDecodeGraphWorkspace(sampling->scratch, INT32, {int((scratchBytes + 3) / 4)}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(sampling->candidates, INT32, {int(candCount * 2)}, device);

        bool sparseDone = false;
        bool logitsMaterialized = !(graph && graph->inGraphTopKBounded);
        auto ensureMaterializedLogits = [&]() {
            if (!logitsMaterialized) {
                Qwen4CudaDeviceGuard vguard({device});
                ProjectTargetLogits(graph->layers[block_cnt - 1].readInput, logits, allVerifying);
                logitsMaterialized = true;
            }
        };
        const bool doSparse = ThreadTpAllTrue(canSparse);
        if (doSparse || ThreadTpAllTrue(allVerifying)) {
            if (doSparse) {
                Qwen4CudaDeviceGuard vguard({device});
                bool usedInGraphTopK = false;
                auto &igSampling = graph->Sampling();
                if (graph && graph->inGraphTopKValid && graph->inGraphTopKRows == rows &&
                    graph->inGraphTopKWidth == width && graph->inGraphTopKInv == 1.0f &&
                    igSampling.pinnedHost &&
                    igSampling.pinnedBytes >= candCount * sizeof(Q4CudaTopKCandidate)) {
                    bool match = true;
                    for (size_t i = 0; i < frames.size() && match; ++i) {
                        const auto &cfg = frames[i]->work->generationConfig;
                        const bool greedy = cfg.IsSimpleGreedy();
                        const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
                        const int needCert = (greedy ? 1 : cfg.top_k) + frames[i]->work->CandidateMaskSize(true);
                        const int available = graph->inGraphTopKBounded ? capacity - 2 : capacity;
                        if (needCert > available || !std::isfinite(inv) || inv <= 0.0f) {
                            match = false;
                        }
                    }
                    usedInGraphTopK = match;
                }
                bool usedInGraphAll = ThreadTpAllTrue(usedInGraphTopK);
                bool commitPlanPrepared = false;
                for (int sparseAttempt = 0; sparseAttempt < 2 && !sparseDone; ++sparseAttempt) {
                bool okTopK = false;
                std::vector<Q4CudaTopKCandidate> fallbackHost;
                if (usedInGraphAll) {
                    for (size_t i = 0; i < frames.size(); ++i) {
                        auto &f = *frames[i]->work;
                        if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                        if (!commitPlanPrepared && f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    }
                    commitPlanPrepared = true;
                    if (graph->inGraphTopKEventValid && graph->inGraphTopKReadyEvent) {
                        for (int sp = 0; !Q4CudaEventComplete(graph->inGraphTopKReadyEvent); ++sp) {
                            if (sp > 2000000) { Q4CudaEventSynchronize(graph->inGraphTopKReadyEvent); break; }
#if defined(__x86_64__) || defined(_M_X64)
                            for (int p = 0; p < 32; ++p) _mm_pause();
#endif
                        }
                    } else {
                        Q4CudaSyncCurrentThreadStream();
                    }
                    bool localCertified = true;
                    auto *igHost = static_cast<Q4CudaTopKCandidate *>(igSampling.pinnedHost);
                    if (graph->inGraphTopKBounded) {
                        for (int r = 0; r < rows; ++r) {
                            if (igHost[size_t(r) * capacity + capacity - 1].token != -3) {
                                localCertified = false;
                                break;
                            }
                        }
                    }
                    if (ThreadTpAllTrue(localCertified)) {
                        if (!tp.hasDFlash) qwen4DeferredPleCommit.Flush();
                        tp.verifyTopKHostPtrs[threadTpRank] = igHost;
                        tp.verifyTopKBaseOffsets[threadTpRank] = range.first;
                        okTopK = true;
                    } else {
                        usedInGraphAll = false;
                    }
                }
                if (!okTopK) {
                ensureMaterializedLogits();
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    // Rank zero handles the thinking boundary after merging the sparse candidates.
                    f.MaskMinimumLogits(static_cast<float *>(logits.cudaData) + size_t(starts[i]) * width,
                                        width, range.first);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                }
                auto *selected = static_cast<Q4CudaTopKCandidate *>(sampling->candidates.cudaData);
                okTopK = Q4CudaLogitsTopK(topkInputs.data(), rows, width, selected,
                    sampling->scratch.cudaData, scratchBytes);
                if (okTopK) {
                    static thread_local BatchGraph::PinnedBuffer pinnedHost;
                    const size_t copyBytes = candCount * sizeof(Q4CudaTopKCandidate);
                    auto *hostPtr = static_cast<Q4CudaTopKCandidate *>(pinnedHost.EnsurePinnedHost(copyBytes));
                    if (hostPtr && Q4CudaCopyFromDeviceToHostAsyncCurrentThread(hostPtr, selected, copyBytes)) {
                        if (!commitPlanPrepared) {
                            for (size_t i = 0; i < frames.size(); ++i) {
                                auto &f = *frames[i]->work;
                                if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                            }
                            commitPlanPrepared = true;
                        }
                        Q4CudaSyncCurrentThreadStream();
                        if (!tp.hasDFlash) qwen4DeferredPleCommit.Flush();
                    } else {
                        if (!commitPlanPrepared) {
                            for (size_t i = 0; i < frames.size(); ++i) {
                                auto &f = *frames[i]->work;
                                if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                            }
                            commitPlanPrepared = true;
                        }
                        fallbackHost.resize(candCount);
                        Q4CudaCopyFromDeviceToHost(fallbackHost.data(), selected, copyBytes);
                        hostPtr = fallbackHost.data();
                        if (!tp.hasDFlash) qwen4DeferredPleCommit.Flush();
                    }
                    {
                        tp.verifyTopKHostPtrs[threadTpRank] = hostPtr;
                        tp.verifyTopKBaseOffsets[threadTpRank] = range.first;
                    }
                } else {
                    if (!commitPlanPrepared) {
                        for (size_t i = 0; i < frames.size(); ++i) {
                            auto &f = *frames[i]->work;
                            if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                        }
                        commitPlanPrepared = true;
                    }
                    qwen4DeferredPleCommit.Flush();
                }
                }
                if (ThreadTpAllTrue(okTopK)) {
                    if (threadTpRank == 0) {
                        bool exactOk = true;
                        bool allAsyncSynced = tp.sharedAsyncActive && !frames.empty();
                        tp.sharedProposalsSynced = false;
                        tp.sharedMaterializedProposals.resize(frames.size());
                        tp.sharedVerifiedTokens.assign(frames.size(), std::vector<int>(commonSeq, -1));
                        tp.sharedAcceptedFlags.assign(frames.size(), {});
                        static thread_local std::mt19937_64 tpRng([] {
                            std::random_device rd;
                            return (uint64_t(rd()) << 32) ^ uint64_t(rd());
                        }());
                        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                        static thread_local std::vector<std::pair<float, int>> merged;
                        if (merged.capacity() < size_t(worldSize) * capacity) {
                            merged.reserve(size_t(worldSize) * capacity);
                        }
                        const int draftTokens = commonSeq - 1;
                        const int selectorTopK = dflash ? dflash->SelectorTopK() : 0;

                        for (size_t b = 0; b < frames.size() && exactOk; ++b) {
                            const auto &f = *frames[b]->work;
                            const auto &cfg = f.generationConfig;
                            const int minRows = usedInGraphAll ? f.MinOutputRows() : 0;
                            auto isMasked = [&](int step, int tok) { return f.MaskedCandidate(step, tok, minRows); };
                            if (cfg.IsSimpleGreedy()) {
                                allAsyncSynced = false;
                                for (int step = 0; step < commonSeq; ++step) {
                                    const size_t rIdx = size_t(starts[b] + step) * capacity;
                                    int bestTok = -1;
                                    float bestScore = -std::numeric_limits<float>::infinity();
                                    bool tied = false;
                                    for (int r = 0; r < worldSize; ++r) {
                                        const auto *shard = tp.verifyTopKHostPtrs[r] + rIdx;
                                        const int baseTok = tp.verifyTopKBaseOffsets[r];
                                        int j = 0;
                                        while (j < capacity && shard[j].token >= 0 && isMasked(step, baseTok + shard[j].token)) ++j;
                                        if (j >= capacity || shard[j].token < 0) { exactOk = false; break; }
                                        if (shard[j].score > bestScore || bestTok < 0) {
                                            bestTok = baseTok + shard[j].token;
                                            bestScore = shard[j].score;
                                            int j2 = j + 1;
                                            while (j2 < capacity && shard[j2].token >= 0 && isMasked(step, baseTok + shard[j2].token)) ++j2;
                                            tied = j2 < capacity && shard[j2].token >= 0 && shard[j2].score == bestScore;
                                        } else if (shard[j].score == bestScore) {
                                            tied = true;
                                        }
                                    }
                                    // The dense argmax has its own tie order. Replay it for ambiguous rows.
                                    if (!exactOk || bestTok < 0 || tied) { exactOk = false; break; }
                                    if (usedInGraphAll && graph->inGraphTopKBounded) {
                                        float maxPrunedUb = -std::numeric_limits<float>::infinity();
                                        for (int r = 0; r < worldSize; ++r) {
                                            const auto &meta = tp.verifyTopKHostPtrs[r][rIdx + capacity - 1];
                                            if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                                            maxPrunedUb = std::max(maxPrunedUb, meta.score);
                                        }
                                        if (!exactOk || bestScore < maxPrunedUb + 1e-3f) { exactOk = false; break; }
                                    }
                                    tp.sharedVerifiedTokens[b][step] = bestTok;
                                }
                            } else {
                                auto &q = f.requestState->mtpState->dflashSession->proposal;
                                if (dflash) {
                                    auto &session = *f.requestState->mtpState->dflashSession;
                                    const auto pv = dflash->PendingProposal(session);
                                    if (pv.pending) {
                                        if (Qwen4ReadDraftPrefix(pv, draftTokens, selectorTopK, session,
                                                                 f.hostInputTokens, true)) {
                                            tp.sharedMaterializedProposals[b] = q.proposalTokens;
                                        } else {
                                            allAsyncSynced = false;
                                            exactOk = false;
                                            break;
                                        }
                                    } else {
                                        allAsyncSynced = false;
                                    }
                                } else {
                                    allAsyncSynced = false;
                                }
                                if (selectorTopK <= 0 || q.proposalTokens.size() < size_t(draftTokens) ||
                                    q.proposalCandidateIds.size() < size_t(draftTokens) * selectorTopK ||
                                    q.proposalCandidateProbs.size() != q.proposalCandidateIds.size() ||
                                    !std::equal(q.proposalTokens.begin(), q.proposalTokens.begin() + draftTokens, f.hostInputTokens->begin() + 1)) {
                                    exactOk = false;
                                    break;
                                }
                                const int k = std::max(1, std::min(cfg.top_k, capacity));
                                const float topP = std::max(1.0e-6f, std::min(1.0f, cfg.top_p));
                                const float scoreScale = usedInGraphAll ? (1.0f / cfg.temperature) : 1.0f;
                                auto scaledScore = [scoreScale](float raw) -> float {
                                    return scoreScale == 1.0f ? raw : (raw * scoreScale);
                                };
                                int keptCount[32];
                                int keptTok[32][Q4CudaLogitsTopKCapacity];
                                float keptProb[32][Q4CudaLogitsTopKCapacity];

                                const int maskedCount = f.CandidateMaskSize(usedInGraphAll);
                                const int perShardScan = std::min(capacity, k + maskedCount + 4);
                                const bool orderedShards = (worldSize == 4 &&
                                    tp.verifyTopKBaseOffsets[0] < tp.verifyTopKBaseOffsets[1] &&
                                    tp.verifyTopKBaseOffsets[1] < tp.verifyTopKBaseOffsets[2] &&
                                    tp.verifyTopKBaseOffsets[2] < tp.verifyTopKBaseOffsets[3]);
                                for (int step = 0; step < commonSeq; ++step) {
                                    const size_t rIdx = size_t(starts[b] + step) * capacity;
                                    if (orderedShards) {
                                        // Exact 4-way merge over 4 already-sorted shards (picks ~20 items vs 96-elem partial_sort!)
                                        const Q4CudaTopKCandidate *sh[4] = {
                                            tp.verifyTopKHostPtrs[0] + rIdx,
                                            tp.verifyTopKHostPtrs[1] + rIdx,
                                            tp.verifyTopKHostPtrs[2] + rIdx,
                                            tp.verifyTopKHostPtrs[3] + rIdx
                                        };
                                        int pos[4] = {0, 0, 0, 0};
                                        float mScore[Q4CudaLogitsTopKCapacity];
                                        int mTok[Q4CudaLogitsTopKCapacity];
                                        int validK = 0;
                                        float cutS = -std::numeric_limits<float>::infinity();
                                        bool tieOverflow = false;
                                        while (true) {
                                            int bestR = -1;
                                            float bestS = -std::numeric_limits<float>::infinity();
                                            for (int r = 0; r < 4; ++r) {
                                                while (pos[r] < capacity && sh[r][pos[r]].token >= 0 &&
                                                       isMasked(step, tp.verifyTopKBaseOffsets[r] + sh[r][pos[r]].token)) {
                                                    ++pos[r];
                                                }
                                                const int p = pos[r];
                                                if (p >= capacity) continue;
                                                const auto &c = sh[r][p];
                                                const float cs = scaledScore(c.score);
                                                if (c.token < 0 || !std::isfinite(cs)) continue;
                                                if (bestR < 0 || cs > bestS) {
                                                    bestR = r;
                                                    bestS = cs;
                                                }
                                            }
                                            if (bestR < 0) break;
                                            if (validK >= k && bestS < cutS) break;
                                            if (validK >= capacity) { tieOverflow = true; break; }
                                            mScore[validK] = bestS;
                                            mTok[validK] = tp.verifyTopKBaseOffsets[bestR] + sh[bestR][pos[bestR]].token;
                                            ++pos[bestR];
                                            ++validK;
                                            if (validK == k) cutS = bestS;
                                        }
                                        // Check if any shard exhausted its capacity at a score >= cutS (potential hidden tie beyond capacity)
                                        if (!tieOverflow) {
                                            for (int r = 0; r < 4; ++r) {
                                                if (pos[r] >= capacity && sh[r][capacity - 1].token >= 0 &&
                                                    scaledScore(sh[r][capacity - 1].score) >= cutS) {
                                                    tieOverflow = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (tieOverflow || validK < k) { exactOk = false; break; }
                                        if (usedInGraphAll && graph->inGraphTopKBounded) {
                                            float maxPrunedUb = -std::numeric_limits<float>::infinity();
                                            for (int r = 0; r < worldSize; ++r) {
                                                const auto &meta = tp.verifyTopKHostPtrs[r][rIdx + capacity - 1];
                                                if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                                                maxPrunedUb = std::max(maxPrunedUb, scaledScore(meta.score));
                                            }
                                            if (!exactOk || cutS < maxPrunedUb + 1e-3f * scoreScale) { exactOk = false; break; }
                                        }
                                        const float maxS = mScore[0];
                                        if (!std::isfinite(maxS) || !std::isfinite(cutS)) { exactOk = false; break; }
                                        for (int i = 0; i < validK; ++i) keptTok[step][i] = mTok[i];
                                        keptCount[step] = q4core::dflash::FilterTopP(validK, topP,
                                            [&](int i) { return mScore[i]; }, keptProb[step]);
                                        if (!keptCount[step]) { exactOk = false; break; }
                                        continue;
                                    }
                                    merged.clear();
                                    for (int r = 0; r < worldSize; ++r) {
                                        {
                                            const auto *sh = tp.verifyTopKHostPtrs[r] + rIdx;
                                            const int baseTok = tp.verifyTopKBaseOffsets[r];
                                            int limit = perShardScan;
                                            if (k > 0 && k < capacity && limit < capacity) {
                                                const float kthScore = scaledScore(sh[std::min(capacity - 1, k + maskedCount - 1)].score);
                                                while (limit < capacity && scaledScore(sh[limit].score) == kthScore) ++limit;
                                            }
                                            for (int j = 0; j < limit; ++j) {
                                                const auto &c = sh[j];
                                                const float cs = scaledScore(c.score);
                                                if (c.token >= 0 && std::isfinite(cs) && !isMasked(step, baseTok + c.token)) {
                                                    merged.emplace_back(cs, baseTok + c.token);
                                                }
                                            }
                                        }
                                    }
                                    if (int(merged.size()) < k) { exactOk = false; break; }
                                    const int sortN = std::min(int(merged.size()), capacity);
                                    std::partial_sort(merged.begin(), merged.begin() + sortN, merged.end(),
                                        [](const auto &a, const auto &b) {
                                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                                        });
                                    if (sortN == capacity && !(merged[k - 1].first > merged[capacity - 1].first)) {
                                        exactOk = false; break;
                                    }
                                    const float maxS = merged[0].first;
                                    const float cutS = merged[k - 1].first;
                                    if (usedInGraphAll && graph->inGraphTopKBounded) {
                                        float maxPrunedUb = -std::numeric_limits<float>::infinity();
                                        for (int r = 0; r < worldSize; ++r) {
                                            const auto &meta = tp.verifyTopKHostPtrs[r][rIdx + capacity - 1];
                                            if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                                            maxPrunedUb = std::max(maxPrunedUb, scaledScore(meta.score));
                                        }
                                        if (!exactOk || cutS < maxPrunedUb + 1e-3f * scoreScale) { exactOk = false; break; }
                                    }
                                    if (!std::isfinite(maxS) || !std::isfinite(cutS)) { exactOk = false; break; }
                                    int validK = k;
                                    while (validK < sortN && merged[validK].first == cutS) ++validK;
                                    for (int i = 0; i < validK; ++i) keptTok[step][i] = merged[i].second;
                                    keptCount[step] = q4core::dflash::FilterTopP(validK, topP,
                                        [&](int i) { return merged[i].first; }, keptProb[step]);
                                    if (!keptCount[step]) { exactOk = false; break; }
                                }
                                if (!exactOk) break;
                                const int length = q4core::dflash::RejectProposals(draftTokens, selectorTopK,
                                    q.proposalTokens.data(), q.proposalCandidateIds.data(),
                                    q.proposalCandidateProbs.data(), keptCount, keptTok, keptProb,
                                    tp.sharedVerifiedTokens[b].data(), [&]() { return uniform(tpRng); });
                                tp.sharedAcceptedFlags[b].assign(draftTokens, 0);
                                std::fill_n(tp.sharedAcceptedFlags[b].begin(), length, 1);
                            }
                        }
                        tp.sharedProposalsSynced = exactOk && allAsyncSynced;
                        tp.votes[0] = exactOk ? 1 : 0;
                    }
                    tp.Barrier();
                    if (tp.votes[0] != 0) {
                        for (size_t b = 0; b < frames.size(); ++b) {
                            auto &f = *frames[b]->work;
                            *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                            if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                                *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                            }
                            f.verificationPrecomputed = true;
                        }
                        sparseDone = true;
                    } else if (usedInGraphAll && graph->inGraphTopKBounded && sparseAttempt == 0) {
                        // Retry with exact dense Top-K before falling back to full GatherLogits.
                        usedInGraphAll = false;
                        continue;
                    }
                }
                break;
                }
            }
            if (!sparseDone) {
                ensureMaterializedLogits();
                qwen4DeferredPleCommit.Flush();
                std::function<bool()> verifyCandidates;
                // Prepare the per-lane rollback descriptors while the target
                // graph is running, before GatherLogits waits on the peers.
                if (nativeSampled) {
                    for (auto *frame : frames) {
                        auto &f = *frame->work;
                        if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    }
                    if (tp.peerMtp && frames.size() == 1)
                        verifyCandidates = tp.PrepareShardVerification(threadTpRank, *frames.front()->work, graph, logits, rows);
                }
                tp.GatherLogits(threadTpRank, logits, [&] {
                    tp.sharedVerifiedTokens.assign(frames.size(), std::vector<int>(commonSeq, -1));
                    tp.sharedAcceptedFlags.assign(frames.size(), {});
                    for (size_t i = 0; i < frames.size(); ++i) {
                        frames[i]->work->MaskVerificationLogits(
                            static_cast<float *>(tp.gatheredLogits.cudaData) + size_t(starts[i]) * tp.vocabSize,
                            tp.vocabSize);
                    }
                    if (nativeSampled) {
                        std::vector<ForwardWorkspace*> lanes;
                        for (auto *frame : frames) lanes.push_back(frame->work.get());
                        VerifyNativeMtpLogits(lanes, tp.gatheredLogits);
                        for (size_t i = 0; i < lanes.size(); ++i) {
                            tp.sharedVerifiedTokens[i] = *lanes[i]->allVerificationTokens;
                            tp.sharedAcceptedFlags[i] = *lanes[i]->verificationAccepted;
                        }
                    } else if (allSampled) {
                        std::vector<const QwenDFlashSession*> vSessions(frames.size());
                        std::vector<const std::vector<int>*> vInputs(frames.size());
                        std::vector<const GenerationConfig*> vConfigs(frames.size());
                        std::vector<std::vector<int>*> vOuts(frames.size());
                        std::vector<std::vector<unsigned char>*> vAccs(frames.size());
                        for (size_t i = 0; i < frames.size(); ++i) {
                            auto &f = *frames[i]->work;
                            vSessions[i] = f.requestState->mtpState->dflashSession.get();
                            vInputs[i] = f.hostInputTokens;
                            vConfigs[i] = &f.generationConfig;
                            vOuts[i] = &tp.sharedVerifiedTokens[i];
                            vAccs[i] = &tp.sharedAcceptedFlags[i];
                        }
                        dflash->VerifyBatch(vSessions, tp.gatheredLogits, vInputs, vConfigs, vOuts, vAccs);
                    } else {
                        for (size_t i = 0; i < frames.size(); ++i) {
                            auto &f = *frames[i]->work;
                            Data slice;
                            Qwen4BatchView(slice, tp.gatheredLogits, starts[i], commonSeq);
                            if (f.generationConfig.IsSimpleGreedy()) {
                                Data top;
                                TopK(slice, top, 1);
                                top.ToDevice(CPU);
                                const float *vals = reinterpret_cast<const float *>(top.cpuData);
                                for (int r = 0; r < commonSeq; ++r)
                                    tp.sharedVerifiedTokens[i][r] = int(vals[r * 2] + 1e-3f);
                            } else {
                                dflash->Verify(*f.requestState->mtpState->dflashSession, slice,
                                    *f.hostInputTokens, f.generationConfig,
                                    tp.sharedVerifiedTokens[i], tp.sharedAcceptedFlags[i]);
                            }
                        }
                    }
                }, verifyCandidates);
                for (size_t b = 0; b < frames.size(); ++b) {
                    auto &f = *frames[b]->work;
                    if (!nativeSampled && f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                    *f.allVerificationTokens = tp.sharedVerifiedTokens[b];
                    if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                        *f.verificationAccepted = tp.sharedAcceptedFlags[b];
                    }
                    f.verificationPrecomputed = true;
                }
                tp.Barrier();
            }
        } else {
            ensureMaterializedLogits();
        }
    } else if (graph && graph->inGraphTopKBounded && logits.dataDevice == CUDA && logits.cudaData) {
        bool singleSparseDone = false;
        if (!threadTpOwner && graph->inGraphTopKValid && !frames.empty() &&
            frames.front()->work->verificationCapture && !Qwen4TensorDumpDirectory()) {
            const int commonSeq = frames[0]->work->inputIds.dims[1];
            const int capacity = Q4CudaLogitsTopKCapacity;
            const int width = graph->inGraphTopKWidth;
            auto &igSampling = graph->Sampling();
            bool canSingleSparse = (commonSeq > 1 && commonSeq <= 32 &&
                rows == int(frames.size()) * commonSeq &&
                graph->inGraphTopKRows == rows && width >= capacity &&
                logits.dims.back() == width && igSampling.pinnedHost != nullptr &&
                igSampling.pinnedBytes >= size_t(rows) * capacity * sizeof(Q4CudaTopKCandidate));
            for (size_t b = 0; b < frames.size() && canSingleSparse; ++b) {
                const auto &f = *frames[b]->work;
                const auto &cfg = f.generationConfig;
                const bool greedy = cfg.IsSimpleGreedy();
                const float inv = greedy ? 1.0f : (1.0f / cfg.temperature);
                if (f.inputIds.dims[1] != commonSeq || starts[b] != int(b) * commonSeq ||
                    !f.allVerificationTokens || !f.hostInputTokens || int(f.hostInputTokens->size()) != commonSeq ||
                    !f.requestState || !f.requestState->mtpState ||
                    cfg.output_logits || !std::isfinite(inv) || inv <= 0.0f ||
                    std::fabs(cfg.repeat_penalty - 1.0f) > 1e-6f ||
                    cfg.tool_call_token_mask || !cfg.tool_call_allowed_token_ids.empty() ||
                    (!greedy && (cfg.top_k <= 0 || cfg.top_k > capacity || !f.verificationAccepted ||
                                 !dflash || !f.requestState->mtpState->dflashSession))) {
                    canSingleSparse = false;
                }
            }
            if (canSingleSparse) {
                Qwen4CudaDeviceGuard vguard({graph->device});
                for (size_t b = 0; b < frames.size(); ++b) {
                    auto &f = *frames[b]->work;
                    if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                }
                if (graph->inGraphTopKEventValid && graph->inGraphTopKReadyEvent) {
                    Q4CudaEventSynchronize(graph->inGraphTopKReadyEvent);
                } else {
                    Q4CudaSyncCurrentThreadStream();
                }
                const auto *hostCands = static_cast<const Q4CudaTopKCandidate *>(igSampling.pinnedHost);
                bool exactOk = true;
                std::vector<std::vector<int>> verifiedToks(frames.size(), std::vector<int>(commonSeq, -1));
                std::vector<std::vector<unsigned char>> acceptedFlags(frames.size());
                static thread_local std::mt19937_64 s1Rng([] {
                    std::random_device rd;
                    return (uint64_t(rd()) << 32) ^ uint64_t(rd());
                }());
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                const int draftTokens = commonSeq - 1;
                const int selectorTopK = dflash ? dflash->SelectorTopK() : 0;
                for (size_t b = 0; b < frames.size() && exactOk; ++b) {
                    const auto &f = *frames[b]->work;
                    const auto &cfg = f.generationConfig;
                    const int minRows = f.MinOutputRows();
                    auto isMasked = [&](int step, int tok) { return f.MaskedCandidate(step, tok, minRows); };
                    if (cfg.IsSimpleGreedy()) {
                        for (int step = 0; step < commonSeq; ++step) {
                            const size_t rIdx = size_t(starts[b] + step) * capacity;
                            const auto *sh = hostCands + rIdx;
                            int j = 0;
                            while (j < capacity - 1 && sh[j].token >= 0 && isMasked(step, sh[j].token)) ++j;
                            if (j >= capacity - 1 || sh[j].token < 0 || !std::isfinite(sh[j].score)) { exactOk = false; break; }
                            const int bestTok = sh[j].token;
                            const float bestScore = sh[j].score;
                            int j2 = j + 1;
                            while (j2 < capacity - 1 && sh[j2].token >= 0 && isMasked(step, sh[j2].token)) ++j2;
                            const bool tied = (j2 < capacity - 1 && sh[j2].token >= 0 && sh[j2].score == bestScore);
                            const auto &meta = sh[capacity - 1];
                            if (tied || meta.token != -3 || !std::isfinite(meta.score) ||
                                bestScore < meta.score + 1e-3f) { exactOk = false; break; }
                            verifiedToks[b][step] = bestTok;
                        }
                    } else {
                        auto &q = f.requestState->mtpState->dflashSession->proposal;
                        if (dflash) {
                            auto &session = *f.requestState->mtpState->dflashSession;
                            const auto pv = dflash->PendingProposal(session);
                            if (pv.pending && !Qwen4ReadDraftPrefix(pv, draftTokens, selectorTopK, session,
                                                                   f.hostInputTokens, false)) {
                                exactOk = false;
                                break;
                            }
                        }
                        if (selectorTopK <= 0 || q.proposalTokens.size() < size_t(draftTokens) ||
                            q.proposalCandidateIds.size() < size_t(draftTokens) * selectorTopK ||
                            q.proposalCandidateProbs.size() != q.proposalCandidateIds.size() ||
                            !std::equal(q.proposalTokens.begin(), q.proposalTokens.begin() + draftTokens, f.hostInputTokens->begin() + 1)) {
                            exactOk = false;
                            break;
                        }
                        const int k = std::max(1, std::min(cfg.top_k, capacity - 1));
                        const float topP = std::max(1.0e-6f, std::min(1.0f, cfg.top_p));
                        const float scoreScale = 1.0f / cfg.temperature;
                        int keptCount[32];
                        int keptTok[32][Q4CudaLogitsTopKCapacity];
                        float keptProb[32][Q4CudaLogitsTopKCapacity];
                        for (int step = 0; step < commonSeq; ++step) {
                            const size_t rIdx = size_t(starts[b] + step) * capacity;
                            const auto *sh = hostCands + rIdx;
                            const auto &meta = sh[capacity - 1];
                            if (meta.token != -3 || !std::isfinite(meta.score)) { exactOk = false; break; }
                            float mScore[Q4CudaLogitsTopKCapacity];
                            int mTok[Q4CudaLogitsTopKCapacity];
                            int validK = 0;
                            float cutS = -std::numeric_limits<float>::infinity();
                            bool tieOverflow = false;
                            for (int j = 0; j < capacity - 1; ++j) {
                                const auto &c = sh[j];
                                if (c.token < 0) break;
                                if (isMasked(step, c.token)) continue;
                                const float cs = c.score * scoreScale;
                                if (!std::isfinite(cs)) continue;
                                if (validK >= k && cs < cutS) break;
                                if (validK >= capacity - 1) { tieOverflow = true; break; }
                                mScore[validK] = cs;
                                mTok[validK] = c.token;
                                ++validK;
                                if (validK == k) cutS = cs;
                            }
                            if (tieOverflow || validK < k || !std::isfinite(mScore[0]) || !std::isfinite(cutS) ||
                                cutS < meta.score * scoreScale + 1e-3f * scoreScale) {
                                exactOk = false;
                                break;
                            }
                            for (int i = 0; i < validK; ++i) keptTok[step][i] = mTok[i];
                            keptCount[step] = q4core::dflash::FilterTopP(validK, topP,
                                [&](int i) { return mScore[i]; }, keptProb[step]);
                            if (!keptCount[step]) { exactOk = false; break; }
                        }
                        if (!exactOk) break;
                        const int length = q4core::dflash::RejectProposals(draftTokens, selectorTopK,
                            q.proposalTokens.data(), q.proposalCandidateIds.data(),
                            q.proposalCandidateProbs.data(), keptCount, keptTok, keptProb,
                            verifiedToks[b].data(), [&]() { return uniform(s1Rng); });
                        acceptedFlags[b].assign(draftTokens, 0);
                        std::fill_n(acceptedFlags[b].begin(), length, 1);
                    }
                }
                if (exactOk) {
                    for (size_t b = 0; b < frames.size(); ++b) {
                        auto &f = *frames[b]->work;
                        *f.allVerificationTokens = std::move(verifiedToks[b]);
                        if (f.verificationAccepted && !f.generationConfig.IsSimpleGreedy()) {
                            *f.verificationAccepted = std::move(acceptedFlags[b]);
                        }
                        f.verificationPrecomputed = true;
                    }
                    singleSparseDone = true;
                }
            }
        }
        if (!singleSparseDone) {
            Qwen4CudaDeviceGuard vguard({graph->device});
            ProjectTargetLogits(graph->layers[block_cnt - 1].readInput, logits, false);
        }
    }
    if (!(threadTpOwner && threadTpOwner->hasDFlash)) qwen4DeferredPleCommit.Flush();
    if (!threadTpOwner && frames.size() > 1 &&
        logits.dataDevice == CUDA && logits.dataType == FLOAT32 && !logits.multiDeviceData &&
        logits.cudaData != nullptr && !logits.dims.empty() && logits.dims.back() > 0 &&
        !Qwen4TensorDumpDirectory()) {
        const int commonSeq = frames[0]->work->inputIds.dims[1];
        bool canBatchVerify = commonSeq > 1 && logits.Count(0) == uint64_t(rows) * logits.dims.back() &&
            rows == int(frames.size()) * commonSeq;
        for (size_t i = 0; i < frames.size() && canBatchVerify; ++i) {
            const auto &f = *frames[i]->work;
            const auto &cfg = f.generationConfig;
            // A certified candidate set has already completed rejection sampling.
            // Its full logits buffer was intentionally never materialized.
            if (f.verificationPrecomputed || f.inputIds.dims[1] != commonSeq || starts[i] != int(i) * commonSeq ||
                commonSeq > 32 ||
                !f.allVerificationTokens || !f.verificationAccepted || !f.hostInputTokens ||
                int(f.hostInputTokens->size()) != commonSeq || cfg.IsSimpleGreedy() ||
                cfg.output_logits ||
                cfg.repeat_penalty != 1.0f || cfg.tool_call_token_mask ||
                !cfg.tool_call_allowed_token_ids.empty() ||
                !f.requestState || !f.requestState->mtpState ||
                (dflash && !f.requestState->mtpState->dflashSession)) {
                canBatchVerify = false;
            }
        }
        if (canBatchVerify) {
            const int vdev = logits.dataDeviceIds.empty() ? Q4CudaGetDevice() : logits.dataDeviceIds[0];
            Qwen4CudaDeviceGuard vguard({vdev});
            const int vocab = logits.dims.back();
            for (size_t i = 0; i < frames.size(); ++i) {
                frames[i]->work->MaskVerificationLogits(
                    static_cast<float *>(logits.cudaData) + size_t(starts[i]) * vocab, vocab);
            }
            auto prepareCommit = [&] {
                for (auto *frame : frames) {
                    auto &f = *frame->work;
                    if (f.verificationCapture) PrepareTargetCommitPlan(f.pastKeyValues, *f.verificationCapture);
                    if (f.samplingSubmitted) { f.samplingSubmitted(); f.samplingSubmitted = {}; }
                }
            };
            if (dflash) {
                prepareCommit();
                std::vector<const QwenDFlashSession*> vSessions(frames.size());
                std::vector<const std::vector<int>*> vInputs(frames.size());
                std::vector<const GenerationConfig*> vConfigs(frames.size());
                std::vector<std::vector<int>*> vOuts(frames.size());
                std::vector<std::vector<unsigned char>*> vAccs(frames.size());
                for (size_t i = 0; i < frames.size(); ++i) {
                    auto &f = *frames[i]->work;
                    vSessions[i] = f.requestState->mtpState->dflashSession.get();
                    vInputs[i] = f.hostInputTokens;
                    vConfigs[i] = &f.generationConfig;
                    vOuts[i] = f.allVerificationTokens;
                    vAccs[i] = f.verificationAccepted;
                }
                dflash->VerifyBatch(vSessions, logits, vInputs, vConfigs, vOuts, vAccs);
            } else {
                std::vector<ForwardWorkspace*> lanes;
                lanes.reserve(frames.size());
                for (auto *frame : frames) lanes.push_back(frame->work.get());
                VerifyNativeMtpLogits(lanes, logits, prepareCommit);
            }
            for (auto *frame : frames) frame->work->verificationPrecomputed = true;
        }
    }
    std::vector<std::vector<int>> results;
    for (size_t i = 0; i < frames.size(); ++i) {
        auto &f = *frames[i]->work;
        const int sequence = f.inputIds.dims[1];
        if (graph) {
            // Each sampler owns its metadata and optional CPU copy. The graph
            // owns the CUDA allocation until all rows have been consumed;
            // sampling/resetting EOS cannot touch another request's slice.
            Qwen4BorrowCudaStorage(f.logits, logits);
            f.logits.cudaData = static_cast<uint8_t*>(logits.cudaData) +
                size_t(starts[i]) * logits.dims.back() * logits.unitSize;
            f.logits.expansionDims.clear();
            f.logits.Resize({1, sequence, logits.dims.back()});
            f.logits.expansionSize = f.logits.Count(0);
            f.logits.expansionBytes = f.logits.GetBytes();
        } else
        Split(logits, 1, starts[i], starts[i] + sequence, f.logits);
        if (f.targetMultiHidden) {
            // A single peer draft reads the verifier's persistent graph storage
            // before its next replay. Draft and target use separate graph pools.
            if (graph && graph->indirectVerify && threadTpOwner && threadTpOwner->peerMtp &&
                frames.size() == 1 && sequence == rows && starts[i] == 0 &&
                hidden[0].cudaDataBorrowed && hidden[0].dims[1] == sequence) {
                Qwen4BorrowCudaStorage(*f.targetMultiHidden, hidden[0]);
            } else
            Split(hidden[0], 1, starts[i], starts[i] + sequence, *f.targetMultiHidden);
        }
        // Share sampling/EOS handling without running a second projection.
        f.logitsReady = true;
        results.push_back(frames[i]->Finish());
        if (threadTpOwner && !threadTpOwner->hasDFlash && f.allVerificationTokens &&
            !f.generationConfig.IsSimpleGreedy() && !f.verificationPrecomputed) {
            threadTpOwner->ShareVerification(threadTpRank, *f.allVerificationTokens, *f.verificationAccepted);
            results.back().front() = f.allVerificationTokens->front();
        }
        f.samplingSubmitted = {};
    }
    return results;
}

} // namespace q4core
