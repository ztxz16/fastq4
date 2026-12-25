#include "utils/hybrid_expert_order.h"
#include "qwen4_exp_batch_state.h"

namespace q4core {
AdaptiveDraftWindow *Qwen4ExpModel::DraftWindow(int batch) {
    const int limit = KvMemLookahead();
    if (limit <= 1) return nullptr;
    if (!servingBatchState) servingBatchState = std::make_shared<RequestBatchState>();
    auto &window = servingBatchState->draftWindows[batch];
    window.Reset(limit, batch);
    return &window;
}

void Qwen4ExpModel::ForwardMtpBatch(const std::vector<BatchedRequest*> &requests,
                                    const std::function<void()> &publishKv) {
    Qwen4ForwardScope dispatch;
    // A mixed batch shares the verification kernels. Preserve greedy order
    // for the whole batch if any request needs it.
    const bool ordered = std::any_of(requests.begin(), requests.end(), [](const auto *r) {
        return Qwen4NeedsOrderedDecode(*r->config);
    });
    qwen4::Sm75ReductionScope reductions(ordered);
    HybridExpertOrder expertOrder(ordered);
    const bool persistent = std::all_of(requests.begin(), requests.end(),
        [](const auto *r) { return r->state->servingSlot != nullptr; });
    auto &pool = persistent || threadTpRank >= 0 || (servingCache != nullptr)
        ? servingBatchState : requests.front()->state->batchState;
    if (!pool) pool = std::make_shared<RequestBatchState>();
    auto batchState = pool;
    for (auto *r : requests) r->state->batchState = batchState;
    if (kvMemConfig.enabled && maxBatch > 1 && UsesNativeMtpServingGraphs())
        batchState->RetainTieredBatch(requests.size());
    // All frames are stack-like RAII scopes. Destroy in reverse construction
    // order, including on exceptions, to restore thread-local dispatch state.
    struct Frames {
        std::vector<std::unique_ptr<ForwardState>> owned;
        ~Frames() { while (!owned.empty()) owned.pop_back(); }
    } storage;
    std::vector<ForwardState*> frames;
    std::vector<BatchedRequest*> drafts;
    std::vector<bool> usedAsyncProposal(requests.size(), false);
    std::vector<DFlashDeviceProposalView> asyncViews(requests.size());
    std::set<void *> waitedProposalEvents;
    bool adaptive;
    const float minP = DraftMinProbability(&adaptive);
    const bool blockDraft = HasDFlashDraft();
    auto *window = adaptive && std::all_of(requests.begin(), requests.end(), [](const auto *r) {
        return r->verify && !r->config->IsSimpleGreedy();
    }) ? DraftWindow(int(requests.size())) : nullptr;
    const double verifyStart = window && threadTpRank <= 0 ? Qwen4DraftClock() : 0;
    if ((minP > 0.f || window) && (!attentionDpExpertGroup || !attentionDpExpertGroup->dpVerifyWave)) {
        // A common prefix keeps all lanes in a single rectangular verification
        // graph. Each position depends only on the preceding proposal prefix.
        int width = std::numeric_limits<int>::max();
        for (auto *r : requests) {
            if (!r->verify) continue;
            auto &mtp = *r->state->mtpState;
            width = ConfidentDrafts(mtp, width, minP, window && blockDraft ? &mtp.draftPeaks : nullptr);
        }
        if (window && blockDraft && threadTpRank <= 0 && std::all_of(requests.begin(), requests.end(),
                [&](const auto *r) { return int(r->state->mtpState->draftPeaks.size()) >= width; })) {
            width = window->BlockWidth(int(requests.size()), width, [&](int lane, int pos) {
                return requests[lane]->state->mtpState->draftPeaks[pos];
            });
        }
        if (threadTpOwner && threadTpOwner->hasDFlash && attentionDpRank < 0)
            width = threadTpOwner->BroadcastToken(threadTpRank, width);
        for (auto *r : requests) {
            if (r->verify) r->state->mtpState->proposals.resize(width);
        }
    }
    for (size_t i = 0; i < requests.size(); ++i) {
        auto *r = requests[i];
        r->tokens = Qwen4HostInts(r->input);
        r->positions = Qwen4HostInts(r->position);
        r->state->activeDeviceProposalTokens = nullptr;
        r->state->deferredPinnedPleAdvance = false;
        const bool pendingInput = threadTpOwner && threadTpOwner->peerMtp &&
            threadTpOwner->pendingDraft.slots[threadTpRank].owner != nullptr;
        if (pendingInput) {
            auto &p = threadTpOwner->pendingDraft;
            const auto &slot = p.slots[threadTpRank];
            Q4Check(r->verify && requests.size() == 1 && slot.owner == r->state->mtpState,
                "Qwen4 MTP pending proposal belongs to a different request.");
            Q4CudaCurrentThreadStreamWaitEvent(slot.done);
            if (threadTpRank != 0) Q4CudaCurrentThreadStreamWaitEvent(p.slots.front().done);
            r->state->activeDeviceProposalTokens = p.deviceTokens;
            r->state->activeDeviceProposalAnchor = r->tokens.front();
        }
        if (r->verify) {
            auto &mtp = *r->state->mtpState;
            // Capture the requested verifier prefix without shrinking the draft graph.
            if (servingCache && servingCache->preCapturingRows > 1) {
                const size_t width = servingCache->preCapturingRows - 1;
                if (mtp.proposals.size() > width) mtp.proposals.resize(width);
            }
            if (dflash && mtp.dflashSession) {
                auto pv = dflash->PendingProposal(*mtp.dflashSession);
                if (pv.pending) {
                    const bool okAsync = HasDeviceEmbedding() && !r->config->IsSimpleGreedy() &&
                        pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && pv.tokensCuda != nullptr &&
                        pv.hostTokens != nullptr && pv.hostIds != nullptr && pv.hostProbs != nullptr &&
                        pv.slots >= int(mtp.proposals.size());
                    if (okAsync) {
                        usedAsyncProposal[i] = true;
                        asyncViews[i] = pv;
                        asyncViews[i].slots = int(mtp.proposals.size());
                        if (pv.readyEvent && waitedProposalEvents.insert(pv.readyEvent).second) {
                            if (requests.size() == 1 && !qwen4DeferredAsyncProposalEvent) {
                                qwen4DeferredAsyncProposalEvent = pv.readyEvent;
                            } else {
                                Qwen4WaitDeferredAsyncProposalEvent();
                                Q4CudaCurrentThreadStreamWaitEvent(pv.readyEvent);
                            }
                        }
                        if (r->state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                            mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                        }
                        r->state->activeDeviceProposalTokens = pv.tokensCuda;
                        r->state->activeDeviceProposalAnchor = r->tokens.front();
                    } else {
                        if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->Synchronize();
                        dflash->MaterializePendingPrefix(*mtp.dflashSession, mtp.proposals);
                    }
                } else {
                    if (!mtp.proposals.empty() && mtp.proposals[0] < 0 &&
                        !mtp.dflashSession->proposal.proposalTokens.empty()) {
                        const auto &tokens = mtp.dflashSession->proposal.proposalTokens;
                        Q4Check(tokens.size() >= mtp.proposals.size(), "Incomplete DFlash token prefix.");
                        std::copy_n(tokens.begin(), mtp.proposals.size(), mtp.proposals.begin());
                    }
                }
            } else if (threadTpOwner && threadTpRank > 0 && threadTpOwner->sharedAsyncActive &&
                       i < threadTpOwner->sharedAsyncProposals.size() &&
                       threadTpOwner->sharedAsyncProposals[i].pending &&
                       !mtp.proposals.empty() && mtp.proposals[0] < 0) {
                const auto &spv = threadTpOwner->sharedAsyncProposals[i];
                const bool okPeerAsync = !r->config->IsSimpleGreedy() &&
                    spv.tokensCuda != nullptr && spv.slots >= int(mtp.proposals.size());
                if (okPeerAsync) {
                    usedAsyncProposal[i] = true;
                    if (spv.readyEvent && waitedProposalEvents.insert(spv.readyEvent).second) {
                        if (requests.size() == 1 && !qwen4DeferredAsyncProposalEvent) {
                            qwen4DeferredAsyncProposalEvent = spv.readyEvent;
                        } else {
                            Qwen4WaitDeferredAsyncProposalEvent();
                            Q4CudaCurrentThreadStreamWaitEvent(spv.readyEvent);
                        }
                    }
                    if (r->state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                    r->state->activeDeviceProposalTokens = spv.tokensCuda;
                    r->state->activeDeviceProposalAnchor = r->tokens.front();
                }
            }
            r->tokens.insert(r->tokens.end(), mtp.proposals.begin(), mtp.proposals.end());
            const int start = r->positions.front();
            r->positions.resize(r->tokens.size());
            std::iota(r->positions.begin(), r->positions.end(), start);
            r->input.CopyFrom(Data(FLOAT32, {1, int(r->tokens.size())},
                std::vector<float>(r->tokens.begin(), r->tokens.end())));
            r->position.CopyFrom(Data(FLOAT32, {1, int(r->positions.size())},
                std::vector<float>(r->positions.begin(), r->positions.end())));
            if (!mtp.targetCheckpointPrepared) {
                const bool deferred = servingCache && servingCache->graphBatchStride > 0;
                CaptureTargetRuntimeCheckpoint(*r->cache, *r->state, mtp.targetCheckpoint, true, !deferred);
                mtp.targetCheckpoint.deferredRecurrentStorage = deferred;
            }
            if (dflash && requests.size() > 1 && !mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
            mtp.targetCheckpointPrepared = false;
            mtp.targetCapture.runtimeCheckpoint = &mtp.targetCheckpoint;
        }
        storage.owned.emplace_back(new ForwardState(*this, Qwen4ResidentExperts::Mode(this), 1,
            r->input, r->mask, r->position, *r->cache, *r->config, r->lastTokens, &r->logits,
            r->verify && !blockDraft ? &r->hidden : nullptr, r->verify ? &r->verified : nullptr,
            r->verify ? &r->accepted : nullptr,
            r->verify ? &r->state->mtpState->targetCapture : nullptr,
            !r->verify, false, r->verify, &r->tokens, r->verify, nullptr, nullptr));
        frames.push_back(storage.owned.back().get());
        if (pendingInput) frames.back()->work->pendingMtpInput = r;
        if (servingCache && i < servingCache->nativeMtpVerifiers.size()) {
            frames.back()->work->mtpVerifierSlot = &servingCache->nativeMtpVerifiers[i];
        }
    }
    const int batch = int(frames.size());
    int first = batch;
    // A DP verification wave pairs one target invocation with its peer.
    if ((!attentionDpExpertGroup || !attentionDpExpertGroup->dpVerifyWave) &&
        servingCache && servingCache->graphBatchStride > 1 && batch <= maxBatch) {
        const int rows = requests.front()->input.dims[1];
        const bool verify = requests.front()->verify;
        const bool planned = (rows == (verify ? servingCache->verifyLookahead + 1 : 1) ||
            ((minP > 0 || window) && verify && rows >= 2 && rows <= servingCache->verifyLookahead + 1)) &&
            std::all_of(requests.begin(), requests.end(), [&](const BatchedRequest *request) {
                return request->verify == verify && request->input.dims[1] == rows;
            });
        if (planned) first = ServingCache::GraphBatchPrefix(batch, maxBatch, servingCache->graphBatchStride);
    }
    std::vector<std::vector<int>> outputs;
    if (first == batch) {
        outputs = ForwardTargetBatch(frames, publishKv);
    } else {
        // Commit the two exact target batches in original request order.
        // Publish the parent's KV views after both groups have updated them.
        // The draft below still receives all requests together.
        outputs = ForwardTargetBatch({frames.begin(), frames.begin() + first}, {});
        qwen4DeferredPleCommit.Flush();
        auto tail = ForwardTargetBatch({frames.begin() + first, frames.end()}, publishKv);
        for (auto &out : tail) outputs.push_back(std::move(out));
    }
    // Restore the target's exact-projection/GDN scopes before draft execution,
    // just as the single-request ForwardTarget call does.
    frames.clear();
    if (window && threadTpRank <= 0) {
        const int width = int(requests.front()->state->mtpState->proposals.size());
        if (!blockDraft) window->ObserveTime(width, Qwen4DraftClock() - verifyStart);
        for (const auto *r : requests) {
            const auto &accepted = r->accepted;
            const auto n = std::find(accepted.begin(), accepted.end(), 0) - accepted.begin();
            window->ObservePrefix(r->state->mtpState->draftPeaks, int(accepted.size()), int(n));
        }
    }
    if (engineOptions.dspine2) {
        Q4Check(requests.size() == 1 && requests.front()->verify, "DSpine2 requires a single verification.");
        qwen4DeferredPleCommit.Flush();
        auto &r = *requests.front();
        auto &mtp = *r.state->mtpState;
        r.outputEnd = FinishVerifiedOutput(*r.config, mtp, r.verified, r.accepted, r.output);
        const int committed = int(r.output.size());
        FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, true);
        PublishDSpineState(*r.state, *r.cache);
        if (dflash) {
            Qwen4DraftCaptureScope allowDraft;
            mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committed, r.output.back(), *r.config, false);
            if (threadTpOwner) threadTpOwner->sharedProposals = mtp.proposals;
        }
        if (threadTpOwner) {
            threadTpOwner->Barrier();
            if (threadTpRank > 0) mtp.proposals = threadTpOwner->sharedProposals;
            threadTpOwner->Barrier();
        }
        mtp.pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
        MaybeRecordPrefixSnapshot(*r.cache, *r.state, r.config->input_token_length, r.outputEnd);
        if (window && threadTpRank <= 0) window->ObserveTime(int(r.accepted.size()), Qwen4DraftClock() - verifyStart);
        return;
    }
    auto commitDFlash = [&](BatchedRequest &r) {
        const int committed = int(r.output.size());
        FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
        r.tokens = r.output;
        r.positions.resize(committed);
        r.state->mtpState->pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
    };
    bool anyAsyncDFlash = false;
    bool ranBatchedDFlash = false;
    if (threadTpOwner && threadTpOwner->hasDFlash) {
        auto &tp = *threadTpOwner;
        if (tp.sharedAsyncActive) {
            const bool alreadySynced = (first == batch) && tp.sharedProposalsSynced &&
                tp.sharedMaterializedProposals.size() == requests.size();
            if (alreadySynced) {
                for (size_t i = 0; i < requests.size(); ++i) {
                    if (!usedAsyncProposal[i]) continue;
                    auto &r = *requests[i];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals = tp.sharedMaterializedProposals[i];
                    r.PublishProposalPrefix(eosToken, threadTpRank == 0);
                    if (threadTpRank == 0 && dflash && mtp.dflashSession) {
                        dflash->ClearPendingProposal(*mtp.dflashSession);
                    }
                }
            } else {
                if (threadTpRank == 0) {
                    tp.sharedMaterializedProposals.resize(requests.size());
                    std::set<void *> syncedEvents;
                    for (size_t i = 0; i < requests.size(); ++i) {
                        if (!usedAsyncProposal[i]) continue;
                        auto &r = *requests[i];
                        auto &mtp = *r.state->mtpState;
                        const auto &pv = asyncViews[i];
                        if (pv.readyEvent && syncedEvents.insert(pv.readyEvent).second) {
                            Q4CudaEventSynchronize(pv.readyEvent);
                        }
                        mtp.proposals.assign(pv.hostTokens, pv.hostTokens + pv.slots);
                        r.PublishProposalPrefix(eosToken);
                        if (dflash && mtp.dflashSession) dflash->ClearPendingProposal(*mtp.dflashSession);
                        tp.sharedMaterializedProposals[i] = mtp.proposals;
                    }
                }
                tp.Barrier();
                if (threadTpRank > 0) {
                    for (size_t i = 0; i < requests.size(); ++i) {
                        if (!usedAsyncProposal[i] || i >= tp.sharedMaterializedProposals.size()) continue;
                        auto &r = *requests[i];
                        auto &mtp = *r.state->mtpState;
                        mtp.proposals = tp.sharedMaterializedProposals[i];
                        r.PublishProposalPrefix(eosToken, false);
                    }
                }
            }
        }
        std::vector<BatchedRequest*> verifyReqs;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &r = *requests[i];
            r.state->activeDeviceProposalTokens = nullptr;
            if (!r.verify) { r.output = outputs[i]; continue; }
            verifyReqs.push_back(&r);
        }
        if (!verifyReqs.empty()) {
            ranBatchedDFlash = true;
            std::vector<QwenDFlashSession*> verifySessions;
            std::vector<int> verifyCommitted;
            std::vector<int> verifyAnchors;
            std::vector<const GenerationConfig*> verifyConfigs;
            verifyCommitted.reserve(verifyReqs.size());
            verifyAnchors.reserve(verifyReqs.size());
            verifyConfigs.reserve(verifyReqs.size());
            int commonDev = tp.devices[threadTpRank];
            for (auto *rp : verifyReqs) {
                auto &r = *rp;
                auto &mtp = *r.state->mtpState;
                r.outputEnd = FinishVerifiedOutput(*r.config, mtp, r.verified, r.accepted, r.output);
                if (!mtp.targetCheckpoint.transfer) {
                    mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
                }
                verifyCommitted.push_back(int(r.output.size()));
                verifyAnchors.push_back(r.output.back());
                verifyConfigs.push_back(r.config);
                if (threadTpRank == 0 && dflash) {
                    verifySessions.push_back(mtp.dflashSession.get());
                }
            }
            QwenDFlashRuntime::DraftBatchAsync asyncDraft;
            std::vector<std::vector<int>> batchProposals;
            const bool tp2DraftHead = (tp.devices.size() == 2 || tp.devices.size() == 4) &&
                                      tp.ranks[0]->dflash &&
                                      tp.ranks[0]->dflash->UsesTp2PeerDraftHead(verifyConfigs) &&
                                      !tp.ranks[0]->dflash->UsesGraphTpBackbone();
            const bool canUseWorkerSplitPeers =
                tp.sharedSplitPeerDraftReady && verifyReqs.size() == 1 &&
                !verifyConfigs.empty() && verifyConfigs[0] && !verifyConfigs[0]->IsSimpleGreedy() &&
                !tp2DraftHead && tp.ranks[0]->dflash &&
                tp.ranks[0]->dflash->UsesGraphTpBackbone();
            // Terminal lanes no longer launch a draft. Publish the same active
            // count to every peer before launching either split graph.
            int draftable = 0;
            if (tp2DraftHead || canUseWorkerSplitPeers) {
                const int count = threadTpRank == 0 ? dflash->DraftableAfterCommit(verifySessions, verifyCommitted) : 0;
                draftable = tp.BroadcastToken(threadTpRank, count);
            }
            const bool useWorkerSplitPeers = canUseWorkerSplitPeers && draftable > 0;
            if (!useWorkerSplitPeers) {
                for (auto *rp : verifyReqs) {
                    rp->state->mtpState->targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                }
            }
            const uint64_t nextDraftEpoch = useWorkerSplitPeers
                ? (++tp.rankDraftEpoch[threadTpRank]) : 0;
            bool finishedVerifyEarly = false;
            if (threadTpRank == 0 && dflash) {
                {
                    struct EpochGuard {
                        std::atomic<uint64_t> *ep;
                        uint64_t val;
                        ~EpochGuard() { if (ep) ep->store(val, std::memory_order_release); }
                    } draftRel{useWorkerSplitPeers ? &tp.draftLaunchEpoch : nullptr, nextDraftEpoch};
                    Qwen4DraftCaptureScope allowDraft;
                    const int dflashDev = dflash->AppendBatch(*this, verifySessions, verifyCommitted);
                    dflash->SetTp2PeerHeadActive(tp2DraftHead && draftable > 0);
                    dflash->SetSplitPeersLaunched(useWorkerSplitPeers);
                    batchProposals = dflash->DraftBatch(*this, dflashDev, verifySessions, verifyAnchors, verifyConfigs, &asyncDraft);
                    dflash->SetSplitPeersLaunched(false);
                    dflash->SetTp2PeerHeadActive(false);
                }
                if (useWorkerSplitPeers) {
                    for (auto *rp : verifyReqs) {
                        rp->state->mtpState->targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                    }
                }
            } else if (threadTpRank > 0 && tp2DraftHead && draftable > 0) {
                const int totalRows = draftable * tp.ranks[0]->dflash->Lookahead();
                tp.ranks[0]->dflash->LaunchTp2PeerDraftHead(tp.devices[threadTpRank], totalRows);
            } else if (threadTpRank > 0 && useWorkerSplitPeers) {
                // Launch peer Draft graph immediately on peerStream (ordered after peer's target
                // verify stream via startEv, and TagU64-synchronized on Layer 0 broadcast).
                const int peerDev = tp.devices[threadTpRank];
                tp.ranks[0]->dflash->LaunchSplitPeerDraftRank(peerDev);
                for (auto *rp : verifyReqs) {
                    rp->state->mtpState->targetCheckpoint.transfer->MarkVerifyReady(peerDev);
                }
                void *l0Ev = tp.ranks[0]->dflash->GetSplitPeerL0DoneEvent(peerDev);
                if (l0Ev) {
                    Q4CudaSetDevice(peerDev);
                    Q4CudaCurrentThreadStreamWaitEvent(l0Ev);
                }
                for (auto *r : verifyReqs) {
                    auto &transfer = r->state->mtpState->targetCheckpoint.transfer;
                    if (l0Ev && transfer) transfer->AddStreamWaitEvent(peerDev, l0Ev);
                    commitDFlash(*r);
                }
                finishedVerifyEarly = true;
            }
            qwen4DeferredPleCommit.Flush();
            while (!storage.owned.empty()) storage.owned.pop_back();
            if (!finishedVerifyEarly) {
                for (auto *r : verifyReqs) commitDFlash(*r);
            }
            bool nextSplitPeerDraftReady = tp.sharedSplitPeerDraftReady;
            if (threadTpRank == 0 && dflash) {
                nextSplitPeerDraftReady = dflash->HasSplitPeerDraftReady();
                bool allowAsyncTp = false;
                allowAsyncTp = asyncDraft.active &&
                    asyncDraft.resultsCuda != nullptr && asyncDraft.slots > 0 &&
                    pinnedPleCtx != nullptr &&
                    Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) &&
                    executionMode == ExecutionMode::Gpu &&
                    !kvMemConfig.enabled && !GetKVCacheInCPU() &&
                    GetBackendOptions().cudaGraph && HasDeviceEmbedding() &&
                    verifyReqs.size() == requests.size() &&
                    std::all_of(verifyReqs.begin(), verifyReqs.end(), [](const BatchedRequest *br) {
                        return br->config && !br->config->IsSimpleGreedy();
                    });
                if (allowAsyncTp) {
                    dflash->SetBatchPendingProposals(asyncDraft);
                    tp.sharedAsyncProposals.resize(verifyReqs.size());
                    for (size_t k = 0; k < verifyReqs.size(); ++k) {
                        const auto pv = dflash->PendingProposal(*verifySessions[k]);
                        tp.sharedAsyncProposals[k] = {pv.pending, pv.slots, pv.tokensCuda, pv.readyEvent};
                    }
                    tp.sharedAsyncActive = true;
                } else {
                    tp.sharedAsyncActive = false;
                    tp.sharedAsyncProposals.clear();
                    if (asyncDraft.active) {
                        batchProposals = dflash->FinishDraftBatch(asyncDraft);
                    }
                    tp.sharedBatchProposals = std::move(batchProposals);
                }
            }
            tp.Barrier();
            if (threadTpRank == 0 && dflash) {
                tp.sharedSplitPeerDraftReady = nextSplitPeerDraftReady;
            }
            if (tp.sharedAsyncActive) {
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals.assign(tp.sharedAsyncProposals[k].slots, -1);
                }
                anyAsyncDFlash = true;
            } else {
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals = tp.sharedBatchProposals[k];
                    if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                }
            }

        } else {
            if (threadTpRank == 0) {
                tp.sharedAsyncActive = false;
                tp.sharedAsyncProposals.clear();
            }
            qwen4DeferredPleCommit.Flush();
        }
    }
    const bool canAsyncSingleDFlash = pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim);
    if (!ranBatchedDFlash && !threadTpOwner && dflash &&
        (requests.size() > 1 ||
         (requests.size() == 1 &&
          (!canAsyncSingleDFlash ||
           (qwen4::DecodeFusion::Current().groupSingleDraft() && requests[0]->config && !requests[0]->config->IsSimpleGreedy()))))) {
        std::vector<BatchedRequest*> verifyReqs;
        std::vector<QwenDFlashSession*> verifySessions;
        std::vector<int> verifyCommitted;
        std::vector<int> verifyAnchors;
        std::vector<const GenerationConfig*> verifyConfigs;
        bool allSameDev = true;
        int commonDev = -1;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &r = *requests[i];
            if (!r.verify) continue;
            auto &mtp = *r.state->mtpState;
            if (!mtp.dflashSession || mtp.dflashSession->features.empty() ||
                mtp.dflashSession->features.front().dataDevice != CUDA) {
                allSameDev = false;
                break;
            }
            const int d = mtp.dflashSession->features.front().dataDeviceIds.empty()
                ? Q4CudaGetDevice() : mtp.dflashSession->features.front().dataDeviceIds.front();
            if (commonDev < 0) commonDev = d;
            else if (commonDev != d) { allSameDev = false; break; }
            verifyReqs.push_back(&r);
        }
        if (allSameDev &&
            (verifyReqs.size() > 1 ||
             (verifyReqs.size() == 1 &&
              (!canAsyncSingleDFlash ||
               (qwen4::DecodeFusion::Current().groupSingleDraft() && verifyReqs[0]->config && !verifyReqs[0]->config->IsSimpleGreedy()))))) {
            ranBatchedDFlash = true;
            std::set<void *> syncedProposalEvents;
            for (size_t i = 0; i < requests.size(); ++i) {
                auto &r = *requests[i];
                r.state->activeDeviceProposalTokens = nullptr;
                if (!r.verify) { r.output = outputs[i]; continue; }
                if (usedAsyncProposal[i]) {
                    const auto &pv = asyncViews[i];
                    auto &mtp = *r.state->mtpState;
                    if (pv.readyEvent && syncedProposalEvents.insert(pv.readyEvent).second) {
                        Q4CudaEventSynchronize(pv.readyEvent);
                    }
                    mtp.proposals.assign(pv.hostTokens, pv.hostTokens + pv.slots);
                    r.PublishProposalPrefix(eosToken);
                    dflash->ClearPendingProposal(*mtp.dflashSession);
                }
            }
            verifySessions.reserve(verifyReqs.size());
            verifyCommitted.reserve(verifyReqs.size());
            verifyAnchors.reserve(verifyReqs.size());
            verifyConfigs.reserve(verifyReqs.size());
            for (auto *rp : verifyReqs) {
                auto &r = *rp;
                auto &mtp = *r.state->mtpState;
                r.outputEnd = FinishVerifiedOutput(*r.config, mtp, r.verified, r.accepted, r.output);
                if (!mtp.targetCheckpoint.transfer) {
                    mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
                }
                mtp.targetCheckpoint.transfer->MarkVerifyReady(commonDev);
                verifySessions.push_back(mtp.dflashSession.get());
                verifyCommitted.push_back(int(r.output.size()));
                verifyAnchors.push_back(r.output.back());
                verifyConfigs.push_back(r.config);
            }
            // 1. Append accepted target hidden features to DFlash KV in one batched GPU step.
            std::optional<Qwen4DraftCaptureScope> dpDraftCapture;
            if (attentionDpRank >= 0) dpDraftCapture.emplace();
            const int dflashDev = dflash->AppendBatch(*this, verifySessions, verifyCommitted);
            // 2. Launch ONE batched DFlash Draft CUDA graph asynchronously BEFORE CPU target
            //    commit prep so Draft runs on GPU while CPU submits FinishTargetVerification
            //    and side-stream linear updates/copies overlap completely behind Draft!
            QwenDFlashRuntime::DraftBatchAsync asyncDraft;
            auto batchProposals = dflash->DraftBatch(*this, dflashDev, verifySessions, verifyAnchors, verifyConfigs, &asyncDraft);
            // 3. Submit all requests' target commits/linear updates onto side streams (waiting
            //    only on verifyReady) while the batched Draft CUDA graph executes on GPU.
            for (auto *r : verifyReqs) commitDFlash(*r);
            // 4. Leave batched Draft in flight asynchronously when next verify can
            //    read proposal tokens directly on GPU, overlapping all CPU scheduler
            //    + PrepareBatchGraph work behind DraftGraph!
            bool allowAsyncBatchOut = false;
            allowAsyncBatchOut = asyncDraft.active &&
                asyncDraft.resultsCuda != nullptr && asyncDraft.slots > 0 &&
                pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && threadTpRank < 0 && !threadTpState &&
                (executionMode == ExecutionMode::Gpu || BatchGraph::LocalHybridTarget(*this)) && !kvMemConfig.enabled &&
                !GetKVCacheInCPU() && GetBackendOptions().cudaGraph && HasDeviceEmbedding() && verifyReqs.size() == requests.size() &&
                std::all_of(verifyReqs.begin(), verifyReqs.end(), [](const BatchedRequest *br) {
                    return br->config && !br->config->IsSimpleGreedy();
                });
            if (allowAsyncBatchOut) {
                const int slots = asyncDraft.slots;
                dflash->SetBatchPendingProposals(asyncDraft);
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &mtp = *verifyReqs[k]->state->mtpState;
                    mtp.proposals.assign(slots, -1);
                }
                anyAsyncDFlash = true;
            } else {
                if (asyncDraft.active) {
                    batchProposals = dflash->FinishDraftBatch(asyncDraft);
                }
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.proposals = std::move(batchProposals[k]);
                    if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->Synchronize();
                    }
                }
            }
            if (pleDiskReader != nullptr && pleLayer >= 0 && !verifyReqs.empty() &&
                pleNgramDiskWeight.isDiskWeight && pleNgramDiskWeight.dataType == DataType::FP8_E4M3) {
                std::vector<int32_t> prefetchRows;
                size_t totalToks = 0;
                for (auto *rp : verifyReqs) totalToks += 1 + rp->state->mtpState->proposals.size();
                prefetchRows.reserve(totalToks * ngramHeads);
                auto batchPrefetch = std::make_shared<MtpRuntimeState::DiskPlePrefetchBatch>();
                batchPrefetch->requests = verifyReqs.size();
                for (size_t k = 0; k < verifyReqs.size(); ++k) {
                    auto &r = *verifyReqs[k];
                    auto &mtp = *r.state->mtpState;
                    mtp.plePrefetchTokens.clear();
                    mtp.plePrefetchTokens.reserve(1 + mtp.proposals.size());
                    mtp.plePrefetchTokens.push_back(r.output.back());
                    mtp.plePrefetchTokens.insert(mtp.plePrefetchTokens.end(),
                        mtp.proposals.begin(), mtp.proposals.end());
                    int p1 = r.state->previousToken1 < 0 ? eosToken : r.state->previousToken1;
                    int p2 = r.state->previousToken2 < 0 ? eosToken : r.state->previousToken2;
                    mtp.plePrefetchP1 = p1;
                    mtp.plePrefetchP2 = p2;
                    mtp.plePrefetchSlot = k;
                    for (int tok : mtp.plePrefetchTokens) {
                        AppendPLEDiskRows(tok, p1, p2, prefetchRows);
                    }
                    mtp.plePrefetchBatch = batchPrefetch;
                }
                batchPrefetch->ticket = pleDiskReader->ReadAsync(prefetchRows);
            }
        }
    }
    if (!ranBatchedDFlash)
    for (size_t i = 0; i < requests.size(); ++i) {
        auto &r = *requests[i];
        r.state->activeDeviceProposalTokens = nullptr;
        if (!r.verify) { r.output = outputs[i]; continue; }
        auto &mtp = *r.state->mtpState;
        if (usedAsyncProposal[i]) {
            const auto &pv = asyncViews[i];
            mtp.proposals.assign(pv.hostTokens, pv.hostTokens + pv.slots);
            r.PublishProposalPrefix(eosToken);
            dflash->ClearPendingProposal(*mtp.dflashSession);
        }
        r.outputEnd = FinishVerifiedOutput(*r.config, mtp, r.verified, r.accepted, r.output);
        const int committed = int(r.output.size());
        if (dflash) {
            bool allowAsyncDraft = false;
            allowAsyncDraft = requests.size() == 1 &&
                pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && !r.config->IsSimpleGreedy() &&
                threadTpRank < 0 && !threadTpState && executionMode == ExecutionMode::Gpu &&
                !kvMemConfig.enabled && !GetKVCacheInCPU() && GetBackendOptions().cudaGraph &&
                HasDeviceEmbedding();
            // Record verify completion BEFORE Draft so target linear updates & full-accept
            // copies run immediately on the side stream overlapped with Draft!
            if (!mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
            mtp.targetCheckpoint.transfer->MarkVerifyReady(Q4CudaGetDevice());
            mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committed, r.output.back(), *r.config, allowAsyncDraft);
            commitDFlash(r);
            const auto pv = dflash->PendingProposal(*mtp.dflashSession);
            if (pv.pending && pv.slots > 0) {
                mtp.proposals.assign(pv.slots, -1);
                anyAsyncDFlash = true;
            } else if (r.state->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
        } else {
            const int length = mtp.targetCheckpoint.keyLengths[kvCacheId] + committed;
            const bool due = r.outputEnd || (!kvMemConfig.enabled && r.config->causalServingCache &&
                length - r.state->lastPrefixSnapshotLen >= RecurrentPrefixInterval(GetPageLen()) && CanRecordPrefixSnapshot());
            // Only a common boundary can change the TP draft collective sequence.
            const bool save = ThreadTpAllTrue(due);
            // The native draft owns independent KV. Submit it from the accepted
            // hidden rows while the CPU restores the target checkpoint.
            const bool overlap = !save && requests.size() == 1 && threadTpOwner && threadTpOwner->peerMtp &&
                !r.config->IsSimpleGreedy() && minP == 0.f && !window && engineOptions.mtp >= 3 &&
                UsesNativeMtpServingGraphs() && GetBackendOptions().cudaGraph &&
                ThreadTpAllTrue(r.hidden.cudaDataBorrowed && executionMode == ExecutionMode::Gpu &&
                    !threadTpOwner->hybrid.hostMoe && mtp.key.dims.size() == 3 &&
                    !r.state->UsesMediaPositions() && !kvMemConfig.enabled);
            if (overlap) {
                auto &capture = mtp.targetCapture;
                if (committed < int(r.tokens.size()) && !capture.usedDeferredLinearCommit && capture.commitPlan)
                    capture.commitPlan->SubmitLocalPrefix(&mtp.targetCheckpoint, committed);
                BatchedRequest draft;
                draft.state = r.state;
                draft.config = r.config;
                draft.tokens = r.output;
                draft.positions.assign(r.positions.begin(), r.positions.begin() + committed);
                Qwen4BatchView(draft.hidden, r.hidden, 0, committed);
                // The live PLE history still includes rejected candidates here.
                // Warm just the known anchor from the committed prefix. The
                // verifier rechecks all row IDs after the rollback.
                if (!threadTpRank && pleDiskReader && pleLayer > 0 && pleDiskReader->GetStats().cacheBytes) {
                    const auto &history = mtp.targetCheckpoint.request;
                    int p1 = history.previousToken1 < 0 ? eosToken : history.previousToken1;
                    int p2 = history.previousToken2 < 0 ? eosToken : history.previousToken2;
                    for (int j = 0; j < committed; ++j) AdvancePLEHistory(r.tokens[j], eosToken, p1, p2);
                    std::vector<int32_t> rows;
                    AppendPLEDiskRows(r.output.back(), p1, p2, rows);
                    pleDiskReader->ReadAsync(rows);
                }
                draft.overlapDraft = true;
                GenerateMtpProposalBatch({&draft});
            }
            FinishTargetVerification(r.input, r.position, r.tokens, committed, *r.cache, *r.state, false);
            r.tokens = r.output;
            r.positions.resize(committed);
            if (save && CanRecordPrefixSnapshot()) {
                r.hidden.Resize({1, committed, r.hidden.dims.back()});
                RecordMtpBoundary(*r.cache, *r.state, *r.config, r.hidden, r.tokens, r.positions, r.outputEnd);
            }
            mtp.pendingOutputTokens.assign(r.output.begin() + 1, r.output.end());
            if (save && r.outputEnd) continue;
            if (overlap) {
                auto &slot = threadTpOwner->pendingDraft.slots[threadTpRank];
                if (slot.owner) {
                    if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    Q4CudaEventRecordCurrentThread(slot.done);
                }
                return;
            }
            // The retained rows are a contiguous prefix of this request.
            if (committed < r.hidden.dims[1])
                r.hidden.Resize({1, committed, r.hidden.dims.back()});
            drafts.push_back(&r);
        }
    }
    if (blockDraft) {
        for (auto *r : requests) {
            if (r->verify)
                MaybeRecordPrefixSnapshot(*r->cache, *r->state, r->config->input_token_length, r->outputEnd);
        }
    }
    bool batchDraft = !threadTpOwner;
    // Mapped embeddings can feed the single-lane TP draft graph. Keep
    // the same full-vocabulary argmax for greedy sampling.
    const bool singleTpDraft = drafts.size() == 1 && threadTpOwner && threadTpOwner->fusedMtp &&
        UsesNativeMtpServingGraphs() && GetBackendOptions().cudaGraph;
    if (threadTpOwner && (drafts.size() > 1 || singleTpDraft)) {
        const bool greedyGraph = singleTpDraft && drafts.front()->config->IsSimpleGreedy() &&
            kvMemConfig.enabled && embeddingRegistration &&
            threadTpOwner->vocabSize > 0 && mtpDraftSubsetIds.empty() && minP == 0.f &&
            !Qwen4TensorDumpDirectory() && RequestBatchState::UseIndirectQsa(*this, {}, drafts);
        batchDraft = ThreadTpAllTrue(Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu &&
            std::all_of(drafts.begin(), drafts.end(), [&](const auto *r) {
                return (greedyGraph || !r->config->IsSimpleGreedy()) && r->positions.size() == r->tokens.size() &&
                       r->state->mtpState->key.dims.size() == 3;
            }));
    }
    if (!batchDraft) {
        for (auto *r : drafts)
            GenerateMtpProposals(*r->state->mtpState, *r->config, r->hidden, r->tokens, r->positions,
                                 drafts.size() == 1 ? window : nullptr);
    } else if (!drafts.empty()) GenerateMtpProposalBatch(drafts, window);
    // PrepareForward consumes a per-request ticket before the verifier is
    // batched. Reuse that path so shortened proposals and reordered lanes
    // are checked against the actual hashed rows before use.
    if (batchDraft && threadTpRank <= 0 && pleDiskReader && pleLayer > 0) {
        for (auto *r : drafts) {
            auto &state = *r->state;
            const auto &ids = state.mtpState->proposals;
            if (r->outputEnd || r->output.empty() || ids.empty()) continue;
            int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
            int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
            std::vector<int32_t> rows;
            rows.reserve((1 + ids.size()) * ngramHeads);
            AppendPLEDiskRows(r->output.back(), p1, p2, rows);
            for (int token : ids) AppendPLEDiskRows(token, p1, p2, rows);
            state.pleHint = {};
            state.pleHint.read = pleDiskReader->ReadAsync(rows);
        }
    }
    // Publish request state, including speculative rollback, without draining
    // the independent expert-admission stream. When async DFlash drafting is in
    // flight on GPU, PublishDecodeServingCache records a lightweight event so
    // the next Verify overlaps cleanly behind Draft with zero CPU wait.
    if (!anyAsyncDFlash && threadTpRank < 0) {
        Q4CudaSyncCurrentThreadStream();
    }
    // A round whose incoming draft finished synchronously during prefill while
    // its outgoing draft stays asynchronous omits the draft pass latency.
    if (window && blockDraft && threadTpRank <= 0) {
        const bool asyncHalfRound = anyAsyncDFlash &&
            std::none_of(usedAsyncProposal.begin(), usedAsyncProposal.end(), [](bool used) { return used; });
        if (!asyncHalfRound)
            window->ObserveTime(int(requests.front()->accepted.size()), Qwen4DraftClock() - verifyStart);
    }
}

std::vector<int> Qwen4ExpModel::RunMtpDraftBatch(
        const std::vector<BatchedRequest*> &requests, const std::vector<Data*> &hidden,
        std::vector<Data> &nextHidden, std::vector<float> &probabilities,
        const Data *deviceIds, float *nextEmbeddingIds, float *peaks, BatchGraph *&continuation,
        AdaptiveDraftWindow *window, const float *hostPeaks) {
    ApplyDeviceMap(deviceMap, block_cnt, block_cnt);
    Data localHidden, localEmbeddings;
    auto sampleTp = [&](Data &logits) {
        probabilities.assign(requests.size(), 1);
        if (requests.size() == 1 && !requests.front()->state->mtpState->sampleProposal) {
            int token = -1;
            Q4Check(threadTpOwner->TrySampleLogits(threadTpRank, logits, GenerationConfig(), 0, token),
                "Qwen4 TP greedy draft selection failed.");
            return std::vector<int>{token};
        }
        std::vector<MtpRuntimeState*> states;
        states.reserve(requests.size());
        for (auto *request : requests) states.push_back(request->state->mtpState.get());
        return SampleThreadTpMtpBatch(states, logits, peaks);
    };
    if (continuation) {
        // No lane can leave a sampled proposal window independently.
        // Reuse the graph and its packed hidden output until this window ends.
        auto &g = *continuation;
        std::vector<float> tokens;
        if (threadTpOwner) tokens.reserve(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &lane = *g.requests[i];
            auto &a = lane.attention;
            lane.previous = requests[i]->state->mtpState->key.dims[1];
            const float pos = requests[i]->positions.back();
            lane.posUpload.Upload(a.positionIds, &pos, sizeof(pos));
            BatchGraph::FillDecodeMeta(a.pinnedDecodeMeta, false, lane.previous, 1, indexerBudget, indexerCompressRatio);
            Q4Check(Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                a.decodeMeta.cudaData, a.pinnedDecodeMeta, 2 * sizeof(int32_t)), "Qwen4 MTP metadata staging failed.");
            if (threadTpOwner) tokens.push_back(requests[i]->tokens.front());
        }
        if (threadTpOwner) {
            g.tokenUpload.Upload(g.tokenUpload.storage, tokens.data(), tokens.size() * sizeof(float));
        } else {
            Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                g.tokenUpload.storage.cudaData, deviceIds->cudaData, sizeof(float)), "Qwen4 MTP token staging failed.");
        }
        Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                g.hidden.cudaData, g.finalHidden.cudaData, g.hidden.GetBytes()) &&
            g.complete.Launch(), "Qwen4 MTP continuation replay failed.");
        FinishBatchGraph(g, {}, requests);
        if (threadTpOwner) return sampleTp(g.logits);
        auto &mtp = *requests.front()->state->mtpState;
        probabilities.resize(1);
        SampleMtpDraftLogits(mtp, g.logits, true, mtp.proposalCount, nextEmbeddingIds, peaks);
        return {-1};
    }
    for (auto *r : requests) {
        Data position(FLOAT32, {1, (int)r->positions.size()},
            std::vector<float>(r->positions.begin(), r->positions.end()));
        r->position.CopyFrom(position);
    }
    const auto draftRows = [&](size_t i) {
        return requests[i]->DraftGraphRows(hidden[i]->dims[1]);
    };
    auto &pool = *requests.front()->state->batchState;
    const int rowsPerRequest = draftRows(0);
    bool indirect = UsesNativeMtpServingGraphs() && RequestBatchState::UseIndirectQsa(*this, {}, requests) &&
        requests.size() <= size_t(qwen4::BatchQsaPackCapacity()) &&
        qwen4::CanBatchQsa(*hidden.front(), dataType, indexerKvHeads, head_dim);
    for (size_t i = 1; indirect && i < requests.size(); ++i) indirect = draftRows(i) == rowsPerRequest;
    BatchGraph *graph = nullptr;
    if (ThreadTpAllTrue(indirect)) {
        // All draft steps with this shape execute the same layer. The sampler owns
        // the per-step RNG and proposal slot outside the graph.
        const bool shortQsa = GraphPolicy::ShortQsa(*this, requests.size(), rowsPerRequest) &&
            std::all_of(requests.begin(), requests.end(), [&](const auto *r) {
                const auto &key = r->state->mtpState->key;
                return key.dims.size() == 3 && qwen4::QsaFitsIndexBudget(key.dims[1], rowsPerRequest, indexerBudget);
            });
        auto &owned = pool.Select(0, RequestBatchState::IndirectKey(requests.size(), rowsPerRequest),
                                  maxBatch, nullptr, shortQsa);
        if (ThreadTpAllTrue(PrepareBatchGraph(owned, {}, requests, hidden, 0, -1, nullptr, false, true)))
            graph = owned.get();
    }
    if (!graph) {
        RequestBatchState::Key key;
        for (size_t i = 0; i < requests.size(); ++i) {
            key.push_back(uint64_t(uintptr_t(requests[i]->state)));
            key.push_back(draftRows(i));
        }
        // Direct fallback graphs bind the refill tables. All continuation
        // steps for the same requests can share the one-row graph.
        const bool tiered = kvMemConfig.enabled && UsesNativeMtpServingGraphs();
        const int phase = tiered ? 0 : int(requests.front()->state->mtpState->proposals.size());
        auto &owned = pool.Select(phase, key, maxBatch, nullptr, false,
                                  tiered ? servingCache->verifyLookahead + 1 : 0);
        if (ThreadTpAllTrue(PrepareBatchGraph(owned, {}, requests, hidden))) graph = owned.get();
    }
    if (graph && threadTpOwner && !ThreadTpAllTrue(!graph->changed) && !graph->changed) graph->Reset();
    auto &targetHidden = graph ? graph->hidden : localHidden;
    auto &embeddings = graph ? graph->embeddings : localEmbeddings;
    std::vector<int> starts(requests.size());
    std::vector<float> tokens;
    int rows = 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto &source = requests[i]->tokens;
        starts[i] = rows;
        int span = int(source.size());
        if (graph) span = graph->requests[i]->rows;
        rows += span;
        if (!deviceIds) {
            tokens.insert(tokens.end(), source.begin(), source.end());
            if (span > int(source.size())) tokens.resize(rows, source.back());
        }
    }
    if (!graph) Qwen4BatchPack(hidden, targetHidden);
    const bool fusedDraft = graph && threadTpOwner && threadTpOwner->fusedMtp;
    // Capture the embedding for packed batches, but keep multi-lane HC
    // on its original reduction path. The device chain owns just one lane.
    const bool peerDraft = fusedDraft && requests.size() == 1 && threadTpOwner->peerMtp;
    const bool localDraft = graph && !threadTpOwner && threadTpRank < 0 && deviceMap.size() == 1 &&
        (Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu ||
         (graph->indirectVerify && UsesNativeMtpServingGraphs() && draftMoePlan.backend == ExecutionMode::Gpu));
    const auto *table = (localDraft || (fusedDraft && !deviceIds)) && HasDeviceEmbedding()
        ? &weight[languagePrefix + "embed_tokens.weight"] : nullptr;
    const bool captureEmbedding = table && RequestBatchState::CanCaptureEmbedding(*table, graph->device);
    if (captureEmbedding) {
        auto &upload = graph->tokenUpload;
        upload.device = graph->device;
        Q4Check(Qwen4PrepareDecodeGraphWorkspace(upload.storage, FLOAT32, {1, rows}, graph->device),
            "Qwen draft token staging failed");
        if (deviceIds) {
            Q4Check(deviceIds->Count(0) == rows && deviceIds->dataType == FLOAT32 &&
                deviceIds->dataDevice == CUDA && deviceIds->dataDeviceIds == table->dataDeviceIds &&
                Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    upload.storage.cudaData, deviceIds->cudaData, rows * sizeof(float)),
                "Qwen draft device token staging failed");
        } else {
            upload.Upload(upload.storage, tokens.data(), rows * sizeof(float));
        }
    } else
    {
        if (deviceIds) {
            Q4Check(deviceIds->Count(0) == rows, "Qwen MTP device token shape mismatch");
            RunMtpEmbedding(*deviceIds, localEmbeddings);
        } else {
            Data tokenIds(FLOAT32, {1, rows}, tokens);
            RunMtpEmbedding(tokenIds, localEmbeddings);
        }
        if (graph && localEmbeddings.dataDevice == CPU)
            localEmbeddings.ToDevice(CUDA, std::vector<int>{graph->device});
        if (graph) Q4Check(Qwen4PrepareDecodeGraphTensor(embeddings, localEmbeddings, graph->device),
            "Qwen batch draft embedding staging failed");
    }
    Data localAfter, localInput, localInjection, localOutput, localMultiHidden, localLogits;
    auto &afterAttention = graph ? graph->layers[block_cnt].afterAttention : localAfter;
    auto &mlpInput = graph ? graph->layers[block_cnt].input : localInput;
    auto &mlpInjection = graph ? graph->layers[block_cnt].injection : localInjection;
    auto &mlpOutput = graph ? graph->layers[block_cnt].output : localOutput;
    auto &multiHidden = graph ? graph->finalHidden : localMultiHidden;
    auto &logits = graph ? graph->logits : localLogits;
    if (!threadTpOwner) PrepareMtpDraftSubsetHead();
    const bool useSubset = !mtpDraftSubsetIds.empty();
    if (!useSubset) PrepareMtpDraftLmHeadWeight();
    HybridMoeDecodeGroup expertStep;
    if (graph && graph->complete) {
        expertStep.Begin(graph->device, draftMoePlan.weights->data(), draftMoePlan.weights->size(), num_experts_per_tok);
        Q4Check(graph->complete.Launch(), "Qwen cross-request draft graph replay failed");
    } else
    {
    if (graph) graph->Begin();
    const bool fuseDraftHc = (localDraft || (fusedDraft && requests.size() == 1)) &&
        qwen4::CanFuseDecodeHyperMix(graph->device, dataType, rows, hcCount, embed_dim, hcLowRank, fusedDraft);
    auto prefixBody = [&] {
    Data normalizedEmbeds, projectedEmbeds, normalizedHidden, projectedHidden;
    if (!(captureEmbedding && (peerDraft || localDraft) && rows == 1 && hcCount == 4 &&
          qwen4::TryFusedMtpInput(graph->tokenUpload.storage, *table, targetHidden,
              weight["mtp.pre_fc_norm_embedding.weight"], weight["mtp.pre_fc_norm_hidden.weight"],
              weight["mtp.fc_embedding.weight"], weight["mtp.fc_hidden.weight"], rms_norm_eps,
              normalizedHidden, projectedHidden))) {
    if (captureEmbedding) RunMtpEmbedding(graph->tokenUpload.storage, embeddings);
    RMSNorm(embeddings, weight["mtp.pre_fc_norm_embedding.weight"], rms_norm_eps, normalizedEmbeds);
    Linear(normalizedEmbeds, weight["mtp.fc_embedding.weight"], Data(), projectedEmbeds);
    RMSNorm(targetHidden, weight["mtp.pre_fc_norm_hidden.weight"], rms_norm_eps, normalizedHidden);
    normalizedHidden.Reshape({1, rows * hcCount, embed_dim});
    Linear(normalizedHidden, weight["mtp.fc_hidden.weight"], Data(), projectedHidden);
    projectedHidden.Reshape({1, rows, hcCount, embed_dim});
    projectedEmbeds.Reshape({1, rows, 1, embed_dim});
    Qwen4CastLike(projectedEmbeds, projectedHidden);
    RepeatAddTo(projectedHidden, projectedEmbeds, 2, hcCount);
    projectedHidden.Reshape({1, rows, hcCount * embed_dim});
    }
    const std::string prefix = "mtp.layers.0.";
    Data attentionInput, attentionInjection;
    const std::string attnHc = prefix + "attn_hyper_connection.";
    if (!fuseDraftHc || !qwen4::TryFusedDecodeHyperMix(
            projectedHidden, nullptr, nullptr, nullptr,
            weight[attnHc + "hc_norm.weight"], weight[attnHc + "input_mix_weight_down.weight"],
            weight[attnHc + "input_mix_weight_up.weight"], &weight[attnHc + "block_inject_weight.weight"],
            nullptr, attentionInput, &attentionInjection, dataType, hcCount, rms_norm_eps, graph->device, fusedDraft))
        HyperRead(projectedHidden, attnHc, attentionInput, &attentionInjection, nullptr, nullptr, nullptr, dataType);
    Data typedAttention, projectionValues[3];
    Qwen4AttentionInput(attentionInput, typedAttention, dataType);
    FullAttentionProjections projections{&projectionValues[0], &projectionValues[1], &projectionValues[2]};
    std::vector<Data> projectedParts(requests.size()), attentionParts(requests.size()), injectionParts(requests.size());
    std::vector<Data*> projectedPointers, attentionPointers, injectionPointers;
    Data packedAttention;
    bool batchedQsa = false;
    if (graph) {
        std::vector<FullAttentionGraphRequest> batch;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &mtp = *requests[i]->state->mtpState;
            auto &a = *graph->requests[i];
            batch.push_back({&mtp.key,&mtp.value,&mtp.attentionState,&a.attention,
                &a.attention.verification,a.rows});
        }
        batchedQsa = RunFullAttentionBatchGraph(block_cnt, prefix + "self_attn.", typedAttention,
            batch, projections, packedAttention, false, nullptr,
            graph->QsaPackDevice(block_cnt), graph->QsaMaxCap(block_cnt));
        Q4Check(batchedQsa || !graph->indirectVerify, "Qwen indirect MTP draft QSA failed");
    }
    if (!batchedQsa) ProjectFullAttention(prefix+"self_attn.",typedAttention,projections);
    const bool packed = batchedQsa && rows == int(requests.size());
    for (size_t i = 0; !packed && i < requests.size(); ++i) {
        auto &r = *requests[i];
        auto &mtp = *r.state->mtpState;
        const int sequence = graph ? graph->requests[i]->rows : r.tokens.size();
        Data part, output;
        Qwen4BatchView(part, attentionInput, starts[i], sequence);
        Data position;
        if (!graph) {
            Data hostPosition(FLOAT32, {1, sequence}, std::vector<float>(r.positions.begin(), r.positions.end()));
            position.CopyFrom(hostPosition); position.ToDevice(part.dataDevice, part.dataDeviceIds);
        }
        Data mask;
        Data slices[3], unprojected;
        for (int j = 0; j < 3; ++j)
            Qwen4BatchView(slices[j], projectionValues[j], starts[i], sequence);
        FullAttentionProjections prepared{&slices[0], &slices[1], &slices[2]};
        if (batchedQsa) {
            Qwen4BatchView(unprojected,packedAttention,starts[i],sequence);
        } else if (graph) {
            auto &a = *graph->requests[i];
            Q4Check(RunFullAttentionGraph(block_cnt, prefix + "self_attn.", part,
                mtp.key, mtp.value, mtp.attentionState, &a.attention, graph->device, a.width,
                false, true, &a.attention.verification, output, &prepared, &unprojected),
                "Qwen batch draft graph attention failed");
        } else
        RunFullAttentionWithPrefix(block_cnt, prefix + "self_attn.", part, mask, position,
            true, mtp.key, mtp.value, mtp.attentionState, output, nullptr, 0, &prepared, &unprojected);
        if (graph) {
            const auto *validRows = (const int32_t*)graph->requests[i]->attention.decodeMeta.cudaData + 1;
            Data projectedView, injectionView;
            Qwen4BatchView(projectedView, projectedHidden, starts[i], sequence);
            Qwen4BatchView(injectionView, attentionInjection, starts[i], sequence);
            Q4Check(Q4CudaQwen4LastValidRow(projectedView, validRows, projectedParts[i]) &&
                Q4CudaQwen4LastValidRow(injectionView, validRows, injectionParts[i]) &&
                Q4CudaQwen4LastValidRow(unprojected, validRows, attentionParts[i]),
                "Qwen batch draft last-row gather failed");
        } else
        {
        Qwen4BatchView(projectedParts[i], projectedHidden, starts[i] + sequence - 1, 1);
        Qwen4BatchView(injectionParts[i], attentionInjection, starts[i] + sequence - 1, 1);
        Split(unprojected, 1, sequence - 1, sequence, attentionParts[i]);
        }
        projectedPointers.push_back(&projectedParts[i]);
        attentionPointers.push_back(&attentionParts[i]);
        injectionPointers.push_back(&injectionParts[i]);
    }
    // A one-row continuation has no padding. Its three inputs are already
    // contiguous in lane order and owned for the lifetime of this graph.
    Data projected, attention, injection, unprojected;
    if (packed) {
        Qwen4BatchView(projected, projectedHidden, 0, rows);
        Qwen4BatchView(unprojected, packedAttention, 0, rows);
        Qwen4BatchView(injection, attentionInjection, 0, rows);
    } else {
        Qwen4BatchPack(projectedPointers, projected);
        Qwen4BatchPack(attentionPointers, unprojected);
        Qwen4BatchPack(injectionPointers, injection);
    }
    Data &outProj = weight[prefix + "self_attn.o_proj.weight"];
    const std::string mlpHc = prefix + "mlp_hyper_connection.";
    auto mixAttention = [&](Data &input, Data *projection) {
        return fuseDraftHc && qwen4::TryFusedDecodeHyperMix(
            projected, &input, projection, &injection,
            weight[mlpHc + "hc_norm.weight"], weight[mlpHc + "input_mix_weight_down.weight"],
            weight[mlpHc + "input_mix_weight_up.weight"], &weight[mlpHc + "block_inject_weight.weight"],
            &afterAttention, mlpInput, &mlpInjection, FLOAT32, hcCount, rms_norm_eps, graph->device, fusedDraft);
    };
    if (!mixAttention(unprojected, &outProj)) {
        Linear(unprojected, outProj, Data(), attention);
        if (!fusedDraft || !mixAttention(attention, nullptr)) {
            ThreadTpAllReduce(attention);
            HyperRead(projected, mlpHc, mlpInput, &mlpInjection, &attention, &injection, &afterAttention);
        }
    }
    if (graph) graph->Route(*this, draftMoePlan, graph->layers[block_cnt]);
    };
    if (graph) graph->Dense(0, prefixBody); else
    prefixBody();
    if (mlpInput.dataDevice == CUDA)
        expertStep.Begin(Q4CudaGetDevice(), draftMoePlan.weights->data(), draftMoePlan.weights->size(), num_experts_per_tok);
    if (graph) graph->Experts(*this, 1, draftMoePlan, graph->layers[block_cnt],
        requests.front()->state->batchState->experts[block_cnt]); else
    RunMoE(draftMoePlan, mlpInput, mlpOutput, true, nullptr, nullptr, {},
        &requests.front()->state->batchState->experts[block_cnt]);
    auto tail = [&] {
    if (graph) graph->Join(graph->layers[block_cnt]);
    Data sampleHidden;
    const std::string mixer = "mtp.hyper_connection_mixer.";
    if (!fuseDraftHc || mlpOutput.dataType != FLOAT32 || !qwen4::TryFusedDecodeHyperMix(
            afterAttention, &mlpOutput, nullptr, &mlpInjection,
            weight[mixer + "hc_norm.weight"], weight[mixer + "input_mix_weight_down.weight"],
            weight[mixer + "input_mix_weight_up.weight"], nullptr, &multiHidden,
            sampleHidden, nullptr, FLOAT32, hcCount, rms_norm_eps, graph->device, false))
        HyperRead(afterAttention, mixer, sampleHidden, nullptr, &mlpOutput, &mlpInjection, &multiHidden);
    ProjectMtpDraftLogits(sampleHidden, useSubset, logits);
    };
    if (graph) { graph->Dense(2, tail); graph->Seal("draft", rows); } else
    tail();
    }
    if (graph) FinishBatchGraph(*graph, {}, requests);
    if (peerDraft && graph->indirectVerify && requests.front()->state->mtpState->sampleProposal &&
        UsesNativeMtpServingGraphs() &&
        requests[0]->state->mtpState->proposalCount == 0 && engineOptions.mtp >= 3 &&
        (window || !requests[0]->state->mtpState->collectDraftPeak) &&
        threadTpOwner->TryDraftChain(*this, requests, *graph, engineOptions.mtp, window, peaks, hostPeaks)) return {};
    // Never retain a graph across proposal windows. The first (padded)
    // step establishes the rollback checkpoint. Arm the continuation only
    // after a real single-row step. For paged storage stay within the
    // detached writable tail and the same short/indexed QSA branch.
    const bool localContinuation = localDraft && peaks && deviceIds &&
        (!kvMemConfig.enabled || RequestBatchState::CanRebindKvMem(*this));
    const bool tpContinuation = threadTpOwner && threadTpOwner->peerMtp &&
        !requests.front()->state->mtpState->proposals.empty();
    if (rows == int(requests.size()) && captureEmbedding &&
        ((localContinuation && rows == 1) || tpContinuation) && graph->complete &&
        (graph->indirectVerify || (tpContinuation && kvMemConfig.enabled)) &&
        graph->finalHidden.dims == graph->hidden.dims && graph->finalHidden.dataType == graph->hidden.dataType) {
        auto stable = [&](size_t i) {
            const auto &a = graph->requests[i]->attention;
            auto &mtp = *requests[i]->state->mtpState;
            if (!a.pinnedDecodeMeta || a.decodeMeta.Count(0) != 2 || mtp.attentionState.UsesMediaPositions() ||
                (rows > 1 && (!mtp.sampleProposal || mtp.proposals.empty()))) return false;
            const int64_t end = int64_t(mtp.key.dims[1]) + engineOptions.mtp - int(mtp.proposals.size()) - 1;
            const auto blocks = mtp.attentionState.indexerBlockKeyTensors.find(block_cnt);
            if (blocks == mtp.attentionState.indexerBlockKeyTensors.end() || !blocks->second ||
                end > int64_t(Qwen4AxisCapacity(*blocks->second, 0)) * indexerCompressRatio) return false;
            if (kvMemConfig.enabled)
                return UsesDirectKvMemIndex(mtp.attentionState) && mtp.key.kvMemCache && mtp.value.kvMemCache &&
                    end <= Qwen4AxisCapacity(mtp.key, 1) && end <= Qwen4AxisCapacity(mtp.value, 1);
            return Qwen4IsPagedIndex(*blocks->second) && Qwen4IsPagedKV(mtp.key) && Qwen4IsPagedKV(mtp.value) &&
                end <= int64_t(mtp.key.pageIndex.size()) * mtp.key.pageLen &&
                end <= int64_t(mtp.value.pageIndex.size()) * mtp.value.pageLen &&
                (mtp.key.dims[1] > indexerBudget || end <= indexerBudget);
        };
        continuation = graph;
        for (size_t i = 0; i < requests.size(); ++i)
            if (!stable(i)) continuation = nullptr;
    }
    if (tpContinuation && !ThreadTpAllTrue(continuation != nullptr)) continuation = nullptr;
    if (!continuation) {
        nextHidden.resize(requests.size());
        for (size_t i = 0; i < requests.size(); ++i)
            Split(multiHidden, 1, i, i + 1, nextHidden[i]);
    }
    if (threadTpOwner) return sampleTp(logits);
    probabilities.assign(requests.size(), 1);
    std::vector<int> result(requests.size(), -1);
    for (size_t i = 0; i < requests.size(); ++i) {
        auto &mtp = *requests[i]->state->mtpState;
        Data row;
        Qwen4BatchView(row, logits, i, 1);
        if (mtp.sampleProposal) {
            SampleMtpDraftLogits(mtp, row, true, mtp.proposalCount,
                nextEmbeddingIds ? nextEmbeddingIds + i : nullptr, peaks ? peaks + i : nullptr);
            continue;
        }
        Data top;
        TopK(row, top, 1); top.ToDevice(CPU);
        auto *values = reinterpret_cast<float*>(top.cpuData);
        result[i] = int(values[0] + 1e-3f);
        if (useSubset) result[i] = mtpDraftSubsetIds.at(result[i]);
        if (mtp.collectDraftPeak) probabilities[i] = Qwen4TopProbability(row, values[1]);
    }
    // Queue sampling for the whole batch before any host readback.
    if (!nextEmbeddingIds) {
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &mtp = *requests[i]->state->mtpState;
            if (mtp.sampleProposal)
                Q4CudaCopyFromDeviceToHost(&result[i],
                    static_cast<int*>(mtp.sampledTokenIds.cudaData) + mtp.proposalCount - 1, sizeof(int));
        }
    }
    return result;
}

// The first proposal consumes all accepted rows and establishes the rollback
// checkpoint. The remaining proposals share one single-row QSA graph. Reserve
// the full suffix once so no page table or graph input moves between launches.
bool Qwen4ExpModel::ThreadTpState::TryDraftChain(Qwen4ExpModel &model,
        const std::vector<BatchedRequest*> &requests, BatchGraph &first, int count,
        AdaptiveDraftWindow *window, float *peaks, const float *hostPeaks) {
    auto &r = *requests.front();
    auto &mtp = *r.state->mtpState;
    const int rank = model.threadTpRank, device = devices[rank], layer = model.block_cnt;
    auto &pool = *r.state->batchState;
    // The continuation replays one graph for the entire suffix. Do not replay
    // a short-only graph past the index budget, even for its final proposal.
    const bool shortQsa = GraphPolicy::ShortQsa(model, 1, 1) && mtp.key.dims.size() == 3 &&
        qwen4::QsaFitsIndexBudget(mtp.key.dims[1], 1, model.indexerBudget);
    auto &owned = pool.Select(0, RequestBatchState::IndirectKey(1, 1), model.maxBatch, nullptr, shortQsa);
    const int world = int(devices.size());
    const auto range = qwen4_tp::VocabRange(DraftWidth(), world, rank);
    const auto blocks = mtp.attentionState.indexerBlockKeyTensors.find(layer);
    auto eligible = [&] {
        if (window && !rank && (!peaks || !hostPeaks)) return false;
        if (!owned || !owned->complete || !owned->indirectVerify || owned->device != device ||
            owned->requests.size() != 1 || !owned->tokenUpload.storage.cudaData ||
            owned->tokenUpload.storage.Count(0) != 1 || owned->logits.dataType != FLOAT32 ||
            owned->logits.Count(0) != size_t(range.second - range.first) || !owned->logits.cudaData ||
            !first.complete || first.logits.dims != owned->logits.dims || first.logits.dataType != FLOAT32 ||
            !mtp.sampleProposal || !mtp.proposals.empty() || r.positions.empty() ||
            r.tokens.size() != r.positions.size() || mtp.attentionState.UsesMediaPositions() ||
            !Qwen4IsPagedKV(mtp.key) || !Qwen4IsPagedKV(mtp.value) ||
            blocks == mtp.attentionState.indexerBlockKeyTensors.end() || !blocks->second ||
            !Qwen4IsPagedIndex(*blocks->second) || mtp.key.dims.size() != 3 ||
            (shortQsa && !qwen4::QsaFitsIndexBudget(mtp.key.dims[1], count - 1, model.indexerBudget)) ||
            int64_t(mtp.key.dims[1]) + count - 1 > int64_t(Qwen4AxisCapacity(*blocks->second, 0)) * model.indexerCompressRatio)
            return false;
        return qwen4::CanSampleMtpShards(devices, rank);
    };
    if (!AllTrue(rank, eligible())) return false;

    const int previous = mtp.key.dims[1];
    const int position = r.positions.back();
    // Reserve the proposal slots before staging the continuation. DraftGraphRows
    // uses an empty proposal vector to identify a padded first step.
    mtp.proposals.resize(count);
    r.position.CopyFrom(Data(FLOAT32, {1, 1}, {float(position + 1)}));
    auto &g = *owned;
    if (!AllTrue(rank, model.PrepareBatchGraph(owned, {}, requests, {&first.finalHidden}, 0, -1, nullptr, false, true) &&
                       !g.changed && g.complete && g.finalHidden.dims == g.hidden.dims &&
                       g.requests[0]->attention.decodeMeta.Count(0) == 2)) {
        mtp.proposals.clear();
        g.Reset();
        return false;
    }
    Qwen4ReservePagedAppend(mtp.key, previous + count - 1);
    Qwen4ReservePagedAppend(mtp.value, previous + count - 1);
    // Paged QSA writes full blocks only beyond the committed prefix. Only
    // the incomplete block needs a backup. Its logical length stays fixed.
    auto &attn = g.requests[0]->attention;
    const int tail = previous % model.indexerCompressRatio;
    auto copyTail = [&](bool save) {
        if (!tail) return;
        auto transfer = [&](Data &backup, Data &live, int width) {
            if (save) Q4Check(Qwen4PrepareDecodeGraphWorkspace(backup, FLOAT32,
                {model.indexerCompressRatio, width}, device), "Qwen4 MTP tail allocation failed.");
            Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                save ? backup.cudaData : live.cudaData, save ? live.cudaData : backup.cudaData,
                size_t(tail) * width * sizeof(float)), "Qwen4 MTP tail transfer failed.");
        };
        transfer(attn.qsaTailKeySnapshots[layer], *mtp.attentionState.indexerTailKeyTensors.at(layer),
                 model.indexerHeadDim);
        transfer(attn.qsaTailPositionSnapshots[layer], *mtp.attentionState.indexerTailPositionTensors.at(layer), 1);
    };
    copyTail(true);
    if (!g.draftReady) g.draftReady = Q4CudaEventCreate();
    draftGraphs[rank] = &g;
    shardLogits[rank] = &first.logits;
    Barrier();

    if (rank == 0) {
        if (window) sharedProposals.resize(count);
        for (int i = 0; i < world; ++i) {
            auto &other = *draftGraphs[i];
            auto &attention = other.requests.front()->attention;
            draftShards[i] = {nullptr, qwen4_tp::VocabRange(DraftWidth(), world, i).first,
                static_cast<float *>(other.tokenUpload.storage.cudaData),
                static_cast<float *>(attention.positionIds.cudaData),
                static_cast<int *>(attention.decodeMeta.cudaData)};
        }
    }
    // Adaptive sampling returns each proposal to the CPU. Start its disk
    // read while the next draft runs. The normal verifier checks the IDs.
    const bool warmRows = window && !rank && model.pleDiskReader && model.pleLayer > 0 &&
        !r.outputEnd && !r.output.empty() && model.pleDiskReader->GetStats().cacheBytes;
    int p1 = r.state->previousToken1 < 0 ? model.eosToken : r.state->previousToken1;
    int p2 = r.state->previousToken2 < 0 ? model.eosToken : r.state->previousToken2;
    std::vector<int32_t> rows;
    for (int step = 0; step < count; ++step) {
        if (step > 1) {
            Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                g.hidden.cudaData, g.finalHidden.cudaData, g.hidden.GetBytes()), "Qwen4 MTP hidden feedback failed.");
        }
        if (step > 0) Q4Check(g.complete.Launch(), "Qwen4 MTP continuation graph replay failed.");
        // Barriers order event submissions only. GPU 0 reads every completed
        // shard, then publishes the token and the next QSA coordinates to all peers.
        if (rank != 0) Q4CudaEventRecordCurrentThread(g.draftReady);
        Barrier();
        if (rank == 0) {
            for (int i = 0; i < world; ++i) {
                if (i) Q4CudaCurrentThreadStreamWaitEvent(draftGraphs[i]->draftReady);
                draftShards[i].logits = static_cast<const float *>(step ? draftGraphs[i]->logits.cudaData : shardLogits[i]->cudaData);
            }
            const auto out = mtp.PrepareDraftOutput(vocabSize, device, peaks);
            const Q4MtpDraftStep next{position + step + 1, previous + step};
            Q4Check(Q4CudaMtpSampleDraftShards(draftShards.data(), world, out,
                mtp.proposalTemperature, vocabSize, window ? &sharedProposals[step] : nullptr,
                step + 1 < count ? &next : nullptr,
                static_cast<const int *>(model.mtpDraftSubsetRows.cudaData)),
                "Qwen4 MTP chained sampling failed.");
            if (!window && step + 1 < count) Q4CudaEventRecordCurrentThread(g.draftReady);
        }
        ++mtp.proposalCount;
        if (window) {
            // Reading back the sampled ID also orders the mapped confidence
            // and the next step's inputs on all peers before the broadcast.
            using Action = AdaptiveDraftWindow::Action;
            Action choice = Action::Finish;
            if (!rank) {
                choice = window->Step(step, hostPeaks, Qwen4DraftClock());
                if (choice != Action::Discard) mtp.draftPeaks.push_back(*hostPeaks);
                if (warmRows && choice == Action::Continue && step + 1 < count) {
                    rows.clear();
                    if (!step) model.AppendPLEDiskRows(r.output.back(), p1, p2, rows);
                    model.AppendPLEDiskRows(sharedProposals[step], p1, p2, rows);
                    model.pleDiskReader->ReadAsync(rows);
                }
            }
            choice = Action(BroadcastToken(rank, int(choice)));
            if (choice != Action::Continue) {
                count = step + (choice != Action::Discard);
                break;
            }
        } else if (step + 1 < count) {
            Barrier();
            if (rank != 0) Q4CudaCurrentThreadStreamWaitEvent(draftGraphs[0]->draftReady);
        }
    }
    copyTail(false);
    // A page released here may be given to another request immediately.
    // Keep the blocking publication for page crossings and multiple owners.
    auto samePages = [previous](const Data &kv) {
        return kv.pageLen > 0 && int(kv.pageIndex.size()) == (previous + kv.pageLen - 1) / kv.pageLen;
    };
    auto &p = pendingDraft;
    if (r.overlapDraft && rank == 0 && !p.tokens)
        p.tokens = static_cast<int *>(Q4CudaTryHostMalloc(mtp.capacity * sizeof(int)));
    const bool async = !window && r.overlapDraft && AllTrue(rank, caches.size() == 1 && (rank || p.tokens) &&
        (rank || model.pinnedPleCtx || model.pleDiskReader) &&
        samePages(mtp.key) && samePages(mtp.value));
    if (async) {
        auto &slot = p.slots[rank];
        if (!slot.done) slot.done = Q4CudaEventCreate();
        if (!rank) {
            p.deviceTokens = mtp.sampledTokenIds.cudaData;
            if (!p.idsReady) p.idsReady = Q4CudaEventCreate();
            Q4Check(Q4CudaCopyFromDeviceToHostAsyncCurrentThread(
                p.tokens, p.deviceTokens, count * sizeof(int)), "Qwen4 MTP token readback failed.");
            Q4CudaEventRecordCurrentThread(p.idsReady);
        }
        slot.owner = r.state->mtpState;
    } else {
        if (rank == 0) {
            sharedProposals.resize(count);
            if (!window) Q4CudaCopyFromDeviceToHost(sharedProposals.data(), mtp.sampledTokenIds.cudaData, count * sizeof(int));
        }
        Barrier();
        mtp.proposals = sharedProposals;
        r.tokens = {mtp.proposals.back()};
        r.positions = {position + count};
    }
    Qwen4ResizeKVCache(mtp.key, previous);
    Qwen4ResizeKVCache(mtp.value, previous);
    // Rank 0 still reads peer graph pointers to launch the last sampler.
    // Retire each rank's slot only after those reads have finished.
    Barrier();
    draftGraphs[rank] = nullptr;
    return true;
}

void Qwen4ExpModel::GenerateMtpProposalBatch(const std::vector<BatchedRequest*> &requests, AdaptiveDraftWindow *window) {
    const int count = engineOptions.mtp;
    const float minP = DraftMinProbability();
    std::vector<BatchedRequest*> active = requests;
    std::vector<Data*> hidden;
    std::map<BatchedRequest*, RequestRuntimeCheckpoint> checkpoints;
    std::map<BatchedRequest*, std::pair<int, int>> lengths;
    for (auto *r : active) {
        auto &mtp = *r->state->mtpState;
        mtp.proposals.clear(); mtp.proposalCount = 0;
        mtp.sampleProposal = !r->config->IsSimpleGreedy();
        mtp.collectDraftPeak = minP > 0.f || window;
        if (window) mtp.draftPeaks.clear();
        mtp.proposalTemperature = r->config->temperature;
        hidden.push_back(&r->hidden);
    }
    if (active.empty() || count <= 0) return;
    Data *deviceTokens = nullptr;
    const Data &embedding = weight[languagePrefix + "embed_tokens.weight"];
    const int device = Q4CudaGetDevice();
    const auto draftDevice = SelectDeviceFromMap(deviceMap, block_cnt, block_cnt);
    if (!threadTpOwner && !threadTpState && threadTpRank < 0 &&
        (draftDevice == "cuda:" + std::to_string(device) || (draftDevice == "cuda" && device == 0)) &&
        HasDeviceEmbedding() && RequestBatchState::CanCaptureEmbedding(embedding, device) &&
        embedding.dims.size() == 2 && embedding.dims[0] <= (1 << 24) &&
        std::all_of(active.begin(), active.end(), [&](const auto *r) {
            return r->state->mtpState->sampleProposal && r->hidden.dataDevice == CUDA &&
                r->hidden.dataDeviceIds == embedding.dataDeviceIds;
        })) {
        auto &ids = active.front()->state->batchState->draftEmbeddingIds;
        // Sampling keeps every lane active. Step-major IDs feed the next GPU
        // embedding directly and are read back together for target verification.
        if (Qwen4PrepareDecodeGraphWorkspace(ids, FLOAT32, {count, int(active.size())}, device)) deviceTokens = &ids;
    }
    std::vector<Data> previous;
    float *peaks = nullptr;
    float *hostPeaks = nullptr;
    if ((minP > 0.f || window) && threadTpRank <= 0 && std::all_of(active.begin(), active.end(),
            [](const auto *r) { return r->state->mtpState->sampleProposal; })) {
        auto &pool = *active.front()->state->batchState;
        // TP already waits for the sampled IDs before returning each step.
        // Publish FP32 confidence with them, avoiding a second stream drain.
        if (threadTpOwner) {
            hostPeaks = static_cast<float*>(pool.hostDraftPeaks.EnsurePinnedHost(active.size() * sizeof(float)));
            if (hostPeaks) peaks = static_cast<float*>(Q4CudaHostDevicePointer(hostPeaks));
        }
        if (!peaks) {
            hostPeaks = nullptr;
            Q4Check(Qwen4PrepareDecodeGraphWorkspace(pool.draftPeaks, FLOAT32, {int(active.size())}, device),
                "Qwen4 batched MTP confidence buffer allocation failed.");
            peaks = static_cast<float*>(pool.draftPeaks.cudaData);
        }
    }
    if (window && threadTpRank <= 0) window->BeginSequence(int(active.size()), Qwen4DraftClock());
    BatchGraph *continuation = nullptr;
    // Warm only the new n-gram rows for host-visible candidates, overlapping
    // the next proposal. The verifier still validates the complete row list.
    const bool warmRows = threadTpRank <= 0 && pleDiskReader && pleLayer > 0 &&
        !deviceTokens && count > 1 && pleDiskReader->GetStats().cacheBytes;
    std::vector<int32_t> newRows;
    for (int step = 0; step < count && !active.empty(); ++step) {
        std::vector<Data> next;
        std::vector<float> probabilities;
        Data inputIds;
        float *nextIds = nullptr;
        if (deviceTokens) {
            const size_t offset = size_t(step) * active.size();
            nextIds = static_cast<float*>(deviceTokens->cudaData) + offset;
            if (step > 0) {
                inputIds.FakeFrom(*deviceTokens, (offset - active.size()) * sizeof(float));
                inputIds.Resize({1, int(active.size())});
            }
        }
        auto tokens = RunMtpDraftBatch(active, hidden, next, probabilities,
            deviceTokens && step > 0 ? &inputIds : nullptr, nextIds, peaks, continuation, window, hostPeaks);
        // A chained TP draft has already committed the complete proposal vector.
        if (tokens.empty()) {
            const size_t actual = active.front()->state->mtpState->proposals.size();
            Q4Check(step == 0 && active.size() == 1 && actual &&
                (window ? actual <= size_t(count) : actual == size_t(count)), "Qwen4 incomplete draft chain.");
            return;
        }
        bool stop = false;
        if (hostPeaks)
            std::copy_n(hostPeaks, probabilities.size(), probabilities.begin());
        else if (peaks)
            Q4CudaCopyFromDeviceToHost(probabilities.data(), peaks, probabilities.size() * sizeof(float));
        if (window) {
            using Action = AdaptiveDraftWindow::Action;
            Action choice = Action::Finish;
            if (threadTpRank <= 0) {
                choice = window->Step(step, probabilities.data(), Qwen4DraftClock());
                if (choice != Action::Discard) {
                    for (size_t i = 0; i < active.size(); ++i)
                        active[i]->state->mtpState->draftPeaks.push_back(probabilities[i]);
                }
            }
            if (threadTpOwner) choice = Action(threadTpOwner->BroadcastToken(threadTpRank, int(choice)));
            if (choice == Action::Discard) break;
            stop = choice == Action::Finish;
        } else if (minP > 0.f) {
            bool confident = true;
            if (peaks) {
                confident = std::all_of(probabilities.begin(), probabilities.end(), [minP](float p) { return p >= minP; });
            } else if (threadTpRank <= 0) {
                confident = std::all_of(active.begin(), active.end(), [&](const auto *r) {
                    const auto &mtp = *r->state->mtpState;
                    return !mtp.sampleProposal || mtp.LastProposalPeak() >= minP;
                });
            }
            stop = !ThreadTpAllTrue(confident);
            if (stop && step > 0) break;
        }
        std::vector<BatchedRequest*> remaining;
        hidden.clear();
        for (size_t i = 0; i < active.size(); ++i) {
            auto *r = active[i]; auto &mtp = *r->state->mtpState;
            if (step == 0 && count > 1 && !stop) {
                lengths[r] = {mtp.key.dims[1], mtp.value.dims[1]};
                CaptureRequestRuntimeCheckpoint(mtp.attentionState,
                    {{block_cnt, mtp.key.dims[1]}}, checkpoints[r]);
            }
            if (!mtp.sampleProposal && probabilities[i] < minP) {
                if (step == 0) mtp.targetCheckpointPrepared = false;
                continue;
            }
            if (warmRows && !stop && step + 1 < count && !r->outputEnd &&
                !r->output.empty() && tokens[i] >= 0) {
                const auto &state = *r->state;
                int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                if (!step) AppendPLEDiskRows(r->output.back(), p1, p2, newRows);
                else {
                    AdvancePLEHistory(r->output.back(), eosToken, p1, p2);
                    const size_t n = mtp.proposals.size();
                    if (n > 1) AdvancePLEHistory(mtp.proposals[n - 2], eosToken, p1, p2);
                    AdvancePLEHistory(mtp.proposals.back(), eosToken, p1, p2);
                }
                AppendPLEDiskRows(tokens[i], p1, p2, newRows);
            }
            mtp.proposals.push_back(tokens[i]);
            r->tokens = {tokens[i]}; r->positions = {r->positions.back() + 1};
            remaining.push_back(r);
            if (!continuation) hidden.push_back(&next[i]);
        }
        if (!newRows.empty()) {
            pleDiskReader->ReadAsync(newRows);
            newRows.clear();
        }
        // Moving the vector preserves each Data object's address; views in
        // hidden remain valid until the next complete draft call has consumed it.
        previous = std::move(next);
        active = std::move(remaining);
        if (stop) break;
    }
    for (auto &entry : checkpoints) {
        auto &mtp = *entry.first->state->mtpState;
        Qwen4ResizeKVCache(mtp.key, lengths[entry.first].first);
        Qwen4ResizeKVCache(mtp.value, lengths[entry.first].second);
        RestoreRequestRuntimeCheckpoint(mtp.attentionState, entry.second);
    }
    if (deviceTokens) {
        const int kept = int(requests.front()->state->mtpState->proposals.size());
        std::vector<float> ids(size_t(kept) * requests.size());
        Q4CudaCopyFromDeviceToHost(ids.data(), deviceTokens->cudaData, ids.size() * sizeof(float));
        for (size_t i = 0; i < requests.size(); ++i) {
            auto &proposals = requests[i]->state->mtpState->proposals;
            for (int step = 0; step < kept; ++step)
                proposals[step] = int(ids[size_t(step) * requests.size() + i]);
            requests[i]->tokens.front() = proposals.back();
        }
    }
}

} // namespace q4core
