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
#include "devices/cuda/qwen4-compact-head.h"
#include "devices/cuda/cuda-gguf-projections.h"
#include "utils/dflash_sampling.h"
#include "utils/adaptive_draft.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_helpers.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_tp.h"
#include "qwen4_exp_hybrid.h"
#include "models/qwen4_paged_cache.h"
#include "devices/cpu/alivethreadpool.h"
#include "executor.h"
#include "gguf.h"
#include "utils.h"
#include "moe_cache_config.h"
#include "utils/cuda_cache_budget.h"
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

#include "qwen4_exp_decode_scope.h"
#include "qwen4_exp_draft_graph.h"

namespace q4core {
    int Qwen4ExpModel::SampleMtpDraftLogits(MtpRuntimeState &state, const Data &shard,
            bool deviceSampling, int sampledTokenOffset, float *embeddingToken, float *peak) {
        // Draw once from the global vocabulary. Rank zero retains the same q row
        // and sampled ID for rejection sampling. Every shard consumes that ID.
        if (threadTpOwner) {
            Q4Check(!deviceSampling, "Qwen4 TP sampled drafts require a shared token.");
            threadTpOwner->GatherLogits(threadTpRank, shard, {}, {}, true);
            if (threadTpRank != 0) {
                ++state.proposalCount;
                return threadTpOwner->BroadcastToken(threadTpRank, -1);
            }
        }
        const Data &logits = threadTpOwner ? threadTpOwner->gatheredLogits : shard;
        const int slot = state.proposalCount;
        Q4Check(!deviceSampling || sampledTokenOffset == slot,
                        "Qwen4-Exp MTP proposal slot is out of sync.");
        Q4Check(logits.dataDevice == CUDA && logits.cudaData,
                        "Qwen4-Exp sampled MTP proposals require CUDA logits.");
        const int device = logits.dataDeviceIds.empty() ? Q4CudaGetDevice() : logits.dataDeviceIds.front();
        Qwen4CudaDeviceGuard guard({device});
        const bool subset = mtpDraftSubsetRows.cudaData != nullptr;
        const int vocab = subset ? mtpDraftSubsetRows.dims[0] : logits.dims.back();
        auto out = state.PrepareDraftOutput(vocab, device, peak);
        if (embeddingToken) out.floatToken = embeddingToken;
        const float *values = static_cast<const float *>(logits.cudaData);
        Q4Check(subset
            ? (logits.dims.back() == (threadTpOwner ? threadTpOwner->DraftWidth() : int(mtpDraftSubsetIds.size())) &&
               Q4CudaMtpSampleDraftSubset(values, static_cast<const int *>(mtpDraftSubsetRows.cudaData),
                                               vocab, state.proposalTemperature, out))
            : Q4CudaMtpSampleDraftLogits(values, out.logits, out.logsumexp, out.token, out.floatToken,
                                              &state.proposalTemperature, 1, vocab, out.peakProbability),
            "Qwen4-Exp MTP proposal sampling failed.");
        ++state.proposalCount;
        if (deviceSampling) return -1;
        int sampledProposalToken = -1;
        Q4CudaCopyFromDeviceToHost(&sampledProposalToken, out.token, sizeof(sampledProposalToken));
        return threadTpOwner ? threadTpOwner->BroadcastToken(threadTpRank, sampledProposalToken) : sampledProposalToken;
    }

    Q4MtpDraftOutput Qwen4ExpModel::MtpRuntimeState::PrepareDraftOutput(int vocab, int device, float *peak) {
        const int slot = proposalCount;
        Q4Check(slot >= 0 && slot < capacity,
            "Qwen4-Exp MTP proposal slot is out of sync.");
        if (!peak && collectDraftPeak) {
            Q4Check(Qwen4PrepareDecodeGraphWorkspace(proposalPeakProbability,
                DataType::FLOAT32, {1}, device), "Qwen4 MTP confidence buffer allocation failed.");
            peak = static_cast<float*>(proposalPeakProbability.cudaData);
        }
        Q4Check(
            Qwen4PrepareDecodeGraphWorkspace(proposalLogits,
                DataType::FLOAT32, {capacity, vocab}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(proposalLogsumexp,
                DataType::FLOAT32, {capacity}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(sampledTokenIds,
                DataType::INT32, {capacity}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(sampledTokenValues,
                DataType::FLOAT32, {capacity}, device),
            "Qwen4-Exp MTP proposal buffers could not be allocated.");
        return {static_cast<float*>(proposalLogits.cudaData) + size_t(slot) * vocab,
                static_cast<float*>(proposalLogsumexp.cudaData) + slot,
                static_cast<int*>(sampledTokenIds.cudaData) + slot,
                static_cast<float*>(sampledTokenValues.cudaData) + slot, peak};
    }

    float Qwen4ExpModel::MtpRuntimeState::LastProposalPeak() const {
        Q4Check(proposalCount > 0 && proposalPeakProbability.cudaData,
            "Qwen4 sampled MTP confidence is missing.");
        float peak = 0.f;
        Q4CudaCopyFromDeviceToHost(&peak, proposalPeakProbability.cudaData, sizeof(peak));
        return peak;
    }

    std::vector<int> Qwen4ExpModel::SampleThreadTpMtpBatch(const std::vector<MtpRuntimeState*> &states,
                                                          const Data &shard, float *peaks) {
        auto &tp = *threadTpOwner;
        const auto *subset = static_cast<const int *>(mtpDraftSubsetRows.cudaData);
        std::vector<Q4MtpDraftOutput> outputs;
        std::vector<float> temperatures;
        auto prepare = [&] {
            outputs.resize(states.size());
            temperatures.resize(states.size());
            for (size_t i = 0; i < states.size(); ++i) {
                outputs[i] = states[i]->PrepareDraftOutput(tp.vocabSize, tp.devices.front(), peaks ? peaks + i : nullptr);
                temperatures[i] = states[i]->proposalTemperature;
            }
            tp.sharedProposals.resize(states.size());
        };
        tp.GatherLogits(threadTpRank, shard, [&] {
            prepare();
            Q4Check(Q4CudaMtpSampleDraftLogitsBatch(static_cast<const float*>(tp.gatheredLogits.cudaData),
                outputs.data(), temperatures.data(), tp.sharedProposals.data(), int(states.size()), tp.vocabSize,
                subset, tp.DraftWidth()),
                "Qwen4 TP batched MTP proposal sampling failed.");
        }, [&] {
            const int world = int(tp.devices.size());
            if (!tp.peerMtp || (states.size() != 1 && world != 2) ||
                !qwen4::CanSampleMtpShards(tp.devices, 0)) return false;
            for (int r = 0; r < world; ++r) {
                const auto range = qwen4_tp::VocabRange(tp.DraftWidth(), world, r);
                if (tp.shardLogits[r]->Count(0) != states.size() * (range.second - range.first)) return false;
                tp.draftShards[r] = {static_cast<const float *>(tp.shardLogits[r]->cudaData), range.first};
            }
            if (states.size() > 1) {
                prepare();
                Q4Check(Q4CudaMtpSampleDraftShardsBatch(tp.draftShards.data(), world,
                    outputs.data(), temperatures.data(), tp.sharedProposals.data(), int(states.size()),
                    tp.vocabSize, subset, tp.DraftWidth()), "Qwen4 TP batched MTP peer sampling failed.");
                return true;
            }
            const auto out = states.front()->PrepareDraftOutput(tp.vocabSize, tp.devices.front(), peaks);
            tp.sharedProposals.resize(1);
            Q4Check(Q4CudaMtpSampleDraftShards(tp.draftShards.data(), world, out,
                states.front()->proposalTemperature, tp.vocabSize, tp.sharedProposals.data(), nullptr, subset),
                "Qwen4 TP MTP peer sampling failed.");
            return true;
        }, true);
        for (auto *state : states) ++state->proposalCount;
        auto result = tp.sharedProposals;
        tp.Barrier();
        return result;
    }

    bool Qwen4ExpModel::TryRunMtpDraftFullGraph(
            MtpRuntimeState &state, const Data &targetHidden, const Data &inputEmbeds,
            const Data &positions, int segmentKey, bool deviceSampling,
            Data *sampledTokenIds, Data *sampledTokenValues, int sampledTokenOffset,
            Data *nextMultiHidden, float *topProbability, int &token,
            const Data *tokenIds) {
        const int sequence = targetHidden.dims[1];
        if (!UseFullHybridGraph() ||
            sequence < 1 || sequence > indexerCompressRatio ||
            indexerCompressRatio <= 0 || indexerBudget <= 0 || GetKVCacheInCPU() ||
            state.key.dims.size() != 3 || state.key.dims[1] <= 0 ||
            !state.draftGraphState || mtpMoeWeights.size() <= 2) return false;
        const int device = Q4CudaGetDevice();
        const int previousLength = state.key.dims[1];
        const bool hybrid = Q4CudaUseMoeHybrid(mtpMoeWeights.data(), mtpMoeWeights.size());
        if (hybrid && !Q4CudaNativeMoeGraphOwner(mtpMoeWeights.data(), mtpMoeWeights.size(), 1))
            return false;
        const bool dense = previousLength < indexerBudget;
        const int sparseWidth = dense ? Qwen4DenseGraphWidth(previousLength + sequence,
            indexerBudget + indexerCompressRatio - 1) : indexerBudget + indexerCompressRatio - 1;
        auto &entry = state.draftGraphState->fullSegments[{segmentKey, dense ? -sparseWidth : 0}];
        if (!entry) entry = std::make_unique<MtpDraftCudaGraphState::FullSegment>();
        auto &full = *entry;
        auto &attention = full.attention;
        const bool graphEmbedding = tokenIds != nullptr;
        if (graphEmbedding) {
            if (sequence > (std::numeric_limits<int>::max() - 1) / 2 ||
                !Qwen4PrepareDecodeGraphWorkspace(full.controlInputs, FLOAT32, {2 * sequence + 1}, device)) return false;
            auto bindControl = [&](Data &view, int offset, DataType type, const std::vector<int> &dims) {
                void *pointer = static_cast<uint8_t *>(full.controlInputs.cudaData) + offset * sizeof(float);
                if (view.cudaData == pointer && view.dataType == type && view.dims == dims) return;
                view.FreeSpace();
                Qwen4BorrowCudaStorage(view, full.controlInputs);
                view.cudaData = pointer;
                view.dataType = type; view.UpdateUnitSize(); view.Resize(dims);
                view.expansionDims = dims; view.expansionSize = view.Count(0);
                view.expansionBytes = view.GetBytes();
            };
            bindControl(full.sourceTokenIds, 0, FLOAT32, {1, sequence});
            bindControl(attention.positionIds, sequence, FLOAT32, {1, sequence});
            bindControl(attention.decodeMeta, 2 * sequence, INT32, {1});
        }
        std::vector<uint64_t> signature;
        if (!PrepareFullAttentionGraphStorage(block_cnt, state.key, state.value,
                state.attentionState, sequence, device, &attention.verification, signature)) return false;
        signature.insert(signature.end(), {(uint64_t)sparseWidth, (uint64_t)hybrid,
            (uint64_t)(uintptr_t)(sampledTokenIds ? sampledTokenIds->cudaData : nullptr),
            (uint64_t)(uintptr_t)(sampledTokenValues ? sampledTokenValues->cudaData : nullptr),
            (uint64_t)(deviceSampling ? sampledTokenOffset + 1 : 0),
            (uint64_t)state.sampleProposal, (uint64_t)graphEmbedding});
        if (full.signature != signature) {
            full.graph.Reset();
            for (auto *piece : {&full.prefix, &full.shared, &full.tail})
                state.draftGraphState->DestroySegment(*piece);
            full.signature = signature;
            full.unavailable = false;
        }
        if (full.unavailable) return false;
        attention.device = device;
        if (!Qwen4PrepareDecodeGraphTensor(full.sourceHidden, targetHidden, device) ||
            !Qwen4PrepareDecodeGraphWorkspace(attention.decodeMeta, INT32, {1}, device) ||
            !Qwen4PrepareDecodeGraphWorkspace(full.greedy, FLOAT32, {2}, device)) return false;
        if (graphEmbedding) {
            if (positions.dataDevice != CPU || positions.dataType != FLOAT32 || !positions.cpuData ||
                tokenIds->dataType != FLOAT32 || tokenIds->Count(0) != (uint64_t)sequence ||
                !Qwen4PrepareDecodeGraphWorkspace(full.sourceTokenIds, FLOAT32, {1, sequence}, device) ||
                !Qwen4PrepareDecodeGraphWorkspace(attention.positionIds, FLOAT32, {1, sequence}, device)) return false;
            // The pinned buffer outlives async uploads and is reused only after
            // its producer event, including a subsequent scheduler worker.
            if (full.inputCopied) Q4CudaEventSynchronize(full.inputCopied);
            const size_t controlCount = (size_t)sequence * 2 + 1;
            if (full.pinnedCapacity < controlCount) {
                Q4CudaHostFree(full.pinnedInputs);
                full.pinnedInputs = (float *)Q4CudaHostMalloc(controlCount * sizeof(float));
                full.pinnedCapacity = controlCount;
            }
            if (!full.pinnedInputs) return false;
            std::memcpy(full.pinnedInputs + sequence, positions.cpuData, sequence * sizeof(float));
            const int32_t previous = previousLength;
            std::memcpy(full.pinnedInputs + 2 * sequence, &previous, sizeof(previous));
            int first = 0;
            if (tokenIds->dataDevice == CPU && tokenIds->cpuData)
                std::memcpy(full.pinnedInputs, tokenIds->cpuData, sequence * sizeof(float));
            else {
                if (tokenIds->dataDevice != CUDA || !tokenIds->cudaData || tokenIds->multiDeviceData ||
                    !Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(full.sourceTokenIds.cudaData,
                        tokenIds->cudaData, sequence * sizeof(float))) return false;
                first = sequence;
            }
            // Tokens, positions and cache length share one stable upload.
            if (!Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                    static_cast<uint8_t *>(full.controlInputs.cudaData) + first * sizeof(float),
                    full.pinnedInputs + first, (controlCount - first) * sizeof(float))) return false;
            if (!full.inputCopied) full.inputCopied = Q4CudaEventCreate();
            Q4CudaEventRecordCurrentThread(full.inputCopied);
        } else {
            if (!Qwen4PrepareDecodeGraphTensor(full.sourceEmbeds, inputEmbeds, device) ||
                !Qwen4PrepareDecodeGraphTensor(attention.positionIds, positions, device)) return false;
            if (!attention.pinnedDecodeMeta)
                attention.pinnedDecodeMeta = (int32_t *)Q4CudaHostMalloc(sizeof(int32_t));
            if (!attention.pinnedDecodeMeta) return false;
            attention.pinnedDecodeMeta[0] = previousLength;
            Q4Check(Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                attention.decodeMeta.cudaData, attention.pinnedDecodeMeta, sizeof(int32_t)),
                "Qwen4 draft graph metadata upload failed");
        }
        const int blocks = Qwen4AxisCapacity(*state.attentionState.indexerBlockKeyTensors[block_cnt], 0);
        if (!Qwen4PrepareDecodeGraphWorkspace(attention.qsaScoreWorkspaces[block_cnt], FLOAT32,
                {sequence, blocks}, device) ||
            !Qwen4PrepareDecodeGraphWorkspace(attention.qsaSelectedWorkspaces[block_cnt], INT32,
                {sequence, dense ? 1 : indexerBudget / indexerCompressRatio}, device)) return false;
        if (dense) {
            auto &indices = attention.denseIndices[sparseWidth];
            if (!indices.cudaData) {
                if (!Qwen4PrepareDecodeGraphWorkspace(indices, INT32, {sequence, sparseWidth}, device)) return false;
                std::vector<int32_t> values(sequence * sparseWidth);
                for (size_t i = 0; i < values.size(); ++i) values[i] = i % sparseWidth;
                Q4CudaCopyFromHostToDevice(indices.cudaData, values.data(), values.size() * sizeof(int32_t));
            }
        }
        auto &rawKeys = attention.verification.qsaRawKeys[block_cnt];
        rawKeys.Resize({sequence, indexerHeadDim});
        const int oldTail = previousLength % indexerCompressRatio;
        // Preserve the old tail only when replay completes a block for the
        // host mirror. This also covers multi-row speculative recovery.
        if (oldTail && sequence >= indexerCompressRatio - oldTail) {
            auto &keys = attention.qsaTailKeySnapshots[block_cnt];
            auto &pos = attention.qsaTailPositionSnapshots[block_cnt];
            if (!Qwen4PrepareDecodeGraphWorkspace(keys, FLOAT32, {indexerCompressRatio, indexerHeadDim}, device) ||
                !Qwen4PrepareDecodeGraphWorkspace(pos, FLOAT32, {indexerCompressRatio}, device)) return false;
            Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(keys.cudaData,
                state.attentionState.indexerTailKeyTensors[block_cnt]->cudaData,
                oldTail * indexerHeadDim * sizeof(float)) &&
                Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(pos.cudaData,
                state.attentionState.indexerTailPositionTensors[block_cnt]->cudaData, oldTail * sizeof(float)),
                "Qwen4 draft QSA snapshot failed");
        }
        const bool subset = state.sampleProposal || !deviceSampling;
        if (subset) PrepareMtpDraftSubsetHead();
        const bool useSubset = subset && !mtpDraftSubsetIds.empty();
        if (!useSubset) PrepareMtpDraftLmHeadWeight();
        const std::string prefix = "mtp.layers.0.";
        auto runPrefix = [&] {
            if (graphEmbedding) Embedding(full.sourceTokenIds,
                weight[languagePrefix + "embed_tokens.weight"], full.sourceEmbeds);
            Data normEmbeds, projectedEmbeds, normHidden, projectedHidden;
            Data attentionInput, attentionInjection, attentionOutput;
            RMSNorm(full.sourceEmbeds, weight["mtp.pre_fc_norm_embedding.weight"], rms_norm_eps, normEmbeds);
            Linear(normEmbeds, weight["mtp.fc_embedding.weight"], Data(), projectedEmbeds);
            RMSNorm(full.sourceHidden, weight["mtp.pre_fc_norm_hidden.weight"], rms_norm_eps, normHidden);
            normHidden.Reshape({1, sequence * hcCount, embed_dim});
            Linear(normHidden, weight["mtp.fc_hidden.weight"], Data(), projectedHidden);
            projectedHidden.Reshape({1, sequence, hcCount, embed_dim});
            projectedEmbeds.Reshape({1, sequence, 1, embed_dim});
            Qwen4CastLike(projectedEmbeds, projectedHidden);
            RepeatAddTo(projectedHidden, projectedEmbeds, 2, hcCount);
            projectedHidden.Reshape({1, sequence, hcCount * embed_dim});
            HyperRead(projectedHidden,prefix+"attn_hyper_connection.",attentionInput,&attentionInjection,nullptr,nullptr,nullptr,dataType);
            Q4Check(RunFullAttentionGraph(block_cnt, prefix + "self_attn.", attentionInput,
                state.key, state.value, state.attentionState, &attention, device, sparseWidth,
                dense, false, &attention.verification, attentionOutput), "Qwen4 draft graph attention failed");
            Data lastHidden, lastAttention, lastInjection;
            const Data *hidden = &projectedHidden, *output = &attentionOutput, *injection = &attentionInjection;
            if (sequence > 1) {
                Split(projectedHidden, 1, sequence - 1, sequence, lastHidden);
                Split(attentionOutput, 1, sequence - 1, sequence, lastAttention);
                Split(attentionInjection, 1, sequence - 1, sequence, lastInjection);
                hidden = &lastHidden; output = &lastAttention; injection = &lastInjection;
            }
            HyperRead(*hidden,prefix+"mlp_hyper_connection.",full.mlpInput,&full.mlpInjection,
                output,injection,&full.afterAttention);
            if (hybrid) {
                Data flattened, router;
                flattened.FakeFrom(full.mlpInput, 0); flattened.Resize({1, embed_dim});
                Linear(flattened, weight[prefix + "mlp.gate.weight"], Data(), router);
                ToDataType(router, FLOAT32);
                SelectMoEExperts(router, full.moe.index, full.moe.score);
            }
        };
        auto runShared = [&] {
            Data input, gateUp, hidden, gate, projected;
            input.FakeFrom(full.mlpInput, 0); input.Resize({1, embed_dim});
            RunSharedExpert(prefix + "mlp.", input, gateUp, hidden, gate, projected);
            ToDataType(projected, full.moe.result.sharedOutput, FLOAT32);
        };
        auto runTail = [&] {
            if (hybrid) {
                full.moeOutput.Reshape({1, 1, embed_dim});
                full.moe.result.sharedOutput.Reshape({1, 1, embed_dim});
                AddTo(full.moeOutput, full.moe.result.sharedOutput);
            } else RunMoE(draftMoePlan, full.mlpInput, full.moeOutput);
            Data sampleHidden, top;
            HyperRead(full.afterAttention,"mtp.hyper_connection_mixer.",sampleHidden,nullptr,
                &full.moeOutput,&full.mlpInjection,&full.multiHidden);
            ProjectMtpDraftLogits(sampleHidden, useSubset, full.logits);
            if (state.sampleProposal) return;
            if (deviceSampling) {
                Q4Check(Q4CudaGreedySamplingWithFloatOutput((float *)full.logits.cudaData,
                    (int *)sampledTokenIds->cudaData + sampledTokenOffset,
                    (float *)sampledTokenValues->cudaData + sampledTokenOffset, 1, full.logits.dims.back()),
                    "Qwen4 draft graph device sampling failed");
            } else {
                TopK(full.logits, top, 1);
                Q4Check(Q4CudaQwen4TopProbabilityFromTopK((float *)full.logits.cudaData,
                    (float *)full.greedy.cudaData, full.logits.dims.back(), (float *)top.cudaData),
                    "Qwen4 draft graph sampling failed");
            }
        };
        if (full.graph) {
            Q4Check(full.graph.Launch(), "Qwen4 draft full graph replay failed");
        } else {
            // Capture all GPU work, including QSA and selection. Host experts
            // are replaced by the same mailbox child graph as target decode.
            state.draftGraphState->RunPrefix(full.prefix, runPrefix, true);
            if (hybrid) {
                auto shared = [&] { state.draftGraphState->RunPrefix(full.shared, runShared, true); };
                Data output;
                full.moe.outputTarget = &full.moeOutput;
                RunMoE(draftMoePlan, full.mlpInput, output, false, nullptr, &full.moe, shared);
                Q4Check(full.moe.result.sharedDeferred && !full.moe.result.peerOutput &&
                    Qwen4PrepareDecodeGraphTensor(full.moeOutput, output, device),
                    "Qwen4 draft graph requires an owned hybrid MoE output");
            }
            state.draftGraphState->RunPrefix(full.tail, runTail, true);
            if (full.prefix.captured && full.tail.captured && (!hybrid || full.shared.captured)) {
                Q4CudaSyncCurrentThreadStream();
                std::vector<const void *> children{full.prefix.graph};
                std::vector<void *> handles;
                if (hybrid) {
                    Data input;
                    input.FakeFrom(full.mlpInput, 0); input.Resize({1, embed_dim});
                    const void *storage = full.moeOutput.cudaData;
                    void *child = nullptr;
                    void *handle = Q4CudaCreateNativeMoeFullGraph(input, full.moe.index, full.moe.score,
                        full.moeOutput, mtpMoeWeights.data(), mtpMoeWeights.size(), block_cnt,
                        full.shared.graph, &child);
                    Q4Check(storage == full.moeOutput.cudaData,
                        "Qwen4 draft mailbox graph replaced its captured output");
                    full.moeOutput.Reshape({1, 1, embed_dim});
                    if (handle) handles.push_back(handle);
                    if (child) children.push_back(child);
                    full.unavailable = !handle || !child;
                }
                children.push_back(full.tail.graph);
                if (full.unavailable) {
                    for (void *handle : handles) Q4CudaReleaseNativeMoeFullGraph(handle);
                } else full.unavailable = !full.graph.Compose(children, std::move(handles));
                if (full.unavailable) {
                    Q4CudaClearThreadError(); Q4CudaClearGraphError();
                    std::fprintf(stderr, "[fastq4] Qwen4 draft full graph unavailable: cuda:%d rows=%d slot=%d.\n",
                        device, sequence, segmentKey);
                } else std::fprintf(stderr, "[fastq4] Qwen4 draft full graph ready: cuda:%d rows=%d slot=%d dense=%d.\n",
                    device, sequence, segmentKey, int(dense));
            }
        }
        const int length = previousLength + sequence;
        const int completed = ((oldTail + sequence) / indexerCompressRatio) * indexerCompressRatio;
        auto &request = state.attentionState;
        if (completed && !UsesDirectKvMemIndex(request) &&
            !Qwen4IsPagedIndex(*request.indexerBlockKeyTensors[block_cnt])) {
            int queued = previousLength - oldTail;
            auto &transfer = request.indexerHostMirrorTransfers[block_cnt];
            if (oldTail) {
                Data keys, pos;
                keys.FakeFrom(attention.qsaTailKeySnapshots[block_cnt], 0); keys.Resize({oldTail, indexerHeadDim});
                pos.FakeFrom(attention.qsaTailPositionSnapshots[block_cnt], 0); pos.Resize({oldTail});
                transfer->Queue(keys, pos, queued, oldTail, indexerHeadDim);
                queued += oldTail;
            }
            const int rows = completed - oldTail;
            if (rows) {
                Data keys, pos;
                keys.FakeFrom(rawKeys, 0); keys.Resize({rows, indexerHeadDim});
                pos.FakeFrom(attention.positionIds, 0); pos.Resize({rows});
                transfer->Queue(keys, pos, queued, rows, indexerHeadDim);
            }
        }
        Qwen4ResizeKVCache(state.key, length); Qwen4ResizeKVCache(state.value, length);
        request.geometricCacheGrowthReadyLayers.insert(block_cnt);
        request.indexerTailKeyTensors[block_cnt]->Resize({length % indexerCompressRatio, indexerHeadDim});
        request.indexerTailPositionTensors[block_cnt]->Resize({length % indexerCompressRatio});
        request.indexerBlockKeyTensors[block_cnt]->Resize({length / indexerCompressRatio, indexerHeadDim});
        if (nextMultiHidden) {
            nextMultiHidden->FreeSpace(); Qwen4BorrowCudaStorage(*nextMultiHidden, full.multiHidden);
        }
        token = -1;
        if (state.sampleProposal) {
            token = SampleMtpDraftLogits(state, full.logits, deviceSampling, sampledTokenOffset);
        } else if (!deviceSampling) {
            float result[2];
            Q4CudaCopyFromDeviceToHost(result, full.greedy.cudaData, sizeof(result));
            token = int(result[0] + 1e-3f);
            if (useSubset) {
                Q4Check(token >= 0 && token < int(mtpDraftSubsetIds.size()), "MTP draft graph token out of range");
                token = mtpDraftSubsetIds[token];
            }
            if (topProbability) *topProbability = result[1];
        }
        return true;
    }

    void Qwen4ExpModel::RunMtpEmbedding(const Data &tokenIds, Data &embeddings) {
        auto &embeddingWeight = this->weight[languagePrefix + "embed_tokens.weight"];
        // Target and draft share the embedding table. Query its resident PP
        // device, then transfer only the selected rows to the draft device.
        // Moving the table here makes every verification move it back again.
        if (!threadTpState && threadTpRank < 0 && deviceMap.size() > 1 &&
            embeddingWeight.dataDevice == CUDA && embeddingWeight.cudaData &&
            !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds.size() == 1) {
            std::map<int, int> ratios;
            const auto placement = SelectDeviceFromMap(deviceMap, block_cnt, block_cnt);
            const auto devices = ParseDeviceIds(placement, "cuda", ratios);
            if (devices.size() == 1 && devices.front() != embeddingWeight.dataDeviceIds.front()) {
                const int owner = embeddingWeight.dataDeviceIds.front(), draft = devices.front();
                // Device-generated token IDs can be borrowed slices. Own the
                // tiny input before transferring it across devices.
                Data ids;
                ids.CopyFrom(tokenIds);
                ids.ToDevice(CPU);
                ApplyDeviceMap({{"cuda:" + std::to_string(owner), 1}}, 1, 1);
                Q4CudaSetDevice(owner);
                Embedding(ids, embeddingWeight, embeddings);
                Q4CudaSyncCurrentThreadStream();
                embeddings.ToDevice(CUDA, std::vector<int>{draft});
                ApplyDeviceMap(deviceMap, block_cnt, block_cnt);
                Q4CudaSetDevice(draft);
                return;
            }
        }
        Embedding(tokenIds, embeddingWeight, embeddings);
    }

    int Qwen4ExpModel::RunMtpDraft(
            MtpRuntimeState &state,
            const Data &targetHiddenStates,
            const std::vector<int> &inputTokens,
            const std::vector<int> &positions,
            Data *nextMultiHidden,
            bool sampleToken,
            const Data *deviceTokenIds,
            Data *sampledTokenIds,
            Data *sampledTokenValues,
            int sampledTokenOffset,
            float *topProbability,
            std::mutex *embeddingMutex,
            const Data *fixedPositions) {
        // Rejection replay can finish on an earlier pipeline device.
        ApplyDeviceMap(this->deviceMap, this->block_cnt, this->block_cnt);
        const int sequence = (int)inputTokens.size();
        Q4Check(
            sequence > 0 && (positions.size() == inputTokens.size() || positions.size() == 3 * inputTokens.size()) &&
            targetHiddenStates.dims.size() == 3 &&
            targetHiddenStates.dims[0] == 1 &&
            targetHiddenStates.dims[1] == sequence &&
            targetHiddenStates.dims[2] == this->hcCount * this->embed_dim,
            "Qwen4-Exp MTP received misaligned target states.");

        std::vector<float> tokenValues(sequence);
        const int axes = positions.size() / sequence;
        std::vector<float> positionValues(positions.size());
        for (int i = 0; i < sequence; i++) {
            tokenValues[i] = (float)inputTokens[i];
            for (int axis = 0; axis < axes; ++axis)
                positionValues[axis * sequence + i] = positions[i * axes + axis];
        }
        Data hostTokenIds(
            DataType::FLOAT32, {1, sequence}, tokenValues);
        Data tokenIdsView;
        Data *tokenIds = &hostTokenIds;
        if (deviceTokenIds != nullptr) {
            Q4Check(
                (sequence == 1 || fixedPositions) &&
                deviceTokenIds->dataType == DataType::FLOAT32 &&
                deviceTokenIds->dataDevice == DataDevice::CUDA &&
                deviceTokenIds->cudaData != nullptr &&
                deviceTokenIds->Count(0) >= uint64_t(sequence),
                "Qwen4-Exp MTP received an invalid device token.");
            tokenIdsView.FakeFrom(*deviceTokenIds, 0);
            tokenIdsView.Resize({1, sequence});
            tokenIdsView.dataDeviceIds = deviceTokenIds->dataDeviceIds;
            tokenIds = &tokenIdsView;
        }
        Data mtpPositionIds;
        if (fixedPositions) {
            if (!FastQ4FixedPrefillCapture() || axes != 1 || sampleToken || nextMultiHidden ||
                !fixedPositions->cudaData || fixedPositions->Count(0) < uint64_t(sequence))
                throw std::runtime_error("invalid MTP prefill view");
            mtpPositionIds.FakeFrom(*fixedPositions, 0);
            mtpPositionIds.Resize({1,sequence});
        }

        MtpDraftCudaGraphState::Segment *draftGraphSegment = nullptr;
        std::unique_lock<std::mutex> draftGraphLock;
        bool deviceSampling = false;
        bool hybridDraftGraph = false;
        deviceSampling = sampleToken && sampledTokenOffset >= 0 &&
            sampledTokenIds != nullptr && sampledTokenValues != nullptr &&
            sampledTokenIds->dataDevice == DataDevice::CUDA &&
            sampledTokenIds->dataType == DataType::INT32 &&
            sampledTokenIds->cudaData != nullptr &&
            sampledTokenIds->Count(0) > (uint64_t)sampledTokenOffset &&
            sampledTokenValues->dataDevice == DataDevice::CUDA &&
            sampledTokenValues->dataType == DataType::FLOAT32 &&
            sampledTokenValues->cudaData != nullptr &&
            sampledTokenValues->Count(0) > (uint64_t)sampledTokenOffset;
        // Mixed TP retains its collective tail boundaries even when this
        // particular draft group is resident. Placement alone is not proof
        // that a full graph is supported by every participating rank.
        const bool gpuDraftPolicy = draftMoePlan.backend == ExecutionMode::Gpu &&
            (threadTpRank < 0 || Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu);
        const auto draftPolicy = gpuDraftPolicy
            ? GpuDraftGraphPolicy(sequence) : HybridDraftGraphPolicy(sequence);
        const bool deviceDraftGraph = draftPolicy.device;
        hybridDraftGraph = draftPolicy.hybrid;
        const bool fullHybridGraph = UseFullHybridGraph();
        const bool draftGraphEligible = ThreadTpAllTrue(
            // The full forward graph publishes logits; sampled proposals
            // still run fresh RNG and temperature handling after every replay.
            GetBackendOptions().cudaGraph && !state.attentionState.UsesMediaPositions() && sampleToken && (!state.sampleProposal || fullHybridGraph || draftPolicy.tp) &&
            (draftPolicy.device || draftPolicy.tp || draftPolicy.hybrid) &&
            targetHiddenStates.dataDevice == DataDevice::CUDA &&
            targetHiddenStates.cudaData != nullptr &&
            ::q4core::Environment("FASTQ4_CUDA_SYNC") == nullptr &&
            ::q4core::Environment("FASTQ4_PRINT_PROFILE") == nullptr &&
            Qwen4TensorDumpDirectory() == nullptr &&
            Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
            draftPolicy.placementCompatible);
        if (draftGraphEligible) {
            // Pipeline inputs may still belong to an earlier stage. The tail
            // graph owns the draft weights' device; projections move inputs
            // there before graphInputReady validates its captured buffers.
            const auto draftDevices = deviceDraftGraph
                ? this->mtpMoeWeights[2]->dataDeviceIds
                : fullHybridGraph ? std::vector<int>{Q4CudaGetDevice()}
                                  : targetHiddenStates.dataDeviceIds;
            const int device = draftDevices.empty()
                ? Q4CudaGetDevice() : draftDevices[0];
            if (device >= 0) {
                if (state.draftGraphState == nullptr) {
                    state.draftGraphState =
                        std::make_shared<MtpDraftCudaGraphState>();
                }
                draftGraphLock = std::unique_lock<std::mutex>(
                    state.draftGraphState->mutex);
                if (state.draftGraphState->device != device) {
                    state.draftGraphState->Reset(device);
                }
                // Device chaining writes a different proposal slot at each
                // step. Keep separate graphs instead of recapturing row 1.
                const int segmentKey = -sequence -
                    4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
                draftGraphSegment = &state.draftGraphState->segments[segmentKey];
            }
        }

        // Both ranks must enter prefix capture together. parallelPrefill is
        // negotiated across devices and is only available on Volta.
        const bool voltaChain = draftGraphSegment && deviceSampling && !state.sampleProposal &&
            threadTpRank >= 0 && threadTpOwner && threadTpOwner->parallelPrefill &&
            !threadTpOwner->hybrid.hostMoe && !hybridDraftGraph && !fullHybridGraph &&
            engineOptions.allowsTp2Mtp3Fusion();
        // Queue the positions behind the preceding draft without waiting for
        // its vocabulary projection on the host. The snapshot owns the upload
        // bytes, even when this call returns before the stream reaches them.
        if (!fixedPositions) {
            if (voltaChain && Qwen4PrepareDecodeGraphWorkspace(
                    mtpPositionIds, FLOAT32, {axes, sequence}, state.draftGraphState->device)) {
                Q4CudaCopyMtpHostInput(mtpPositionIds.cudaData, positionValues.data(),
                                       positionValues.size() * sizeof(float));
            } else {
                mtpPositionIds.CopyFrom(Data(FLOAT32, {axes, sequence}, positionValues));
            }
        }
        Data inputEmbeds;
        const Data &embeddingWeight = this->weight[languagePrefix + "embed_tokens.weight"];
        if (draftGraphSegment && fullHybridGraph && !embeddingMutex &&
            embeddingWeight.dataDevice == CUDA && embeddingWeight.cudaData &&
            !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds ==
                std::vector<int>{state.draftGraphState->device}) {
            int fullGraphToken = -1;
            const int key = -sequence - 4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
            if (TryRunMtpDraftFullGraph(state, targetHiddenStates, inputEmbeds, mtpPositionIds,
                    key, deviceSampling, sampledTokenIds, sampledTokenValues, sampledTokenOffset,
                    nextMultiHidden, topProbability, fullGraphToken, tokenIds)) return fullGraphToken;
        }
        {
            // The draft and the first PP stage share the CPU embedding pool.
            std::unique_lock<std::mutex> lock;
            if (embeddingMutex) lock = std::unique_lock<std::mutex>(*embeddingMutex);
            RunMtpEmbedding(*tokenIds, inputEmbeds);
        }

        if (draftGraphSegment && fullHybridGraph) {
            const int device = state.draftGraphState->device;
            inputEmbeds.ToDevice(CUDA, std::vector<int>{device});
            mtpPositionIds.ToDevice(CUDA, std::vector<int>{device});
            int fullGraphToken = -1;
            const int key = -sequence - 4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
            if (TryRunMtpDraftFullGraph(state, targetHiddenStates, inputEmbeds, mtpPositionIds,
                    key, deviceSampling, sampledTokenIds, sampledTokenValues, sampledTokenOffset,
                    nextMultiHidden, topProbability, fullGraphToken)) return fullGraphToken;
            if (state.sampleProposal) {
                draftGraphSegment = nullptr;
                hybridDraftGraph = false;
            }
        }

        // The embedding lookup stays eager: its device cache is shared with
        // the target model. Stable copies let the pure projection/hyperconnection
        // prefix replay independently of attention's changing KV metadata.
        MtpDraftCudaGraphState::Segment *prefixSegment = nullptr;
        if (draftGraphSegment && (threadTpRank < 0 || voltaChain) && !hybridDraftGraph) {
            const int key = sequence + 4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
            auto &prefix = state.draftGraphState->segments[key];
            const int device = state.draftGraphState->device;
            // CPU embedding lookup is also supported. Its small upload belongs
            // outside capture, before the prefix's stable device input copy.
            inputEmbeds.ToDevice(DataDevice::CUDA, std::vector<int>{device});
            if (ThreadTpAllTrue(Qwen4PrepareDecodeGraphTensor(prefix.sourceEmbeds, inputEmbeds, device) &&
                                Qwen4PrepareDecodeGraphTensor(prefix.sourceHidden, targetHiddenStates, device))) {
                const std::vector<uint64_t> signature = {
                    (uint64_t)(uintptr_t)prefix.sourceEmbeds.cudaData,
                    (uint64_t)(uintptr_t)prefix.sourceHidden.cudaData,
                    (uint64_t)prefix.sourceEmbeds.dataType,
                    (uint64_t)prefix.sourceHidden.dataType,
                    prefix.sourceEmbeds.Count(0), prefix.sourceHidden.Count(0)};
                if (!ThreadTpAllTrue(prefix.inputSignature == signature)) {
                    state.draftGraphState->DestroySegment(*draftGraphSegment);
                    state.draftGraphState->DestroySegment(prefix);
                    prefix.projectedHidden.FreeSpace();
                    prefix.attentionInput.FreeSpace();
                    prefix.attentionInjection.FreeSpace();
                    prefix.inputSignature = signature;
                }
                prefixSegment = &prefix;
            }
        }
        const Data &prefixEmbeds = prefixSegment ? prefixSegment->sourceEmbeds : inputEmbeds;
        const Data &prefixHidden = prefixSegment ? prefixSegment->sourceHidden : targetHiddenStates;
        Data localProjectedHidden, localAttentionInput, localAttentionInjection;
        Data &projectedHidden = prefixSegment ? prefixSegment->projectedHidden :
            draftGraphSegment ? draftGraphSegment->projectedHidden : localProjectedHidden;
        Data &attentionInput = prefixSegment ? prefixSegment->attentionInput : localAttentionInput;
        Data &attentionInjection = prefixSegment ? prefixSegment->attentionInjection :
            draftGraphSegment ? draftGraphSegment->attentionInjection : localAttentionInjection;
        const std::string layerPrefix = "mtp.layers.0.";
        const std::string attentionHyperPrefix = layerPrefix + "attn_hyper_connection.";
        auto projectRows = [&](const Data &embeds, const Data &hidden, int rows,
                               Data &projected, Data &mixed, Data &injection) {
            Data normalizedEmbeds, projectedEmbeds, normalizedHidden;
            RMSNorm(embeds,
                    this->weight["mtp.pre_fc_norm_embedding.weight"],
                    this->rms_norm_eps, normalizedEmbeds);
            Linear(normalizedEmbeds, this->weight["mtp.fc_embedding.weight"], Data(), projectedEmbeds);
            RMSNorm(hidden,
                    this->weight["mtp.pre_fc_norm_hidden.weight"],
                    this->rms_norm_eps, normalizedHidden);
            normalizedHidden.Reshape({1, rows * this->hcCount, this->embed_dim});
            Linear(normalizedHidden, this->weight["mtp.fc_hidden.weight"], Data(), projected);
            projected.Reshape({1, rows, this->hcCount, this->embed_dim});
            projectedEmbeds.Reshape({1, rows, 1, this->embed_dim});
            Qwen4CastLike(projectedEmbeds, projected);
            RepeatAddTo(projected, projectedEmbeds, 2, this->hcCount);
            projected.Reshape({1, rows, this->hcCount * this->embed_dim});
            // The projection has consumed normalizedHidden. Reuse the same
            // wide scratch for the draft attention norm during prompt fill.
            Data separateNorm;
            Data &attentionNorm = !prefixSegment && !draftGraphSegment &&
                normalizedHidden.dataType == projected.dataType &&
                normalizedHidden.dataDevice == projected.dataDevice &&
                normalizedHidden.dataDeviceIds == projected.dataDeviceIds
                ? normalizedHidden : separateNorm;
            GroupedRMSNorm(projected,
                this->weight[attentionHyperPrefix + "hc_norm.weight"], attentionNorm);
            HyperMixNormalized(attentionNorm, attentionHyperPrefix, mixed, &injection);
        };
        auto runPrefix = [&] {
            projectRows(prefixEmbeds, prefixHidden, sequence, projectedHidden, attentionInput, attentionInjection);
        };
        if (prefixSegment) {
            const bool wasCaptured = prefixSegment->captured;
            const bool allowCapture = !wasCaptured && ThreadTpAllTrue(!state.attentionState.decodeGraphsFrozen);
            state.draftGraphState->RunPrefix(*prefixSegment, runPrefix, allowCapture, voltaChain ? this : nullptr);
            if (!wasCaptured && prefixSegment->captured) {
                // Capturing this prefix reserves its temporary pool buffers.
                // Warm the tail again with those reservations in place before
                // capturing it; its previous warmup could reuse the same blocks.
                state.draftGraphState->DestroySegment(*draftGraphSegment);
            }
        } else if (!draftGraphSegment &&
                   sequence > qwen4::HyperPrefillTileRows && prefixHidden.dataDevice == CUDA &&
                   Qwen4PackedPromptRows(prefixHidden) && Qwen4PackedPromptRows(prefixEmbeds) &&
                   prefixEmbeds.dims[1] == sequence && !FastQ4FixedPrefillCapture() &&
                   !Q4CudaGraphIsCapturingFast()) {
            // Only the narrow attention input survives prompt fill. Limit the
            // lifetime of the wide MTP projection and its conversion scratch
            // to one tile without splitting causal attention or the KV update.
            inputEmbeds.ToDevice(CUDA, prefixHidden.dataDeviceIds);
            constexpr int tile = qwen4::HyperPrefillTileRows;
            std::vector<Data> mixed(1 + (sequence - 1) / tile);
            std::vector<Data*> parts;
            for (int first = 0; first < sequence; first += tile) {
                int count = std::min(tile, sequence - first);
                Data embeds, hidden, projected, injection;
                Qwen4BatchView(embeds, inputEmbeds, first, count);
                Qwen4BatchView(hidden, prefixHidden, first, count);
                projectRows(embeds, hidden, count, projected, mixed[first / tile], injection);
                if (first + count == sequence && (sampleToken || nextMultiHidden)) {
                    Split(projected, 1, count - 1, count, projectedHidden);
                    Split(injection, 1, count - 1, count, attentionInjection);
                }
                parts.push_back(&mixed[first / tile]);
            }
            Qwen4BatchPack(parts, attentionInput);
        } else runPrefix();

        mtpPositionIds.ToDevice(
            attentionInput.dataDevice,
            attentionInput.dataDeviceIds);
        Data localAttentionOutput;
        Data &attentionOutput = draftGraphSegment == nullptr
            ? localAttentionOutput : draftGraphSegment->attentionOutput;
        // MTP rows are contiguous. The same empty mask as target prefill
        // selects bottom-right causal attention below the QSA budget too.
        Data mtpAttentionMask;
        RunFullAttentionWithPrefix(
            this->block_cnt, layerPrefix + "self_attn.",
            attentionInput, mtpAttentionMask, mtpPositionIds, true,
            state.key, state.value, state.attentionState,
            attentionOutput);

        // Prompt-only draft calls need just the attention/KV state. Later
        // proposals consume only the final row of a committed target prefix;
        // the draft's MoE and hyperconnections do not carry recurrent state.
        if (!sampleToken && nextMultiHidden == nullptr) return -1;
        Data lastProjected, lastAttention, lastInjection;
        const Data *postProjected = &projectedHidden;
        const Data *postAttention = &attentionOutput;
        const Data *postInjection = &attentionInjection;
        if (sequence > 1) {
            if (projectedHidden.dims[1] > 1) {
                Split(projectedHidden, 1, sequence - 1, sequence, lastProjected);
                Split(attentionInjection, 1, sequence - 1, sequence, lastInjection);
                postProjected = &lastProjected;
                postInjection = &lastInjection;
            }
            Split(attentionOutput, 1, sequence - 1, sequence, lastAttention);
            postAttention = &lastAttention;
        }

        if (draftGraphSegment != nullptr) {
            const int device = state.draftGraphState->device;
            auto graphInputReady = [&](const Data &data) {
                return data.dataDevice == DataDevice::CUDA &&
                    data.cudaData != nullptr && !data.multiDeviceData &&
                    (data.dataDeviceIds.empty() ||
                     data.dataDeviceIds[0] == device);
            };
            if (!ThreadTpAllTrue(graphInputReady(projectedHidden) &&
                graphInputReady(attentionOutput) &&
                graphInputReady(attentionInjection))) {
                draftGraphSegment = nullptr;
            }
        }

        bool graphHostSampling = false;
        graphHostSampling = draftGraphSegment != nullptr &&
            (threadTpRank < 0 || threadTpOwner->vocabSize > 0) &&
            !deviceSampling && topProbability != nullptr &&
            Qwen4PrepareDecodeGraphWorkspace(draftGraphSegment->greedyOutput,
                DataType::FLOAT32, {threadTpRank >= 0 ? 3 : 2}, state.draftGraphState->device);
        const std::string mlpHyperPrefix =
            layerPrefix + "mlp_hyper_connection.";
        const std::string finalPrefix = "mtp.hyper_connection_mixer.";
        const bool graphAfterMoe = hybridDraftGraph && draftGraphSegment != nullptr;
        // Device-chained greedy top-1 still needs the full head.
        const bool subsetEligible = sampleToken && (state.sampleProposal || !deviceSampling) &&
            (threadTpRank < 0 || !mtpDraftSubsetIds.empty());
        if (subsetEligible) PrepareMtpDraftSubsetHead();
        const bool useDraftSubset = subsetEligible && !mtpDraftSubsetIds.empty();
        auto mapDraftToken = [&](int token) {
            if (!useDraftSubset) return token;
            Q4Check(token >= 0 && token < int(mtpDraftSubsetIds.size()),
                "MTP draft vocabulary result is out of range.");
            return mtpDraftSubsetIds[token];
        };
        Data localAfterAttention, mlpNorm, mlpInput, localMlpInjection, localMlpOutput;
        Data &afterAttention = graphAfterMoe
            ? draftGraphSegment->tailHidden : localAfterAttention;
        Data &mlpInjection = graphAfterMoe
            ? draftGraphSegment->tailInjection : localMlpInjection;
        Data &mlpOutput = graphAfterMoe
            ? draftGraphSegment->tailBranchOutput : localMlpOutput;
        Data localMultiHidden, finalNorm, sampleHidden;
        Data localLogits, top, tpCandidates;
        Data &logits = draftGraphSegment == nullptr
            ? localLogits : draftGraphSegment->logits;
        Data &multiHidden = draftGraphSegment != nullptr
            ? draftGraphSegment->multiHidden
            : (nextMultiHidden != nullptr
                ? *nextMultiHidden : localMultiHidden);

        auto runDraftMoe = [&]() {
            HyperCombineRMSNorm(
                *postProjected, *postAttention, *postInjection,
                this->weight[mlpHyperPrefix + "hc_norm.weight"],
                afterAttention, mlpNorm);
            HyperMixNormalized(mlpNorm, mlpHyperPrefix,
                               mlpInput, &mlpInjection);
            RunMoE(draftMoePlan, mlpInput, mlpOutput);
        };
        // Host expert dispatch stays eager; its outputs have stable storage
        // so the remaining GPU-only draft tail can be captured independently.
        if (graphAfterMoe) runDraftMoe();
        auto runPostAttention = [&]() -> bool {
            if (!graphAfterMoe) runDraftMoe();
            HyperCombineRMSNorm(
                afterAttention, mlpOutput, mlpInjection,
                this->weight[finalPrefix + "hc_norm.weight"],
                multiHidden, finalNorm);
            HyperMixNormalized(
                finalNorm, finalPrefix, sampleHidden, nullptr);
            if (!sampleToken) {
                return false;
            }

            if (!useDraftSubset) PrepareMtpDraftLmHeadWeight();
            bool haveTop = false;
            if (deviceSampling && threadTpRank >= 0 && !state.sampleProposal && !useDraftSubset) {
                const auto &head = this->weight["lm_head.weight"];
                const int device = threadTpOwner->devices[threadTpRank];
                haveTop = qwen4::IsCompactHead(head) &&
                    Qwen4PrepareDecodeGraphWorkspace(top, FLOAT32, {1, 2}, device) &&
                    qwen4::TryVoltaMtpGreedy(sampleHidden, head, static_cast<float *>(top.cudaData), device);
            }
            if (!haveTop) ProjectMtpDraftLogits(sampleHidden, useDraftSubset, logits);
            // Capture only the shard logits. Each replay gets a fresh global draw.
            if (state.sampleProposal) return true;
            if (haveTop || (deviceSampling && logits.dataDevice == DataDevice::CUDA &&
                logits.dataType == DataType::FLOAT32 && logits.cudaData != nullptr)) {
                int *sampledId = reinterpret_cast<int *>(
                    sampledTokenIds->cudaData) + sampledTokenOffset;
                float *sampledValue = reinterpret_cast<float *>(
                    sampledTokenValues->cudaData) + sampledTokenOffset;
                if (threadTpRank >= 0) {
                    auto &tp = *threadTpOwner;
                    const int device = tp.devices[threadTpRank];
                    if (!haveTop) TopK(logits, top, 1);
                    Q4Check(Qwen4PrepareDecodeGraphWorkspace(
                        tpCandidates, DataType::FLOAT32,
                        {(int)tp.devices.size(), 2}, device),
                        "Qwen4 TP draft candidates could not be allocated.");
                    const bool capturing = Q4CudaGraphIsCapturingFast();
                    if (!capturing) tp.Barrier();
                    const bool gathered = Q4NcclAllGather(
                        top.cudaData, tpCandidates.cudaData, 2,
                        DataType::FLOAT32, device);
                    if (!capturing) tp.Barrier();
                    Q4Check(gathered && Q4CudaQwen4MergeTpGreedy(
                        reinterpret_cast<const float *>(tpCandidates.cudaData),
                        sampledId, sampledValue, tp.vocabSize, tp.devices.size()),
                        "Qwen4 TP draft device sampling failed.");
                    return true;
                }
                if (Q4CudaGreedySamplingWithFloatOutput(
                        reinterpret_cast<float *>(logits.cudaData),
                        sampledId, sampledValue, 1,
                        logits.dims.back())) {
                    return true;
                }
            }
            if (graphHostSampling) {
                if (Q4CudaGraphIsCapturingFast() &&
                    (Q4CudaGetThreadError() || Q4CudaGetGraphError())) return false;
                TopK(logits, top, 1);
                if (Q4CudaGraphIsCapturingFast() &&
                    (Q4CudaGetThreadError() || Q4CudaGetGraphError())) return false;
                Q4Check(Q4CudaQwen4TopProbabilityFromTopK(
                    (const float *)logits.cudaData,
                    (float *)draftGraphSegment->greedyOutput.cudaData,
                    logits.dims.back(), (const float *)top.cudaData),
                    "Qwen4-Exp draft confidence sampling failed.");
                if (threadTpRank >= 0) {
                    // Return id, local probability and maximum in one compact
                    // readback. The same TopK and confidence kernels are part
                    // of the draft graph; no second eager reduction is needed.
                    Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        (float *)draftGraphSegment->greedyOutput.cudaData + 2,
                        (const float *)top.cudaData + 1, sizeof(float)),
                        "Qwen4 TP draft maximum copy failed.");
                }
                return true;
            }
            // TP graph replay leaves local logits on the device. The usual
            // cross-rank greedy selection below runs once after replay.
            return draftGraphSegment != nullptr;
        };

        bool postAttentionReady = false;
        if (draftGraphSegment != nullptr) {
            MtpDraftCudaGraphState::Segment &segment =
                *draftGraphSegment;
            const int device = state.draftGraphState->device;
            std::vector<uint64_t> signature = {
                (uint64_t)(uintptr_t)projectedHidden.cudaData,
                (uint64_t)(uintptr_t)attentionOutput.cudaData,
                (uint64_t)(uintptr_t)attentionInjection.cudaData,
                (uint64_t)(uintptr_t)(sampledTokenIds == nullptr ? nullptr : sampledTokenIds->cudaData),
                (uint64_t)(uintptr_t)(sampledTokenValues == nullptr ? nullptr : sampledTokenValues->cudaData),
                (uint64_t)(deviceSampling ? sampledTokenOffset + 1 : 0),
                (uint64_t)(nextMultiHidden != nullptr),
                (uint64_t)graphHostSampling, (uint64_t)state.sampleProposal,
                (uint64_t)(useDraftSubset ? (uintptr_t)mtpDraftSubsetHead.cudaData : 0),
                (uint64_t)projectedHidden.dataType,
                projectedHidden.Count(0),
                attentionOutput.Count(0),
                attentionInjection.Count(0)
            };
            if (graphAfterMoe) {
                signature.push_back((uint64_t)(uintptr_t)afterAttention.cudaData);
                signature.push_back((uint64_t)(uintptr_t)mlpInjection.cudaData);
                signature.push_back((uint64_t)(uintptr_t)mlpOutput.cudaData);
            } else if (sequence > 1) {
                // The last-row views are local to this call. Keep their
                // storage in the graph segment before capturing pure CUDA MoE.
                Qwen4PrepareDecodeGraphTensor(segment.tailHidden, *postProjected, device);
                Qwen4PrepareDecodeGraphTensor(segment.tailInjection, *postInjection, device);
                Qwen4PrepareDecodeGraphTensor(segment.tailBranchOutput, *postAttention, device);
                postProjected = &segment.tailHidden;
                postInjection = &segment.tailInjection;
                postAttention = &segment.tailBranchOutput;
                signature.push_back((uint64_t)(uintptr_t)postProjected->cudaData);
                signature.push_back((uint64_t)(uintptr_t)postInjection->cudaData);
                signature.push_back((uint64_t)(uintptr_t)postAttention->cudaData);
            }
            if (!ThreadTpAllTrue(segment.inputSignature == signature)) {
                state.draftGraphState->DestroySegment(segment);
                segment.inputSignature = signature;
            }
            Q4CudaSetDevice(device);

            if (segment.captured) {
                postAttentionReady = Q4CudaGraphLaunch(segment.exec);
                if (threadTpRank >= 0) {
                    Q4Check(ThreadTpAllTrue(postAttentionReady),
                        "Qwen4 TP draft CUDA graph replay failed.");
                }
            }
            if (!postAttentionReady) {
                if (segment.captured) {
                    state.draftGraphState->DestroySegment(segment);
                    segment.inputSignature = signature;
                    segment.disabled = true;
                    Q4CudaClearThreadError();
                    Q4CudaClearGraphError();
                }
                if (segment.disabled || state.attentionState.decodeGraphsFrozen) {
                    postAttentionReady = runPostAttention();
                } else if (!segment.warmed) {
                    Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
                    segment.allocationRequests.clear();
                    Q4CudaAllocationRecorder record(&segment.allocationRequests);
                    postAttentionReady = runPostAttention();
                    segment.warmed = true;
                    segment.disabled = !ThreadTpAllTrue(postAttentionReady &&
                        !Q4CudaMergeMOEUsedGraphUnsafeFallback());
                } else {
                    void *capturedGraph = nullptr;
                    void *capturedExec = nullptr;
                    bool poolActive = false;
                    bool captureActive = false;
                    bool recaptureWithoutParallelMarkers = false;
                    bool captureOk =
                        ThreadTpAllTrue(Q4CudaGraphPrepareCaptureDevice());
                    if (captureOk) {
                        ForceDeviceSync();
                        captureOk = ThreadTpAllTrue(!Q4CudaGetThreadError());
                        if (captureOk) captureOk = ThreadTpAllTrue(
                            Q4CudaReserveGraphWorkspace(segment.allocationRequests));
                    }
                    if (captureOk) {
                        // The graph pool brackets all TP worker allocations;
                        // rank zero alone owns its begin/end and reservation.
                        if (threadTpRank <= 0) {
                            poolActive = Q4CudaGraphMemoryPoolBegin();
                            captureOk = poolActive;
                        }
                        captureOk = ThreadTpAllTrue(captureOk);
                    }
                    if (captureOk) {
                        Q4CudaClearThreadError();
                        Q4CudaClearGraphError();
                        captureActive = Q4CudaGraphBeginCapture();
                        captureOk = captureActive;
                    }
                    captureOk = ThreadTpAllTrue(captureOk);

                    bool bodyThrew = false;
                    bool bodyReady = false;
                    if (captureOk) {
                        Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
                        const bool markersEnabled =
                            threadTpRank < 0 && !segment.parallelRegionsUnavailable;
                        const bool previousMarkers =
                            Q4CudaGraphSetParallelMarkersEnabled(
                                markersEnabled);
                        try {
                            bodyReady = runPostAttention();
                        } catch (...) {
                            bodyThrew = true;
                        }
                        Q4CudaGraphSetParallelMarkersEnabled(
                            previousMarkers);
                        const bool bodyFailed = bodyThrew ||
                            !bodyReady ||
                            Q4CudaMergeMOEUsedGraphUnsafeFallback() ||
                            Q4CudaGetThreadError() ||
                            Q4CudaGetGraphError() ||
                            Q4CudaGraphCaptureInvalidated();
                        const bool endOk = Q4CudaGraphEndCapture(
                            &capturedGraph);
                        captureActive = false;
                        captureOk = !bodyFailed && endOk &&
                            capturedGraph != nullptr;
                    }
                    if (captureActive) {
                        void *discardedGraph = nullptr;
                        Q4CudaGraphEndCapture(&discardedGraph);
                        if (discardedGraph != nullptr) {
                            Q4CudaGraphDestroy(discardedGraph);
                        }
                    }
                    captureOk = ThreadTpAllTrue(captureOk);
                    if (captureOk && threadTpRank <= 0) {
                        captureOk = Q4CudaGraphMemoryPoolEnd(
                            segment.reservedPointers);
                        poolActive = false;
                    }
                    captureOk = ThreadTpAllTrue(captureOk);
                    if (poolActive) {
                        Q4CudaGraphMemoryPoolAbort();
                    }
                    ThreadTpAllTrue(true);
                    if (captureOk && threadTpRank < 0 &&
                        !segment.parallelRegionsUnavailable) {
                        const int optimized =
                            Q4CudaGraphOptimizeParallelRegions(
                                capturedGraph);
                        if (optimized ==
                            FASTQ4_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS) {
                            segment.parallelRegionsUnavailable = true;
                            recaptureWithoutParallelMarkers = true;
                            captureOk = false;
                        } else if (optimized < 0) {
                            captureOk = false;
                        }
                    }
                    if (captureOk) {
                        captureOk = Q4CudaGraphInstantiate(
                            capturedGraph, &capturedExec) &&
                            capturedExec != nullptr;
                    }
                    captureOk = ThreadTpAllTrue(captureOk);

                    if (!captureOk) {
                        if (capturedExec != nullptr) {
                            Q4CudaGraphExecDestroy(capturedExec);
                        }
                        if (capturedGraph != nullptr) {
                            Q4CudaGraphDestroy(capturedGraph);
                        }
                        if (!segment.reservedPointers.empty()) {
                            Q4CudaGraphMemoryPoolRelease(
                                segment.reservedPointers);
                            segment.reservedPointers.clear();
                        }
                        if (!recaptureWithoutParallelMarkers) {
                            segment.captureFailures++;
                            if (segment.captureFailures >= 3) {
                                segment.disabled = true;
                            }
                        }
                        Q4CudaClearThreadError();
                        Q4CudaClearGraphError();
                        postAttentionReady = runPostAttention();
                        segment.warmed = true;
                    } else {
                        segment.graph = capturedGraph;
                        segment.exec = capturedExec;
                        segment.captured = true;
                        segment.captureFailures = 0;
                        postAttentionReady =
                            Q4CudaGraphLaunch(segment.exec);
                        if (threadTpRank >= 0) {
                            Q4Check(ThreadTpAllTrue(postAttentionReady),
                                "Qwen4 TP draft CUDA graph replay failed.");
                        }
                        if (!postAttentionReady) {
                            state.draftGraphState->DestroySegment(
                                segment);
                            segment.inputSignature = signature;
                            segment.disabled = true;
                            Q4CudaClearThreadError();
                            Q4CudaClearGraphError();
                            postAttentionReady = runPostAttention();
                        }
                    }
                }
            }
            if (nextMultiHidden != nullptr) {
                nextMultiHidden->FreeSpace();
                Qwen4BorrowCudaStorage(*nextMultiHidden, multiHidden);
            }
        } else
        {
            postAttentionReady = runPostAttention();
        }

        if (sampleToken && state.sampleProposal)
            return SampleMtpDraftLogits(state, logits, deviceSampling, sampledTokenOffset);
        if (!sampleToken || (postAttentionReady && deviceSampling)) {
            // CUDA draft sampling stays chained on the request stream. The
            // host materializes the compact proposal ids only after the
            // complete autoregressive chain.
            return -1;
        }
        auto mergeDraftTop = [&](int localToken, float maximum, float probability) {
            const int offset = useDraftSubset ? mtpDraftSubsetOffset :
                qwen4_tp::VocabRange(threadTpOwner->vocabSize,
                    threadTpOwner->devices.size(), threadTpRank).first;
            return threadTpOwner->MergeDraftTop(threadTpRank,
                useDraftSubset ? mapDraftToken(localToken) : localToken + offset,
                localToken + offset, maximum, probability, topProbability);
        };
        if (graphHostSampling) {
            float sampled[3];
            Q4CudaCopyFromDeviceToHost(sampled,
                draftGraphSegment->greedyOutput.cudaData,
                (threadTpRank >= 0 ? 3 : 2) * sizeof(float));
            if (threadTpRank >= 0)
                return mergeDraftTop((int)(sampled[0] + 1e-3f), sampled[2], sampled[1]);
            *topProbability = sampled[1];
            return mapDraftToken((int)(sampled[0] + 1e-3f));
        }
        int tpToken;
        if (!useDraftSubset && threadTpOwner != nullptr && threadTpOwner->TrySampleLogits(
                threadTpRank, logits, GenerationConfig(), 0, tpToken,
                nullptr, topProbability)) {
            return tpToken;
        }
        TopK(logits, top, 1);
        top.ToDevice(DataDevice::CPU);
        if (threadTpRank >= 0 && useDraftSubset) {
            const float *values = reinterpret_cast<const float *>(top.cpuData);
            return mergeDraftTop((int)(values[0] + 1e-3f), values[1],
                topProbability ? Qwen4TopProbability(logits, values[1]) : 0.0f);
        }
        if (topProbability != nullptr)
            *topProbability = Qwen4TopProbability(logits, reinterpret_cast<float *>(top.cpuData)[1]);
        return mapDraftToken((int)(reinterpret_cast<float *>(top.cpuData)[0] + 1e-3f));
    }

    float Qwen4ExpModel::DraftMinProbability(bool *adaptive, bool ignoreWarmup) const {
        if (adaptive) *adaptive = false;
        // Warm the maximum workspace before admitting smaller live shapes.
        if (!ignoreWarmup && ((servingCache && servingCache->preCapturingRows) || autoWarmupRunning.load()))
            return 0.f;
        // Strict replay pre-captures every verification width, even when
        // the live request uses a fixed confidence threshold.
        if (engineOptions.strict || engineOptions.minP < 0) {
            if (adaptive) *adaptive = attentionDpRank < 0 && executionMode != ExecutionMode::Cpu;
            return 0.f;
        }
        return engineOptions.minP;
    }

    int Qwen4ExpModel::ConfidentDrafts(const MtpRuntimeState &mtp, int limit, float minProbability,
                                       std::vector<float> *peaks) const {
        limit = std::min(limit, int(mtp.proposals.size()));
        if (peaks) peaks->clear();
        if (limit <= 1 || (threadTpRank > 0 && attentionDpRank < 0)) return limit;
        // The decision for position i uses its distribution, independent of the
        // draw at i. The unchanged q is subsequently used for rejection sampling.
        const float *probs = nullptr;
        int stride = 1;
        if (dflash && mtp.dflashSession) {
            auto &session = *mtp.dflashSession;
            auto pv = dflash->PendingProposal(session);
            stride = dflash->SelectorTopK();
            if (pv.pending) {
                Q4Check(pv.hostProbs && pv.readyEvent && pv.slots >= limit && pv.topK == stride,
                    "Qwen4 DFlash confidence view is incomplete.");
                Q4CudaEventSynchronize(pv.readyEvent);
                probs = pv.hostProbs;
            } else if (session.proposal.proposalCandidateProbs.size() >= size_t(limit) * stride) {
                probs = session.proposal.proposalCandidateProbs.data();
            }
        }
        if (probs) {
            // Keep one proposal so even an uncertain lane uses the verifier
            // graph and its normal bonus/rollback path.
            for (int i = 0; i < limit; ++i) {
                const float *row = probs + i * stride;
                const float peak = *std::max_element(row, row + stride);
                if (peaks) peaks->push_back(peak);
                else if (!(peak >= minProbability)) return std::max(1, i);
            }
        }
        return limit;
    }

    void Qwen4ExpModel::GenerateMtpProposals(MtpRuntimeState &mtp, const GenerationConfig &generationConfig,
            const Data &targetHidden, const std::vector<int> &tokens, const std::vector<int> &positions,
            AdaptiveDraftWindow *window) {
        const int draftCount = engineOptions.mtp;
        const float minProbability = DraftMinProbability();
        const bool checkGreedyProbability = minProbability > 0.f && generationConfig.IsSimpleGreedy();

        auto resizeMtpCache = [](Data &cache, int length) {
            if (cache.dims.size() < 2) {
                return;
            }
            Qwen4ResizeKVCache(cache, length);
        };

        mtp.proposals.clear();
        mtp.sampleProposal = !generationConfig.IsSimpleGreedy();
        mtp.collectDraftPeak = minProbability > 0.f || window;
        if (window) mtp.draftPeaks.clear();
        mtp.proposalTemperature = generationConfig.temperature;
        mtp.proposalCount = 0;
        std::vector<Data> hiddenStates(2);
        int currentHidden = 0;
        Data &sampledTokenIds = mtp.sampledTokenIds;
        Data &sampledTokenValues = mtp.sampledTokenValues;
        bool deviceChain = false;
        Data &tokenEmbedding = this->weight[
            languagePrefix + "embed_tokens.weight"];
        bool chainBackend = threadTpRank < 0;
        chainBackend = chainBackend ||
            (!mtp.sampleProposal && threadTpOwner != nullptr && threadTpOwner->vocabSize > 0 &&
             Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
             Qwen4CudaOnlyDeviceMap(this->moeDeviceMap) &&
             Qwen4CudaOnlyDeviceMap(this->layeredMoeDeviceMap) &&
             !this->mtpMoeWeights.empty() &&
             !Q4CudaUseMoeHybrid(this->mtpMoeWeights.data(), this->mtpMoeWeights.size()));
        if (!checkGreedyProbability && chainBackend && draftCount > 0 &&
            targetHidden.dataDevice == DataDevice::CUDA &&
            targetHidden.cudaData != nullptr &&
            tokenEmbedding.dataDevice == DataDevice::CUDA &&
            tokenEmbedding.cudaData != nullptr) {
            const int device = targetHidden.dataDeviceIds.empty()
                ? Q4CudaGetDevice()
                : targetHidden.dataDeviceIds[0];
            deviceChain = device >= 0 &&
                Qwen4PrepareDecodeGraphWorkspace(
                    sampledTokenIds, DataType::INT32,
                    {draftCount}, device) &&
                Qwen4PrepareDecodeGraphWorkspace(
                    sampledTokenValues, DataType::FLOAT32,
                    {draftCount}, device);
        }
        deviceChain = ThreadTpAllTrue(deviceChain);
        float probability = 0;
        if (window && threadTpRank <= 0) window->BeginSequence(1, Qwen4DraftClock());
        const int first = RunMtpDraft(
            mtp, targetHidden, tokens, positions,
            &hiddenStates[currentHidden], true, nullptr,
            deviceChain ? &sampledTokenIds : nullptr,
            deviceChain ? &sampledTokenValues : nullptr, 0,
            checkGreedyProbability ? &probability : nullptr);
        bool finish = false;
        auto meetsThreshold = [&] {
            if (window) {
                using Action = AdaptiveDraftWindow::Action;
                Action choice = Action::Finish;
                if (threadTpRank <= 0) {
                    const float peak = mtp.LastProposalPeak();
                    choice = window->Step(int(mtp.draftPeaks.size()), &peak, Qwen4DraftClock());
                    if (choice != Action::Discard) mtp.draftPeaks.push_back(peak);
                }
                if (threadTpOwner) choice = Action(threadTpOwner->BroadcastToken(threadTpRank, int(choice)));
                finish = choice == Action::Finish;
                return choice != Action::Discard;
            }
            if (minProbability <= 0.f) return true;
            if (checkGreedyProbability) return ThreadTpAllTrue(probability >= minProbability);
            return ThreadTpAllTrue(threadTpRank > 0 || mtp.LastProposalPeak() >= minProbability);
        };
        const bool firstConfident = (mtp.sampleProposal && draftCount == 1) || meetsThreshold();
        if (!firstConfident && !mtp.sampleProposal) {
            // The first draft has consumed only committed input. Keep its
            // state, but the next ordinary target step invalidates the old
            // verifier checkpoint even though no draft was admitted.
            mtp.targetCheckpointPrepared = false;
            return;
        }
        if (draftCount <= 1 || !firstConfident || finish) {
            if (first >= 0) {
                mtp.proposals.push_back(first);
            } else {
                mtp.proposals.resize(1);
                Q4CudaCopyFromDeviceToHost(
                    mtp.proposals.data(), sampledTokenIds.cudaData,
                    sizeof(int));
            }
            return;
        }

        const int committedKeyLength =
            mtp.key.dims.size() > 1 ? mtp.key.dims[1] : 0;
        const int committedValueLength =
            mtp.value.dims.size() > 1 ? mtp.value.dims[1] : 0;
        RequestRuntimeCheckpoint committedState;
        CaptureRequestRuntimeCheckpoint(
            mtp.attentionState,
            {{this->block_cnt, committedKeyLength}},
            committedState);
        bool committedStateRestored = false;
        auto restoreCommittedDraftState = [&]() {
            resizeMtpCache(mtp.key, committedKeyLength);
            resizeMtpCache(mtp.value, committedValueLength);
            RestoreRequestRuntimeCheckpoint(
                mtp.attentionState, committedState);
            committedStateRestored = true;
        };
        auto finishHostChain = [&](int beginDraft, int previous,
                                   int nextPosition) {
            for (int draft = beginDraft;
                 draft < draftCount && !finish; draft++) {
                const int nextHidden = 1 - currentHidden;
                const int token = RunMtpDraft(
                    mtp, hiddenStates[currentHidden],
                    {previous}, {nextPosition},
                    &hiddenStates[nextHidden], true, nullptr, nullptr, nullptr, 0,
                    checkGreedyProbability ? &probability : nullptr);
                if (!meetsThreshold()) break;
                mtp.proposals.push_back(token);
                currentHidden = nextHidden;
                previous = token;
                nextPosition++;
            }
        };

        const size_t axes = positions.size() / tokens.size();
        const int followingPosition = *std::max_element(positions.end() - axes, positions.end()) + 1;
        if (first >= 0) {
            // CPU and mixed-device fallback retain the established
            // per-token sampling behavior, while alternating hidden
            // buffers avoids the old inter-draft D2D copies.
            mtp.proposals.push_back(first);
            finishHostChain(1, first, followingPosition);
        } else {
            bool completedOnDevice = true;
            int kept = 1;
            int nextPosition = followingPosition;
            for (int draft = 1; draft < draftCount && !finish; draft++) {
                Data deviceToken;
                deviceToken.FakeFrom(
                    sampledTokenValues,
                    (size_t)(draft - 1) * sizeof(float));
                deviceToken.Resize({1, 1});
                deviceToken.dataDeviceIds =
                    sampledTokenValues.dataDeviceIds;
                const int nextHidden = 1 - currentHidden;
                const int token = RunMtpDraft(
                    mtp, hiddenStates[currentHidden],
                    {0}, {nextPosition},
                    &hiddenStates[nextHidden], true,
                    &deviceToken, &sampledTokenIds,
                    &sampledTokenValues, draft);
                if (!meetsThreshold()) break;
                ++kept;
                currentHidden = nextHidden;
                nextPosition++;
                if (token >= 0) {
                    // A backend that cannot provide device-side greedy
                    // output can still complete correctly without
                    // discarding the already-computed prefix.
                    mtp.proposals.resize(draft);
                    Q4CudaCopyFromDeviceToHost(
                        mtp.proposals.data(),
                        sampledTokenIds.cudaData,
                        (size_t)draft * sizeof(int));
                    mtp.proposals.push_back(token);
                    finishHostChain(
                        draft + 1, token, nextPosition);
                    completedOnDevice = false;
                    break;
                }
            }
            if (completedOnDevice) {
                // Queue the speculative-state rollback before the one
                // synchronizing D2H.  The rollback does not depend on
                // proposal values, and the shared CUDA stream preserves
                // device ordering, so its host-side bookkeeping overlaps
                // the final draft head instead of forming a serial gap.
                restoreCommittedDraftState();
                mtp.proposals.resize(kept);
                Q4CudaCopyFromDeviceToHost(
                    mtp.proposals.data(),
                    sampledTokenIds.cudaData,
                    (size_t)kept * sizeof(int));
            }
        }
        if (!committedStateRestored) {
            restoreCommittedDraftState();
        }
    }

} // namespace q4core
