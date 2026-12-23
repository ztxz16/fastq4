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
#include <climits>
#include "qwen4_exp.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/cuda-gguf-projections.h"
#include "utils/dflash_sampling.h"
#include "utils/adaptive_draft.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_graph_policy.h"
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

#include "qwen4_exp_helpers.h"
#include "qwen4_exp_decode_scope.h"

#include "qwen4_exp_workspace.h"

namespace q4core {

    namespace {
        void Qwen4DetachBorrowedCudaTensor(
                Data &data, bool growFullAttentionCache = true) {
            if (data.kvMemCache || data.dataDevice != DataDevice::CUDA ||
                !data.cudaDataBorrowed || data.cudaData == nullptr || data.isPagedKVCache ||
                Qwen4IsPagedIndex(data) || (!growFullAttentionCache && data.isFake)) {
                return;
            }
            Qwen4CudaDeviceGuard deviceGuard(data.dataDeviceIds);
            if (growFullAttentionCache &&
                !data.isLinearAttention && data.dims.size() >= 2) {
                // Full-attention K/V grows along the token axis immediately
                // after restore.  Let Expansion perform COW and reserve the
                // same CUDA growth quantum used by RunFullAttention, avoiding
                // a second full-cache copy on the first appended token.
                std::vector<int> capacity = data.expansionDims;
                if (capacity.size() != data.dims.size()) {
                    capacity = data.dims;
                }
                Q4Check(
                    data.dims[1] < std::numeric_limits<int>::max(),
                    "Qwen4-Exp prefix cache capacity overflow.\n");
                capacity[1] = std::max(
                    capacity[1], data.dims[1] + 128);
                data.Expansion(capacity);
                return;
            }
            void *borrowed = data.cudaData;
            const uint64_t copyBytes = data.expansionBytes != 0
                ? data.expansionBytes : data.GetBytes();
            uint64_t allocationSize = data.expansionSize;
            if (allocationSize == 0 && !data.dims.empty()) {
                allocationSize = data.strides.empty()
                    ? data.Count(0)
                    : data.strides[0] * data.dims[0];
            }
            data.cudaData = nullptr;
            data.cudaDataBorrowed = false;
            data.expansionSize = 0;
            data.expansionBytes = 0;
            data.MallocSpace(allocationSize, false);
            Q4Check(data.cudaData != nullptr,
                            "Qwen4-Exp prefix cache COW allocation failed.\n");
            Q4CudaCopyFromDeviceToDevice(
                data.cudaData, borrowed, copyBytes);
        }

        // A restored prefix may be followed by several prompt tokens in one
        // Forward. fastq4 represents that ordinary case with a dense causal
        // mask, while the incremental CUDA QSA selector represents the same
        // visibility through causalStart. Verify the mask once per Forward so
        // that path can keep its compressed state on the device. Arbitrary
        // masks deliberately return false and retain the established generic
        // CPU fallback.
        bool Qwen4IsContiguousCausalMask(const Data &mask,
                                         int previousLength,
                                         int sequence) {
            if (mask.dims.empty()) {
                return true;
            }
            if (previousLength < 0 || sequence <= 0 ||
                previousLength > std::numeric_limits<int>::max() - sequence) {
                return false;
            }
            const int keyLength = previousLength + sequence;
            const size_t expectedCount =
                (size_t)sequence * (size_t)keyLength;
            if (mask.dims.back() != keyLength ||
                mask.Count(0) < (long long)expectedCount) {
                return false;
            }

            const Data *hostMask = &mask;
            Data converted;
            if (mask.dataDevice != DataDevice::CPU ||
                mask.dataType != DataType::FLOAT32) {
                ToDataType(mask, converted, DataType::FLOAT32);
                converted.ToDevice(DataDevice::CPU);
                hostMask = &converted;
            }
            if (hostMask->cpuData == nullptr) {
                return false;
            }
            const float *values =
                reinterpret_cast<const float *>(hostMask->cpuData);
            for (int query = 0; query < sequence; query++) {
                const int lastVisible = previousLength + query;
                const float *row = values + (size_t)query * keyLength;
                for (int key = 0; key < keyLength; key++) {
                    const bool visible = std::fabs(row[key]) < 0.5f;
                    if (visible != (key <= lastVisible)) {
                        return false;
                    }
                }
            }
            return true;
        }

    }

    Qwen4ExpModel::ForwardState::ForwardState(Qwen4ExpModel &model, ExecutionMode graphMode,
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill)
        : work(new ForwardWorkspace(model, graphMode, batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted, verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn, hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill)) {
    }
    void Qwen4ExpModel::ForwardState::Prepare() { work->model.PrepareForward(*work); }
    Qwen4ExpModel::ForwardState::~ForwardState() {
        if (work && work->prefetchLoanDevice >= 0) {
            const int device = work->prefetchLoanDevice;
            Qwen4CudaDeviceGuard guard({device});
            Q4CudaReleaseMoeGGUFPrefetchLoan(device);
        }
    }
    int Qwen4ExpModel::ForwardState::FirstLayer() const { return work->firstLayer; }
    int Qwen4ExpModel::ForwardState::EndLayer() const { return work->endLayer; }
    int Qwen4ExpModel::ForwardState::BeginLayer(int &layer) { return work->model.BeginForwardLayer(*work, layer); }
    Qwen4ExpModel::ForwardState::Action Qwen4ExpModel::ForwardState::RunAttention(int layer) {
        return work->model.RunForwardAttention(*work, layer) ? Complete : Continue;
    }
    void Qwen4ExpModel::ForwardState::EndLayer(int layer) { work->model.EndForwardLayer(*work, layer); }
    std::vector<int> Qwen4ExpModel::ForwardState::Finish() {
        auto &f = *work;
        auto result = f.model.FinishForward(f);
        if (f.recordPrefixSnapshot) {
            const auto &config = f.generationConfig;
            // A peer can still be waiting for rank zero's PLE history. Use
            // the replicated KV length to make the broadcast decision.
            const int length = f.qsaPreviousLength + f.inputIds.dims[1];
            bool outputEnd = false;
            if (config.causalServingCache && config.input_token_length > 0 && length > config.input_token_length &&
                !result.empty() && f.model.CanRecordPrefixSnapshot()) {
                // Only rank zero necessarily has the sampled token for ordinary TP decode.
                int token = result.front();
                if (f.model.threadTpOwner && (!config.IsSimpleGreedy() || config.output_logits))
                    token = f.model.threadTpOwner->BroadcastToken(f.model.threadTpRank, token);
                outputEnd = f.model.IsDecodeEnd(config, length, token);
            }
            f.model.MaybeRecordPrefixSnapshot(f.pastKeyValues, *f.requestState, config.input_token_length, outputEnd);
        }
        return result;
    }
    void Qwen4ExpModel::ForwardState::RunExperts(int layer) {
        const bool carry = work->PeerHyperTile() && layer + 1 < work->model.block_cnt &&
            layer + 1 != work->model.pleLayer;
        Qwen4ReduceScatterScope spGuard(work->hcSeqParallel, carry ? &work->mlpBlock->output : nullptr);
        const Data *mlpHalf = work->layerData->mlpHalfInput.cudaData ? &work->layerData->mlpHalfInput : nullptr;
        work->model.RunMoE(layer, work->layerData->mlpInput,
                          work->mlpBlock->output, true, work->prefill, nullptr, {}, nullptr, mlpHalf);
        if (mlpHalf && work->model.ReusePrefillWorkspace(work->inputIds.dims[1]) && !work->verificationCapture) {
            ReleasePrefillTemporary(work->layerData->mlpHalfInput);
        } else
        if (mlpHalf) {
            work->layerData->mlpHalfInput.FreeSpace();
        }
    }

    void Qwen4ExpModel::ForwardState::BeginHybridStep() {
        work->hybridStep.emplace(work->model, work->inputIds, work->prefill != nullptr,
                                false, work->verificationCapture != nullptr);
    }
    void Qwen4ExpModel::ForwardState::PrefetchExperts(int layer) {
        work->model.PrefetchHybridExperts(work->inputIds,
            work->prefill != nullptr || work->prefetchLoanDevice >= 0, layer, work->endLayer);
    }
    void Qwen4ExpModel::PrepareForward(ForwardWorkspace &f, Qwen4PagedAppendBatch *pages) {
        auto &batch = f.batch;
        auto &inputIds = f.inputIds;
        auto &attentionMask = f.attentionMask;
        auto &positionIds = f.positionIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &generationConfig = f.generationConfig;
        auto &verificationCapture = f.verificationCapture;
        auto &allowDecodeCudaGraph = f.allowDecodeCudaGraph;
        auto &hostInputTokens = f.hostInputTokens;
        auto &materializeCausalMaskOnGraphFallback = f.materializeCausalMaskOnGraphFallback;
        auto &precomputedEmbedding = f.precomputedEmbedding;
        auto &prefill = f.prefill;
        auto &firstLayer = f.firstLayer;
        auto &endLayer = f.endLayer;
        auto &requestState = f.requestState;
        auto &plePrefetch = f.plePrefetch;
        auto &embedding = f.embedding;
        auto &hiddenBuffers = f.hiddenBuffers;
        auto &hiddenStates = f.hiddenStates;
        auto &nextHiddenStates = f.nextHiddenStates;
        auto &qsaPreviousLength = f.qsaPreviousLength;
        auto &effectiveAttentionMask = f.effectiveAttentionMask;
        auto &qsaDeviceCompatibleMask = f.qsaDeviceCompatibleMask;
        auto &decodeReserveTokens = f.decodeReserveTokens;
        auto &previousLinearExactBatchThreshold = f.previousLinearExactBatchThreshold;
        Q4Check(batch == 1 && inputIds.dims.size() == 2 &&
                        inputIds.dims[0] == 1,
                        "Qwen4-Exp currently runs one request per Forward call.");
        Q4Check((int)pastKeyValues.size() >= this->block_cnt,
                        "Qwen4-Exp received too few cache slots.");
        PrepareWeights();
        // A verifier batch is still decode: keep every small FP16 projection
        // on the row-independent native path.  Besides preserving the
        // one-token reduction tree, that specialization replaces the last
        // five CTA barriers with the equivalent warp-shuffle tree.
        previousLinearExactBatchThreshold = Q4CudaGetLinearExactBatchThreshold();
        const char *exactVerifyEnv = ::q4core::Environment("FASTQ4_CUDA_DFLASH_EXACT_VERIFY");
        const bool forceExactVerify = exactVerifyEnv != nullptr && exactVerifyEnv[0] == '1';
        const int maxExactVerifyRows = qwen4::DecodeFusion::Current().exactVerifyRows();
        if (verificationCapture != nullptr && inputIds.dims[1] > 1 &&
            inputIds.dims[1] <= maxExactVerifyRows &&
            (generationConfig.IsSimpleGreedy() || forceExactVerify)) {
            Q4CudaSetLinearExactBatchThreshold(std::max(
                previousLinearExactBatchThreshold,
                inputIds.dims[1] + 1));
        }
        if (verificationCapture != nullptr) {
            if (verificationCapture->commitPlan) verificationCapture->commitPlan->ready = false;
            verificationCapture->linearConvInputs.resize(this->block_cnt);
            verificationCapture->linearAlphas.resize(this->block_cnt);
            verificationCapture->linearBetas.resize(this->block_cnt);
            verificationCapture->linearUpdates.resize(this->block_cnt);
            // A later length or eager fallback must not write through views
            // borrowed from the preceding verifier's graph buffers.
            auto releaseView = [](Data &data) {
                if (data.cudaDataBorrowed) {
                    data.FreeSpace();
                    data.dims.clear();
                    data.strides.clear();
                    data.expansionDims.clear();
                }
            };
            for (auto *captures : {&verificationCapture->linearConvInputs,
                    &verificationCapture->linearAlphas, &verificationCapture->linearBetas,
                    &verificationCapture->linearUpdates}) {
                for (Data &data : *captures) releaseView(data);
            }
            for (auto &item : verificationCapture->qsaRawKeys) releaseView(item.second);
            releaseView(verificationCapture->pleInput);
            releaseView(verificationCapture->pleNormalized);
            for (int layer = 0; layer < this->block_cnt; layer++) {
                if (!this->IsLinearAttentionLayer(layer)) {
                    Data &rawKeys = verificationCapture->qsaRawKeys[layer];
                    if (!rawKeys.dims.empty()) {
                        // Batch graph publication gives the request an owned,
                        // compact capture. A later scalar verifier appends
                        // into it after resetting the logical length, so keep
                        // capacity metadata and reserve its actual row count.
                        const int capacity = std::max({
                            Qwen4AxisCapacity(rawKeys, 0), inputIds.dims[1],
                            engineOptions.mtp + 1});
                        rawKeys.Expansion({capacity, this->indexerHeadDim});
                        rawKeys.expansionDims = {capacity, this->indexerHeadDim};
                        rawKeys.Resize({0, this->indexerHeadDim});
                    }
                }
            }
        }

        const bool localPrefill = f.graphMode == ExecutionMode::Hybrid && !prefill && !verificationCapture &&
            batch == 1 && maxBatch == 1 && !threadTpState && threadTpRank < 0 && deviceMap.size() == 1 &&
            inputIds.dims[1] >= 256 && !weights.empty();
        const bool hybridMtp = localPrefill && GraphPolicy::HybridMtp(*this);
        if (localPrefill && ReusePrefillWorkspace(inputIds.dims[1], hybridMtp)) {
            ApplyDeviceMap(this->deviceMap, 1, this->block_cnt);
            const size_t rows = inputIds.dims[1];
            // Bound residual/layer tensors plus the host-expert workspace.
            // KV and captured decode/verification buffers never use this arena.
            const size_t residual = rows * size_t(hcCount) * embed_dim * 8 * 4;
            const size_t experts = rows * (size_t(hcCount) * embed_dim * 2 +
                size_t(num_experts_per_tok) * (embed_dim + weights[0][3]->dims[1])) * 4;
            const size_t bytes = std::max(residual, experts) + (size_t(384) << 20);
            // Lookahead is optional. Never take space away from the live
            // activation budget, and keep it out of the decode cache.
            size_t lookahead = hybridMtp && rows >= 1024 && Q4CudaRuntimeArch() >= 75
                ? std::min(bytes / 8, size_t(144) << 20) : 0;
            auto arena = Q4CudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(), bytes + lookahead);
            if (!arena && lookahead) {
                lookahead = 0;
                arena = Q4CudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(), bytes);
            }
            if (arena) {
                f.prefillWorkspace.reset(new PrefillWorkspaceScope(std::move(arena)));
                if (lookahead && Q4CudaBeginMoeGGUFPrefetchLoan(lookahead))
                    f.prefetchLoanDevice = Q4CudaGetDevice();
                Qwen4PrefillTemporaries({&f.embedding, &f.hiddenBuffers[0], &f.hiddenBuffers[1],
                    &f.carriedAttentionNorm, &f.carriedAttentionProjection, &f.finalHyperNorm});
            }
        }
        firstLayer = prefill ? prefill->firstLayer : 0;
        endLayer = prefill ? prefill->endLayer : block_cnt;
        requestState = prefill ? prefill->state : nullptr;
        if (!requestState) {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            requestState = &this->requestStates[&pastKeyValues[0].first];
        }

        const bool restoredPrefixSnapshot =
            requestState->borrowedPrefixSnapshot != nullptr;
        if (restoredPrefixSnapshot) {
            // Detach the compact linear/QSA snapshot tensors before updating
            // them. Paged KV keeps its shared prefix and performs tail-page COW
            // when the next append is reserved.
            for (int layer = 0; layer < this->block_cnt; layer++) {
                Qwen4DetachBorrowedCudaTensor(
                    pastKeyValues[layer].first);
                Qwen4DetachBorrowedCudaTensor(
                    pastKeyValues[layer].second);
            }
            auto detach = [](auto &tensors) {
                for (auto &item : tensors)
                    if (item.second) Qwen4DetachBorrowedCudaTensor(*item.second, false);
            };
            detach(requestState->indexerTailKeyTensors);
            detach(requestState->indexerTailPositionTensors);
            // A mapped KVMem index is already writable by its owning lane.
            if (!kvMemConfig.enabled) detach(requestState->indexerBlockKeyTensors);
            requestState->borrowedPrefixSnapshot.reset();
        }
        // Row selection depends only on tokens, so issue before embedding and
        // layer 0. The ticket owns its buffers; no request history is advanced
        // until RunPLE consumes the result (including speculative forwards).

        if (!hostInputTokens && inputIds.dims.size() == 2 && inputIds.dims[0] == 1 && inputIds.dims[1] > 1 &&
            inputIds.dataDevice == DataDevice::CPU && inputIds.cpuData &&
            (inputIds.dataType == DataType::FLOAT32 || inputIds.dataType == DataType::FLOAT16)) {
            const int seq = inputIds.dims[1];
            f.ownedHostTokens.resize(seq);
            if (inputIds.dataType == DataType::FLOAT32) {
                const float *src = reinterpret_cast<const float *>(inputIds.cpuData);
                for (int s = 0; s < seq; ++s) f.ownedHostTokens[s] = int(src[s] + 0.01f);
            } else {
                const uint16_t *src = reinterpret_cast<const uint16_t *>(inputIds.cpuData);
                for (int s = 0; s < seq; ++s) f.ownedHostTokens[s] = int(half_to_float(src[s]) + 0.01f);
            }
            f.hostInputTokens = &f.ownedHostTokens;
            hostInputTokens = &f.ownedHostTokens;
        }
        if (firstLayer <= pleLayer && pleLayer < endLayer &&
            !f.fixedPrefill && !f.pendingMtpInput && pleDiskReader && threadTpRank <= 0 &&
            inputIds.dims[0] == 1 && inputIds.dims[1] >= 1 &&
            this->pleLayer > 0 &&
            ((hostInputTokens && int(hostInputTokens->size()) >= inputIds.dims[1]) ||
             (inputIds.dataDevice == DataDevice::CPU && inputIds.cpuData &&
              (inputIds.dataType == DataType::FLOAT32 || inputIds.dataType == DataType::FLOAT16)))) {
            const int seq = inputIds.dims[1];
            int p1 = requestState->previousToken1 < 0 ? eosToken : requestState->previousToken1;
            int p2 = requestState->previousToken2 < 0 ? eosToken : requestState->previousToken2;
            std::vector<int32_t> rows;
            rows.reserve(size_t(seq) * this->ngramHeads);
            for (int s = 0; s < seq; ++s) {
                const int tok = (hostInputTokens && int(hostInputTokens->size()) >= seq)
                    ? (*hostInputTokens)[s]
                    : (int)((inputIds.dataType == DataType::FLOAT32
                        ? reinterpret_cast<const float *>(inputIds.cpuData)[s]
                        : half_to_float(reinterpret_cast<const uint16_t *>(inputIds.cpuData)[s])) + 0.01f);
                AppendPLEDiskRows(tok, p1, p2, rows);
            }
            if (CoversPleRows(requestState->pleHint.read, rows)) {
                plePrefetch = std::move(requestState->pleHint.read);
            } else {
                requestState->pleHint.read = DiskEmbeddingRowReader::Ticket{};
                plePrefetch = pleDiskReader->ReadAsync(rows);
            }
        }
        requestState->causalServingCache |= generationConfig.causalServingCache || autoWarmupRunning.load();
        if (requestState->mtpState)
            requestState->mtpState->attentionState.causalServingCache = requestState->causalServingCache;
        // Fixed replay already owns all prompt and lookahead pages. Bind
        // views for this window without appending a second speculative tail.
        if (!prefill) AcquireServingCache(pastKeyValues, *requestState,
                                         f.fixedPrefill ? 0 : inputIds.dims[1], pages);
        // Bind only after this forward owns all its KV pages. TP workers
        // with different local placements must make the same decision.
        if (f.graphMode == ExecutionMode::Hybrid && !pages && !prefill && attentionDpRank < 0 &&
            ThreadTpAllTrue(CanBatchKvMem() && CanUseResidentExperts()) && EnterResidentExperts(f.residentExperts))
            f.graphMode = ExecutionMode::Gpu;
        if (!servingCache && !verificationCapture && inputIds.dims[1] > 1) {
            Qwen4ReservePrefillPages(pastKeyValues, firstLayer, endLayer, inputIds.dims[1]);
        }

        hiddenStates = prefill ? prefill->hidden : &hiddenBuffers[0];
        nextHiddenStates = &hiddenBuffers[1];
        // The previous request/chunk may have left the last layer's device
        // selected. Expand the embedding on the first layer's device.
        if (firstLayer == 0 && !f.packedEmbeddingReady) {
            ApplyDeviceMap(this->deviceMap, 1, this->block_cnt);
            DumpTensorIfRequested("input_ids", inputIds);
            DumpTensorIfRequested("position_ids", positionIds);
            bool repeatedEmbedding = false;
            auto &embeddingWeight = this->weight[languagePrefix + "embed_tokens.weight"];
            if (UseFullHybridGraph() && !prefill && !precomputedEmbedding &&
                inputIds.dims[1] == 1 && inputIds.dataType == FLOAT32 &&
                HasDeviceEmbedding() && !embeddingWeight.lockInCPU &&
                embeddingWeight.dataDevice == CUDA && embeddingWeight.dataType == DATA_GGUF_FORMAT &&
                !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds.size() == 1 &&
                embeddingWeight.dataDeviceIds[0] == Q4CudaGetDevice() &&
                !embeddingWeight.IsRepacked && embeddingWeight.dims.size() == 2 &&
                GGUFSupportsCudaEmbedding((ggml_type)embeddingWeight.ggmlType) &&
                embeddingWeight.dims[1] % ggml_blck_size((ggml_type)embeddingWeight.ggmlType) == 0) {
                const auto &deviceIds = embeddingWeight.dataDeviceIds;
                // Match Embedding's device migration of its const input view.
                const_cast<Data &>(inputIds).ToDevice(CUDA, deviceIds);
                hiddenStates->dataType = FLOAT32;
                hiddenStates->Resize({batch, 1, hcCount * embed_dim});
                hiddenStates->ToDevice(CUDA, deviceIds, false);
                hiddenStates->Allocate(false);
                Q4Check(Q4CudaGGUFEmbeddingRepeat(inputIds, embeddingWeight, *hiddenStates, hcCount),
                               "Qwen4 packed embedding repeat failed");
                repeatedEmbedding = true;
            }
            if (!repeatedEmbedding && !precomputedEmbedding &&
                (inputIds.dataType == FLOAT32 || inputIds.dataType == INT32) &&
                HasDeviceEmbedding() && !embeddingWeight.lockInCPU &&
                embeddingWeight.dataDevice == CUDA &&
                (embeddingWeight.dataType == BFLOAT16 || embeddingWeight.dataType == FLOAT16 ||
                 embeddingWeight.dataType == FLOAT32) &&
                !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds.size() == 1 &&
                embeddingWeight.dataDeviceIds[0] == Q4CudaGetDevice() &&
                embeddingWeight.dims.size() == 2 && embeddingWeight.dims[1] == this->embed_dim) {
                const auto &deviceIds = embeddingWeight.dataDeviceIds;
                const_cast<Data &>(inputIds).ToDevice(CUDA, deviceIds);
                hiddenStates->dataType = FLOAT32;
                hiddenStates->Resize({batch, inputIds.dims[1], hcCount * embed_dim});
                hiddenStates->ToDevice(CUDA, deviceIds, false);
                hiddenStates->Allocate(false);
                if (qwen4::RepeatDecodeEmbedding(inputIds, embeddingWeight, *hiddenStates, hcCount)) {
                    repeatedEmbedding = true;
                }
            }
            if (precomputedEmbedding != nullptr) {
                Q4Check(
                    precomputedEmbedding->dims ==
                        std::vector<int>({batch, inputIds.dims[1],
                                          this->embed_dim}),
                    "Qwen4-Exp precomputed embedding shape is invalid.");
                embedding.CopyFrom(*precomputedEmbedding);
            } else if (!repeatedEmbedding) {
                std::unique_lock<std::mutex> hostEmbedding;
                if (prefill && prefill->hostExpertMutex)
                    hostEmbedding = std::unique_lock<std::mutex>(*prefill->hostExpertMutex);
                Embedding(
                    inputIds,
                    this->weight[languagePrefix + "embed_tokens.weight"],
                    embedding);
            }
            if (!repeatedEmbedding) {
                embedding.Reshape({batch, inputIds.dims[1], 1, this->embed_dim});
                Repeat(embedding, 2, this->hcCount, *hiddenStates);
            }
            hiddenStates->Reshape({batch, inputIds.dims[1],
                                   this->hcCount * this->embed_dim});
            DumpTensorIfRequested("embedding", *hiddenStates);
            if (ReusePrefillWorkspace(inputIds.dims[1]) && !verificationCapture)
                ReleasePrefillTemporary(embedding);
        }

        if (UseFullHybridGraph() && f.graphMode == ExecutionMode::Hybrid && allowDecodeCudaGraph && !prefill &&
            firstLayer <= pleLayer && pleLayer < endLayer &&
            (inputIds.dims[1] == 1 || (verificationCapture && f.decodeEquivalentGdn &&
                                     inputIds.dims[1] <= indexerCompressRatio))) {
            // Hash/host lookup depends only on tokens. Stage it before layer 0
            // so PLE's GPU projection and history update can join that graph.
            if (!threadTpState && threadTpRank < 0 && hiddenStates->dataDevice == CUDA)
                Q4Check(Qwen4PrepareDecodeGraphWorkspace(f.pleGraphEmbedding, FLOAT32,
                    {batch, inputIds.dims[1], ngramHeads * ngramHeadDim}, Q4CudaGetDevice()),
                    "Qwen4 graph PLE input allocation failed.");
            PreparePLEEmbedding(*hiddenStates, inputIds, *requestState, f.pleGraphEmbedding,
                                hostInputTokens, &plePrefetch);
        }

        for (int layer = firstLayer; layer < endLayer; layer++) {
            if (!this->IsLinearAttentionLayer(layer)) {
                const Data &pastKey = pastKeyValues[layer].first;
                qsaPreviousLength = pastKey.dims.empty()
                    ? 0 : pastKey.dims[1];
                break;
            }
        }

        effectiveAttentionMask = &attentionMask;
        qsaDeviceCompatibleMask =
            materializeCausalMaskOnGraphFallback ||
            attentionMask.dims.empty() ||
            ((requestState->causalServingCache || threadTpRank >= 0 || restoredPrefixSnapshot || verificationCapture != nullptr) &&
             Qwen4IsContiguousCausalMask(
                 attentionMask, qsaPreviousLength, inputIds.dims[1]));
        if (threadTpRank >= 0 && GetBackendOptions().cudaGraph &&
            indexerBudget > 0 &&
            generationConfig.input_token_length < indexerBudget) {
            // Track the allocation schedule of a fresh, unreserved cache.
            // Attention's padded reduction width must not depend on a prior
            // request's capacity or on the decode reservation below. Track
            // eager mask fallbacks too, so a later graph sees the same width.
            int &width = requestState->denseGraphWidth;
            bool geometricGrowth = false;
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (!IsLinearAttentionLayer(layer)) {
                    geometricGrowth = requestState->geometricCacheGrowthReadyLayers.count(
                        layer) != 0;
                    if (width == 0 && qsaPreviousLength > 0) {
                        width = Qwen4AxisCapacity(pastKeyValues[layer].first, 1);
                    }
                    break;
                }
            }
            const int required = qsaPreviousLength + inputIds.dims[1];
            if (required > width) {
                width = geometricGrowth
                    ? Qwen4NextCacheCapacity(width, required, 128,
                                             kQwen4DenseCacheMaxGrowth)
                    : qsaPreviousLength + Qwen4RoundUpCacheCapacity(
                        inputIds.dims[1], 128);
            }
        }
        if (threadTpRank >= 0 && inputIds.dims[1] > 1 &&
            indexerBudget > 0 &&
            generationConfig.input_token_length >= indexerBudget &&
            qsaDeviceCompatibleMask) {
            // Sparse decode has a fixed selection width. Grow its prefill KV
            // geometrically as well; dense and hybrid allocation stay intact.
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (!IsLinearAttentionLayer(layer)) {
                    requestState->geometricCacheGrowthReadyLayers.insert(layer);
                }
            }
        }

        const bool reserveTpDecode = threadTpRank >= 0 && allowDecodeCudaGraph &&
            GetBackendOptions().cudaGraph &&
            Qwen4TpDecodeFitsCapacityClass(generationConfig, this->indexerBudget);
        const bool reserveHybridDecode = !threadTpState && threadTpRank < 0 &&
            !GetKVCacheInCPU() && Qwen4CudaOnlyDeviceMap(deviceMap) &&
            Qwen4HostOnlyDeviceMap(moeDeviceMap);
        // Fold the next decode row into the final prefill allocation. Rounding
        // to the existing cache quantum avoids a second allocation/copy/free
        // at aligned prompt boundaries without changing logical KV lengths.
        // TP keeps its larger reservation for stable captured addresses.
        if ((reserveTpDecode || reserveHybridDecode) && qsaDeviceCompatibleMask &&
            verificationCapture == nullptr &&
            qsaPreviousLength < generationConfig.input_token_length &&
            (int64_t)qsaPreviousLength + inputIds.dims[1] ==
                generationConfig.input_token_length) {
            const int reserveLimit = reserveHybridDecode ? 1 : kQwen4DenseCacheMaxGrowth;
            decodeReserveTokens = generationConfig.output_token_limit > 0
                ? std::min(generationConfig.output_token_limit - 1, reserveLimit)
                : reserveLimit;
            if (generationConfig.input_token_length < this->indexerBudget) {
                // Eligible short requests have a finite output limit. Bound
                // their physical reservation to the idle capacity class.
                decodeReserveTokens = std::min(decodeReserveTokens,
                    Qwen4RoundUpCacheCapacity(generationConfig.input_token_length, 128));
            }
        }

    }
    int Qwen4ExpModel::BeginForwardLayer(ForwardWorkspace &f, int &layer) {
        f.layerData.emplace();
        Qwen4PrefillTemporaries({&f.layerData->attentionNorm, &f.layerData->attentionInput,
            &f.layerData->attentionInjection, &f.layerData->attentionOutput,
            &f.layerData->mlpNorm, &f.layerData->mlpProjection, &f.layerData->mlpInput,
            &f.layerData->mlpHalfInput});
        auto &inputIds = f.inputIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &targetMultiHidden = f.targetMultiHidden;
        auto &verificationCapture = f.verificationCapture;
        auto &allowDecodeCudaGraph = f.allowDecodeCudaGraph;
        auto &hostInputTokens = f.hostInputTokens;
        auto &requestState = f.requestState;
        auto &plePrefetch = f.plePrefetch;
        auto &hiddenStates = f.hiddenStates;
        auto &nextHiddenStates = f.nextHiddenStates;
        auto &carriedAttentionNorm = f.carriedAttentionNorm;
        auto &carriedAttentionProjection = f.carriedAttentionProjection;
        auto &hasCarriedAttentionNorm = f.hasCarriedAttentionNorm;
        auto &hasCarriedAttentionProjection = f.hasCarriedAttentionProjection;
        auto &usedDecodeCudaGraph = f.usedDecodeCudaGraph;
        auto &logits = f.logits;
        auto &effectiveAttentionMask = f.effectiveAttentionMask;
        auto &qsaDeviceCompatibleMask = f.qsaDeviceCompatibleMask;
        ApplyDeviceMap(this->deviceMap, layer + 1, this->block_cnt);

        // Start the next QSA transfer while the intervening recurrent
        // layers are running. A forward only borrows its own device arena.
        if (kvMemConfig.enabled && servingCache && !f.kvPrefetch && !verificationCapture &&
            inputIds.dims[1] >= 32 && f.qsaPreviousLength >= kvMemConfig.residentTokens &&
            qsaDeviceCompatibleMask && !qwen4MtpDecodeEquivalentTarget &&
            !Q4CudaGraphIsCapturingFast()) {
            int next = layer;
            while (next < f.endLayer && IsLinearAttentionLayer(next)) ++next;
            if (next < f.endLayer) {
                const Data &key = pastKeyValues[next].first;
                if (key.kvMemCache && key.dataDeviceIds.size() == 1 &&
                    key.dataDeviceIds.front() == Q4CudaGetDevice()) {
                    if (auto arena = servingCache->KvPrefillWorkspace(key))
                        f.kvPrefetch.emplace().Start(key, inputIds.dims[1], arena);
                }
            }
        }
        if (!f.fixedPrefill && !f.pleGraphEmbedding.dims.empty() &&
            (layer == 0 || SelectDeviceFromMap(deviceMap, layer, block_cnt) !=
                           SelectDeviceFromMap(deviceMap, layer + 1, block_cnt))) {
            const auto stageDevice = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
            int stageEnd = layer + 1;
            while (stageEnd < block_cnt &&
                SelectDeviceFromMap(deviceMap, stageEnd + 1, block_cnt) == stageDevice) ++stageEnd;
            auto devices = GetExecutor()->GetDeviceIds("cuda");
            if (devices.empty()) devices.push_back(0);
            if (devices.size() == 1 && Qwen4CudaOnlyDeviceMap(deviceMap)) {
                Q4CudaSetDevice(devices[0]);
                hiddenStates->ToDevice(CUDA, devices);
                Data unused;
                if (TryRunDecodeCudaGraphBackbone(f.graphMode, layer, true, *hiddenStates,
                        unused, unused, *effectiveAttentionMask, f.PositionsFor(*hiddenStates),
                        qsaDeviceCompatibleMask, pastKeyValues, *requestState, logits,
                        targetMultiHidden, verificationCapture, stageEnd, nextHiddenStates,
                        layer <= pleLayer && pleLayer < stageEnd ? &f.pleGraphEmbedding : nullptr)) {
                    if (stageEnd == block_cnt) {
                        usedDecodeCudaGraph = true;
                        return ForwardState::Complete;
                    }
                    std::swap(hiddenStates, nextHiddenStates);
                    carriedAttentionNorm.FreeSpace(); carriedAttentionProjection.FreeSpace();
                    hasCarriedAttentionNorm = hasCarriedAttentionProjection = false;
                    layer = stageEnd - 1;
                    return ForwardState::Skip;
                }
                f.EnsureFallbackCausalMask();
            }
        }

        if (layer == 0 && allowDecodeCudaGraph &&
            verificationCapture == nullptr &&
            TryRunThreadTpPrefixCudaGraph(*hiddenStates, pastKeyValues)) {
            return ForwardState::Skip;
        }

        if (layer == 0 && this->pleLayer > 0 &&
            threadTpRank < 0 && verificationCapture == nullptr &&
            f.graphMode == ExecutionMode::Gpu &&
            !Q4CudaGraphIsCapturingFast() &&
            f.pleGraphEmbedding.dims.empty() && !f.pleAsyncPending &&
            hiddenStates->dataDevice == DataDevice::CUDA && !hiddenStates->multiDeviceData &&
            hiddenStates->dataType == DataType::FLOAT32 &&
            hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
            hiddenStates->dims[1] >= 32 && hiddenStates->dims[1] <= 65535 &&
            this->hcCount == 4 && this->embed_dim == 2048 && this->pleConvKernel == 4 &&
            inputIds.dims.size() == 2 && inputIds.dims[0] == 1 && inputIds.dims[1] == hiddenStates->dims[1]) {
            const int dev = hiddenStates->dataDeviceIds.empty() ? Q4CudaGetDevice() : hiddenStates->dataDeviceIds[0];
            if (EnsurePinnedPleContext(dev)) {
                const int seq = inputIds.dims[1];
                std::vector<int> extracted;
                const std::vector<int> *tokPtr = hostInputTokens;
                if (!tokPtr || tokPtr->size() < size_t(seq)) {
                    Data idsCpu;
                    const Data *srcIds = &inputIds;
                    if (inputIds.dataDevice != DataDevice::CPU || inputIds.dataType != DataType::FLOAT32) {
                        ToDataType(inputIds, idsCpu, DataType::FLOAT32);
                        idsCpu.ToDevice(DataDevice::CPU);
                        srcIds = &idsCpu;
                    }
                    if (srcIds->cpuData) {
                        const float *vals = reinterpret_cast<const float *>(srcIds->cpuData);
                        extracted.resize(seq);
                        for (int i = 0; i < seq; ++i) extracted[i] = int(vals[i] + 0.01f);
                        tokPtr = &extracted;
                    }
                }
                if (tokPtr && tokPtr->size() >= size_t(seq)) {
                    Q4CudaSetDevice(dev);
                    int p1 = requestState->previousToken1 < 0 ? eosToken : requestState->previousToken1;
                    int p2 = requestState->previousToken2 < 0 ? eosToken : requestState->previousToken2;
                    f.pleAsyncEmbedding.FreeSpace();
                    f.pleAsyncEmbedding.dataType = DataType::FLOAT16;
                    f.pleAsyncEmbedding.UpdateUnitSize();
                    f.pleAsyncEmbedding.Resize({1, seq, pleEmbedDim});
                    f.pleAsyncEmbedding.ToDevice(DataDevice::CUDA, std::vector<int>{dev}, false);
                    f.pleAsyncEmbedding.Allocate(false);
                    if (Q4CudaQwen4PrefetchPinnedPleHalfAsync(
                            pinnedPleCtx, tokPtr->data(), p1, p2, f.pleAsyncEmbedding.cudaData, seq)) {
                        int np1 = p1, np2 = p2;
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, np1, np2);
                        f.pleAsyncNextP1 = np1;
                        f.pleAsyncNextP2 = np2;
                        f.pleAsyncTokens.assign(tokPtr->begin(), tokPtr->begin() + seq);
                        f.pleAsyncPending = true;
                    } else {
                        f.pleAsyncEmbedding.FreeSpace();
                    }
                }
            }
        }

        if (layer == this->pleLayer) {
            Data pleOutput;
            Qwen4PrefillTemporaries({&pleOutput});
            if (verificationCapture != nullptr) {
                verificationCapture->pleInput.CopyFrom(*hiddenStates);
            }
            bool pleAddedInplace = false;
            if (threadTpRank < 0 && verificationCapture == nullptr &&
                f.graphMode == ExecutionMode::Gpu &&
                (f.fixedPrefill || !Q4CudaGraphIsCapturingFast()) &&
                hiddenStates->dataDevice == DataDevice::CUDA &&
                hiddenStates->dataType == DataType::FLOAT32 &&
                hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
                hiddenStates->dims[1] >= 2 &&
                this->hcCount == 4 && this->embed_dim == 2048 && this->pleConvKernel == 4) {
                Data localEmbedding;
                bool consumedAsyncPle = false;
                bool stagedFp8 = false;
                Data *embPtr = f.pleGraphEmbedding.dims.empty() ? nullptr : &f.pleGraphEmbedding;
                if (!embPtr && f.pleAsyncPending) {
                    const bool asyncOk = Q4CudaQwen4WaitPinnedPleAsync(pinnedPleCtx);
                    f.pleAsyncPending = false;
                    if (asyncOk) {
                        requestState->previousToken1 = f.pleAsyncNextP1;
                        requestState->previousToken2 = f.pleAsyncNextP2;
                        requestState->processedTokens.insert(requestState->processedTokens.end(),
                            f.pleAsyncTokens.begin(), f.pleAsyncTokens.end());
                        f.pleAsyncTokens.clear();
                        embPtr = &f.pleAsyncEmbedding;
                        consumedAsyncPle = true;
                    } else {
                        f.pleAsyncTokens.clear();
                        f.pleAsyncEmbedding.FreeSpace();
                    }
                }
                // When the host table cannot be mapped, upload just the selected FP8 rows.
                if (!embPtr && !pleDiskReader && !threadTpOwner && !threadTpState && deviceMap.size() <= 1 &&
                    !hiddenStates->multiDeviceData && hostInputTokens && inputIds.dims.size() == 2 &&
                    inputIds.dims[0] == 1 && inputIds.dims[1] >= 32 &&
                    hostInputTokens->size() == size_t(inputIds.dims[1])) {
                    const int dev = hiddenStates->dataDeviceIds.empty()
                        ? Q4CudaGetDevice() : hiddenStates->dataDeviceIds.front();
                    Qwen4CudaDeviceGuard guard({dev});
                    if (!EnsurePinnedPleContext(dev) && StagePackedPrefillPLE(*hostInputTokens, *requestState,
                            requestState->pleRawFp8Staging, localEmbedding, dev)) {
                        stagedFp8 = true;
                        embPtr = &localEmbedding;
                    }
                }
                if (!embPtr) {
                    PreparePLEEmbedding(*hiddenStates, inputIds, *requestState, localEmbedding,
                                        hostInputTokens, &plePrefetch);
                    embPtr = &localEmbedding;
                }
                const std::string ple = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";
                const int channels = this->hcCount * this->embed_dim;
                const int dilation = this->ngramSize;
                const int historyLength = (this->pleConvKernel - 1) * dilation;
                if ((int)requestState->convHistory.size() != historyLength * channels) {
                    requestState->convHistory.assign((size_t)historyLength * channels, 0.0f);
                }
                std::vector<int> targetDeviceIds = hiddenStates->dataDeviceIds;
                if (targetDeviceIds.empty()) targetDeviceIds = {Q4CudaGetDevice()};
                auto sameHistoryDevice = [&](const std::shared_ptr<Data> &history) {
                    return history != nullptr && history->dataDevice == DataDevice::CUDA &&
                        history->dataDeviceIds == targetDeviceIds && history->dataType == DataType::FLOAT32 &&
                        history->dims == std::vector<int>({historyLength, channels}) && history->cudaData != nullptr;
                };
                if (requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex] != nullptr &&
                    !sameHistoryDevice(requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex])) {
                    MaterializePLEHostHistory(*requestState);
                    requestState->pleConvHistoryTensors[0].reset();
                    requestState->pleConvHistoryTensors[1].reset();
                    requestState->pleConvHistoryIndex = 0;
                }
                if (!sameHistoryDevice(requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex])) {
                    requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex] =
                        std::make_shared<Data>(DataType::FLOAT32, std::vector<int>({historyLength, channels}),
                                               requestState->convHistory);
                    requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex]->ToDevice(
                        DataDevice::CUDA, targetDeviceIds);
                }
                const int nextIndex = 1 - requestState->pleConvHistoryIndex;
                if (!sameHistoryDevice(requestState->pleConvHistoryTensors[nextIndex])) {
                    requestState->pleConvHistoryTensors[nextIndex] =
                        std::make_shared<Data>(DataType::FLOAT32, std::vector<int>({historyLength, channels}));
                    requestState->pleConvHistoryTensors[nextIndex]->ToDevice(
                        DataDevice::CUDA, targetDeviceIds, false);
                    requestState->pleConvHistoryTensors[nextIndex]->Allocate(false);
                }
                Data &convWeight = this->weight[ple + "conv1d.weight"];
                if (convWeight.dataType != DataType::FLOAT32) {
                    convWeight.ToDevice(DataDevice::CPU);
                    ToDataType(convWeight, DataType::FLOAT32);
                }
                convWeight.ToDevice(DataDevice::CUDA, targetDeviceIds);
                Data &keyW = this->weight[ple + "key_proj.weight"];
                Data &valW = this->weight[ple + "value_proj.weight"];
                Data &nkW = this->weight[ple + "norm_key.weight"];
                Data &nqW = this->weight[ple + "norm_query.weight"];
                Data &ncW = this->weight[ple + "norm_conv.weight"];
                keyW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                valW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                nkW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                nqW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                ncW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                if (stagedFp8) {
                    // Keep the original FP32 projection partition and rounding of host PLE.
                    Data value, keyNormed, queryNormed;
                    ProjectPLEInputs(ple, *embPtr, *hiddenStates, keyNormed, queryNormed, value);
                    RunPLEFromProjected(keyNormed, queryNormed, value, *hiddenStates, *requestState, pleOutput);
                } else if (qwen4::TryFusedPlePrefillInplace(
                        *embPtr, *hiddenStates, keyW, valW, nkW, nqW, ncW, convWeight,
                        *requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex],
                        *requestState->pleConvHistoryTensors[nextIndex],
                        this->hcCount, this->pleConvKernel, dilation, this->rms_norm_eps)) {
                    requestState->pleConvHistoryIndex = nextIndex;
                    pleAddedInplace = true;
                } else {
                    if (embPtr->dataType != DataType::FLOAT32) {
                        ToDataType(*embPtr, DataType::FLOAT32);
                    }
                    if (f.fixedPrefill && fastq4::MappedExperts::active() &&
                            hiddenStates->dims[1] > qwen4::HyperPrefillTileRows) {
                        const int n = hiddenStates->dims[1];
                        for (int i=0; i<n; i+=qwen4::HyperPrefillTileRows) {
                            int count = std::min(qwen4::HyperPrefillTileRows,n-i);
                            Data x, h, tile;
                            Qwen4BatchView(x,*embPtr,i,count);
                            Qwen4BatchView(h,*hiddenStates,i,count);
                            RunPLEProjection(x,h,*requestState,tile,nullptr);
                            AddTo(h,tile);
                        }
                        pleAddedInplace = true;
                    } else RunPLEProjection(*embPtr, *hiddenStates, *requestState, pleOutput, nullptr);
                }
                if (consumedAsyncPle) {
                    f.pleAsyncEmbedding.FreeSpace();
                }
            } else
            if (threadTpRank >= 0) {
                RunThreadTpPLE(*hiddenStates, inputIds, *requestState, pleOutput,
                               hostInputTokens, &plePrefetch, !verificationCapture);
            } else {
                RunPLE(*hiddenStates, inputIds, *requestState, pleOutput,
                       hostInputTokens, &plePrefetch,
                       verificationCapture != nullptr
                           ? &verificationCapture->pleNormalized : nullptr,
                       f.pleGraphEmbedding.dims.empty() ? nullptr : &f.pleGraphEmbedding);
            }
            if (!pleAddedInplace) {
                AddTo(*hiddenStates, pleOutput);
            }
            DumpTensorIfRequested("layer_" + std::to_string(layer) +
                                  "_ple", *hiddenStates);
            carriedAttentionNorm.FreeSpace();
            carriedAttentionProjection.FreeSpace();
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
            const int tpWorld = ThreadTpWorldSize();
            if ((tpWorld == 2 || (tpWorld == 4 && threadTpOwner->parallelPrefill)) &&
                f.graphMode == ExecutionMode::Gpu &&
                !f.prefill && !verificationCapture && !f.allVerificationTokens &&
                (!targetMultiHidden || threadTpOwner->fusedMtp) &&
                !qwen4MtpDecodeEquivalentTarget && !qwen4IndependentDecode &&
                !Q4CudaGraphIsCapturingFast() && !Qwen4TensorDumpDirectory() &&
                hiddenStates && hiddenStates->dataDevice == DataDevice::CUDA &&
                hiddenStates->dataType == DataType::FLOAT32 &&
                hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
                hiddenStates->dims[1] >= 256 && (tpWorld == 2 || hiddenStates->dims[1] % tpWorld == 0) &&
                this->hcCount == 4 && (this->embed_dim % 4) == 0) {
                const int fullRows = hiddenStates->dims[1];
                const int first = ThreadTpState::RowStart(fullRows, tpWorld, threadTpRank);
                const int localRows = ThreadTpState::RowStart(fullRows, tpWorld, threadTpRank + 1) - first;
                const int fullWidth = hiddenStates->dims[2];
                const int dev = threadTpOwner->devices[threadTpRank];
                nextHiddenStates->FreeSpace();
                nextHiddenStates->dataType = DataType::FLOAT32;
                nextHiddenStates->UpdateUnitSize();
                nextHiddenStates->dataDevice = DataDevice::CUDA;
                nextHiddenStates->dataDeviceIds = {dev};
                nextHiddenStates->Resize({1, localRows, fullWidth});
                nextHiddenStates->Allocate(false);
                const size_t localBytes = (size_t)localRows * fullWidth * sizeof(float);
                const size_t offsetBytes = size_t(first) * fullWidth * sizeof(float);
                Q4CudaCopyFromDeviceToDevice(
                    nextHiddenStates->cudaData,
                    static_cast<uint8_t *>(hiddenStates->cudaData) + offsetBytes,
                    localBytes);
                std::swap(hiddenStates, nextHiddenStates);
                nextHiddenStates->FreeSpace();
                f.hcSeqParallel = true;
                // Already-sharded prompts retain their original local GEMM policy.
                if (tpWorld == 2 && (targetMultiHidden || fullRows % 2) &&
                    Q4CudaRuntimeArch() == 75 && fullWidth == 8192)
                    f.hyperShard.emplace(fullRows);
            }

            // PLE's host lookup separates the TP layer-0 graph from the
            // backbone. From here the standard linear-attention,
            // MoE and graph-safe full-attention operations can share the
            // existing whole-backbone graph.
            if (allowDecodeCudaGraph &&
                (inputIds.dims[1] == 1 ||
                 verificationCapture != nullptr) &&
                GetBackendOptions().cudaGraph) {
                Data unusedAttention;
                const Data &graphPositionIds =
                    f.PositionsFor(*hiddenStates);
                if (TryRunDecodeCudaGraphBackbone(f.graphMode,
                        layer, true, *hiddenStates,
                        unusedAttention, unusedAttention,
                        *effectiveAttentionMask, graphPositionIds,
                        qsaDeviceCompatibleMask,
                        pastKeyValues, *requestState, logits,
                        targetMultiHidden, verificationCapture)) {
                    usedDecodeCudaGraph = true;
                    return ForwardState::Complete;
                }
                f.EnsureFallbackCausalMask();
            }
        }

        if (allowDecodeCudaGraph && GetBackendOptions().cudaGraph && !f.prefill &&
            (inputIds.dims[1] == 1 || (verificationCapture &&
                f.decodeEquivalentGdn && GraphPolicy::VerifierRows(*this, inputIds.dims[1]))) &&
            (layer == 0 || layer == this->pleLayer ||
             SelectDeviceFromMap(this->deviceMap, layer, this->block_cnt) !=
             SelectDeviceFromMap(this->deviceMap, layer + 1, this->block_cnt))) {
            const std::string stageDevice = SelectDeviceFromMap(
                this->deviceMap, layer + 1, this->block_cnt);
            int stageEnd = layer + 1;
            while (stageEnd < this->block_cnt && stageEnd != this->pleLayer &&
                   SelectDeviceFromMap(this->deviceMap, stageEnd + 1,
                                       this->block_cnt) == stageDevice) {
                ++stageEnd;
            }
            auto devices = GetExecutor()->GetDeviceIds("cuda");
            if (devices.empty()) devices.push_back(0);
            if (devices.size() == 1 && Qwen4CudaOnlyDeviceMap(this->deviceMap)) {
                // ApplyDeviceMap selects the executor but does not move a
                // preceding stage's residual. Stage graphs must see local
                // inputs and a local position tensor before eligibility.
                Q4CudaSetDevice(devices[0]);
                hiddenStates->ToDevice(DataDevice::CUDA, devices);
                Data unusedAttention;
                if (TryRunDecodeCudaGraphBackbone(f.graphMode, layer, true, *hiddenStates,
                        unusedAttention, unusedAttention, *effectiveAttentionMask,
                        f.PositionsFor(*hiddenStates), qsaDeviceCompatibleMask,
                        pastKeyValues, *requestState, logits, targetMultiHidden,
                        verificationCapture, stageEnd, nextHiddenStates)) {
                    if (stageEnd == this->block_cnt) {
                        usedDecodeCudaGraph = true;
                        return ForwardState::Complete;
                    }
                    std::swap(hiddenStates, nextHiddenStates);
                    carriedAttentionNorm.FreeSpace();
                    carriedAttentionProjection.FreeSpace();
                    hasCarriedAttentionNorm = false;
                    hasCarriedAttentionProjection = false;
                    layer = stageEnd - 1;
                    return ForwardState::Skip;
                }
                f.EnsureFallbackCausalMask();
            }
        }
        return ForwardState::Continue;
    }

    bool Qwen4ExpModel::RunForwardAttention(ForwardWorkspace &f, int layer) {
        auto &attentionNorm = f.layerData->attentionNorm;
        auto &attentionInput = f.layerData->attentionInput;
        auto &attentionInjection = f.layerData->attentionInjection;
        auto &attentionOutput = f.layerData->attentionOutput;
        auto &mlpNorm = f.layerData->mlpNorm;
        auto &mlpProjection = f.layerData->mlpProjection;
        auto &inputIds = f.inputIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &generationConfig = f.generationConfig;
        auto &verificationCapture = f.verificationCapture;
        auto &requestState = f.requestState;
        auto &hiddenStates = f.hiddenStates;
        auto &carriedAttentionProjection = f.carriedAttentionProjection;
        auto &hasCarriedAttentionNorm = f.hasCarriedAttentionNorm;
        auto &hasCarriedAttentionProjection = f.hasCarriedAttentionProjection;
        auto &effectiveAttentionMask = f.effectiveAttentionMask;
        auto &qsaDeviceCompatibleMask = f.qsaDeviceCompatibleMask;
        const std::string layerPrefix = languagePrefix + "layers." +
                                        std::to_string(layer) + ".";
        const std::string attentionHyperPrefix =
            layerPrefix + "attn_hyper_connection.";
        // A sequence-parallel AllGather must use the same element type on every
        // rank. Only the draft owner has a local DFlash session.
        const bool keepAttentionFp32 = (f.hcSeqParallel && threadTpOwner && threadTpOwner->hasDFlash) ||
            (dflash && !requestState->mtpDisabled &&
            requestState->mtpState && requestState->mtpState->dflashSession) ||
            Qwen4TensorDumpDirectory() != nullptr;
        const DataType attnMixType = (dataType == FLOAT16 || dataType == BFLOAT16) ? dataType : FLOAT32;
        Data localAttentionInput;
        bool attentionGathered = false;
        if (f.hcSeqParallel) Qwen4PrefillTemporaries({&localAttentionInput});
        Data &attnMixDest = f.hcSeqParallel ? localAttentionInput : attentionInput;
        if (f.mlpBlock) {
            if (!f.TryTiledFactoredHyperRead(f.mlpBlock->output, f.mlpBlock->injection,
                    attentionHyperPrefix, attnMixDest, attentionInjection, attnMixType,
                    attentionInput, attentionGathered, keepAttentionFp32)) {
                f.FinishScatter(f.mlpBlock->output);
                Data *projSt = f.ProjectionStorage(attentionHyperPrefix, f.carriedAttentionProjection);
                f.AdvanceHyperResidual(f.mlpBlock->output, f.mlpBlock->injection,
                    this->weight[attentionHyperPrefix + "hc_norm.weight"],
                    f.carriedAttentionNorm, projSt);
                HyperMixNormalized(f.carriedAttentionNorm, attentionHyperPrefix,
                                   attnMixDest, &attentionInjection,
                                   projSt, hiddenStates, attnMixType);
                f.carriedAttentionNorm.FreeSpace();
                if (projSt) f.carriedAttentionProjection.FreeSpace();
            }
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
        } else {
            bool fusedFirstRead = false;
            if (!hasCarriedAttentionNorm && !qwen4MtpDecodeEquivalentTarget &&
                f.verificationCapture == nullptr && f.targetMultiHidden == nullptr &&
                attnMixType == FLOAT16 && hiddenStates && hiddenStates->dataDevice == CUDA &&
                hiddenStates->dataType == FLOAT32 && hiddenStates->dims.size() == 3 &&
                hiddenStates->dims[0] == 1 && hiddenStates->dataDeviceIds.size() == 1 &&
                qwen4::CanFuseHyperPrefill(*hiddenStates, this->hcCount)) {
                const int dev = hiddenStates->dataDeviceIds.front();
                const int rows = hiddenStates->dims[1];
                const int width = hiddenStates->dims[2] / this->hcCount;
                Data &normW = this->weight[attentionHyperPrefix + "hc_norm.weight"];
                Data downScratch, upScratch, injScratch;
                auto *down = qwen4::HyperPrefillWeight(this->weight[attentionHyperPrefix + "input_mix_weight_down.weight"], downScratch, dev);
                auto *up = qwen4::HyperPrefillWeight(this->weight[attentionHyperPrefix + "input_mix_weight_up.weight"], upScratch, dev);
                auto *inj = qwen4::HyperPrefillWeight(this->weight[attentionHyperPrefix + "block_inject_weight.weight"], injScratch, dev);
                if (normW.dataDevice == CUDA && normW.dataType == FLOAT32 && down && up && inj) {
                    auto prep = [&](Data &d, DataType dt, const std::vector<int> &dims) {
                        d.FreeSpace(); d.dataType = dt; d.UpdateUnitSize(); d.Resize(dims);
                        d.ToDevice(CUDA, {dev}, false); d.Allocate(false);
                    };
                    prep(attnMixDest, keepAttentionFp32 ? qwen4::HyperPrefillMixType(*down, FLOAT16) : FLOAT16, {1, rows, width});
                    prep(attentionInjection, FLOAT32, {1, rows, this->hcCount});
                    fusedFirstRead = qwen4::TryFusedHyperPrefill(*hiddenStates, nullptr, nullptr,
                        normW, *down, *up, inj, this->hcCount, this->rms_norm_eps,
                        *hiddenStates, attnMixDest, &attentionInjection);
                    if (!fusedFirstRead) attnMixDest.FreeSpace();
                }
            }
            if (!fusedFirstRead) {
                Data *normalizedAttention = &attentionNorm;
                if (hasCarriedAttentionNorm) {
                    normalizedAttention = &f.carriedAttentionNorm;
                } else {
                    GroupedRMSNorm(
                        *hiddenStates,
                        this->weight[attentionHyperPrefix + "hc_norm.weight"],
                        attentionNorm);
                }
                Data *attentionProjection =
                    hasCarriedAttentionProjection
                        ? &carriedAttentionProjection : nullptr;
                HyperMixNormalized(*normalizedAttention, attentionHyperPrefix,
                                   attnMixDest, &attentionInjection,
                                   attentionProjection, hiddenStates, attnMixType);
                normalizedAttention->FreeSpace();
                if (attentionProjection != nullptr) {
                    carriedAttentionProjection.FreeSpace();
                }
            }
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
        }
        if (f.hcSeqParallel && !attentionGathered) {
            Q4Check(ThreadTpAllGatherRows(localAttentionInput, attentionInput, inputIds.dims[1]),
                            "Qwen4 HC-SP attention AllGather failed.");
            localAttentionInput.FreeSpace();
        }
        f.mlpBlock.emplace();
        Qwen4PrefillTemporaries({&f.mlpBlock->injection, &f.mlpBlock->output});
        if (dflash && !requestState->mtpDisabled && requestState->mtpState && requestState->mtpState->dflashSession) {
            dflash->Capture(*requestState->mtpState->dflashSession, layer, attentionInput);
        }
        const Data *layerPositionIds = &f.positionIds;
        {
            Qwen4ReduceScatterScope spGuard(f.hcSeqParallel, f.PeerHyperTile() ? &attentionOutput : nullptr);
            if (this->IsLinearAttentionLayer(layer)) {
                RunLinearAttention(layer, attentionInput, pastKeyValues[layer].first,
                                   pastKeyValues[layer].second, attentionOutput,
                                   verificationCapture, inputIds.dims[1] > 1);
            } else {
                f.EnsureFallbackCausalMask();
                layerPositionIds = &f.PositionsFor(attentionInput);
                if (!(requestState->causalServingCache && Qwen4IsPagedKV(pastKeyValues[layer].first) &&
                      pastKeyValues[layer].first.pagedKVCacheData->auxiliaryPages) &&
                    f.qsaPreviousLength == 0 && qsaDeviceCompatibleMask &&
                    (!requestState->UsesMediaPositions() || kvMemConfig.enabled) && attentionInput.dataDevice == CUDA) {
                    // Both ordinary and pipelined prefill know the complete
                    // prompt before their first chunk. Reserve before decode
                    // can cross an aligned QSA compression-group boundary.
                    const int prompt = std::max(generationConfig.input_token_length, inputIds.dims[1]);
                    // Verification appends a full block before rejected rows are
                    // rolled back, including at the last logical context boundary.
                    const int lookahead = kvMemConfig.enabled ? KvMemLookahead() : 0;
                    const int reserve = kvMemConfig.enabled ? KvMemPrefixCapacity(prompt) : prompt;
                    if (!UsesDirectKvMemIndex(*requestState))
                        GetQsaHostMirror(*requestState, layer)->ReserveForPrefill(
                            reserve + lookahead, reserve > prompt ? 1 : generationConfig.output_token_limit, indexerHeadDim);
                    if (kvMemConfig.enabled && servingCache && attentionInput.dataDeviceIds.size() == 1 &&
                        !Q4CudaGraphIsCapturingFast())
                        ReserveKvMemPrefill(attentionInput.dataDeviceIds.front(), prompt);
                }
                RunFullAttention(layer, attentionInput,
                                 *effectiveAttentionMask,
                                 *layerPositionIds,
                                 qsaDeviceCompatibleMask,
                                 pastKeyValues[layer].first,
                                 pastKeyValues[layer].second,
                                 *requestState,
                                 attentionOutput,
                                 verificationCapture == nullptr ? nullptr :
                                     &verificationCapture->qsaRawKeys[layer],
                                 f.decodeReserveTokens, nullptr, nullptr,
                                 f.kvPrefetch ? &*f.kvPrefetch : nullptr);
                f.kvPrefetch.reset();
            }
        }
        DumpTensorIfRequested("layer_" + std::to_string(layer) +
                              "_attention", attentionOutput);
        if (f.allowDecodeCudaGraph && !IsLinearAttentionLayer(layer) && layer == kvCacheId &&
            TryRunDecodeCudaGraphBackbone(f.graphMode,
                layer, false, *hiddenStates, attentionOutput, attentionInjection,
                *effectiveAttentionMask, *layerPositionIds, qsaDeviceCompatibleMask,
                pastKeyValues, *requestState, f.logits,
                f.targetMultiHidden, verificationCapture)) {
            f.usedDecodeCudaGraph = true;
            return true;
        }
        const std::string mlpHyperPrefix =
            layerPrefix + "mlp_hyper_connection.";
        const DataType mlpPrefillType = ((dataType == FLOAT16 || dataType == BFLOAT16) &&
            f.graphMode == ExecutionMode::Gpu && !qwen4MtpDecodeEquivalentTarget)
            ? dataType : DataType::FLOAT32;
        Data localMlpInput;
        bool mlpGathered = false;
        if (f.hcSeqParallel) Qwen4PrefillTemporaries({&localMlpInput});
        Data &mlpMixDest = f.hcSeqParallel ? localMlpInput : f.layerData->mlpInput;
        Data *mlpHalfDest = (!f.hcSeqParallel && dataType == FLOAT16 && f.graphMode == ExecutionMode::Gpu &&
                             !qwen4MtpDecodeEquivalentTarget) ? &f.layerData->mlpHalfInput : nullptr;
        if (f.TryTiledFactoredHyperRead(attentionOutput, attentionInjection,
                mlpHyperPrefix, mlpMixDest, f.mlpBlock->injection, mlpPrefillType,
                f.layerData->mlpInput, mlpGathered, true, mlpHalfDest)) {
            if (ReusePrefillWorkspace(inputIds.dims[1]) && !verificationCapture) {
                ReleasePrefillTemporary(attentionInput);
                ReleasePrefillTemporary(attentionOutput);
                ReleasePrefillTemporary(attentionInjection);
            }
        } else {
            f.FinishScatter(attentionOutput);
            Data *mlpProjectionStorage =
                f.ProjectionStorage(
                    mlpHyperPrefix, mlpProjection);
            f.AdvanceHyperResidual(attentionOutput, attentionInjection,
                weight[mlpHyperPrefix + "hc_norm.weight"], mlpNorm, mlpProjectionStorage);
            if (ReusePrefillWorkspace(inputIds.dims[1]) && !verificationCapture) {
                ReleasePrefillTemporary(attentionInput);
                ReleasePrefillTemporary(attentionOutput);
                ReleasePrefillTemporary(attentionInjection);
            }

            HyperMixNormalized(mlpNorm, mlpHyperPrefix,
                               mlpMixDest, &f.mlpBlock->injection,
                               mlpProjectionStorage, hiddenStates, mlpPrefillType);
            mlpNorm.FreeSpace();
            mlpProjection.FreeSpace();
        }
        if (f.hcSeqParallel && !mlpGathered) {
            Q4Check(ThreadTpAllGatherRows(localMlpInput, f.layerData->mlpInput, inputIds.dims[1]),
                            "Qwen4 HC-SP MLP AllGather failed.");
            localMlpInput.FreeSpace();
        }
        return false;
    }

    void Qwen4ExpModel::EndForwardLayer(ForwardWorkspace &f, int layer) {
        auto &mlpInjection = f.mlpBlock->injection;
        auto &hiddenStates = f.hiddenStates;
        auto &nextHiddenStates = f.nextHiddenStates;
        auto &hasCarriedAttentionNorm = f.hasCarriedAttentionNorm;
        auto &hasCarriedAttentionProjection = f.hasCarriedAttentionProjection;
        auto &mlpOutput = f.mlpBlock->output;
        bool carryMlpBlock = false;
        if (layer + 1 == this->block_cnt) {
            const std::string finalHyperPrefix =
                languagePrefix + "hyper_connection_mixer.";
            const bool intermediateChunkSkip =
                !f.prefill && !f.usedDecodeCudaGraph && !f.logitsReady && !f.batchSampledToken &&
                f.allVerificationTokens == nullptr && !f.generationConfig.output_logits &&
                f.targetMultiHidden == nullptr && !Qwen4TensorDumpDirectory() &&
                (this->isIntermediateChunkedPrefill ||
                 (f.generationConfig.input_token_length > 0 &&
                  (f.qsaPreviousLength + f.inputIds.dims[1]) < f.generationConfig.input_token_length &&
                  int(f.requestState->processedTokens.size()) < f.generationConfig.input_token_length));
            if (intermediateChunkSkip) {
                f.hasFinalHyperNorm = false;
                hasCarriedAttentionNorm = false;
            }
            else if (!f.prefill && !f.hcSeqParallel && !f.usedDecodeCudaGraph && !f.logitsReady &&
                     !f.batchSampledToken && f.allVerificationTokens == nullptr &&
                     f.targetMultiHidden == nullptr && !Qwen4TensorDumpDirectory() &&
                     hiddenStates && hiddenStates->dataDevice == DataDevice::CUDA && hiddenStates->cudaData &&
                     hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 && hiddenStates->dims[1] > 1 &&
                     mlpOutput.dataDevice == DataDevice::CUDA && mlpOutput.cudaData &&
                     mlpInjection.dataDevice == DataDevice::CUDA && mlpInjection.cudaData &&
                     hiddenStates->dataDeviceIds.size() == 1 &&
                     mlpOutput.dataDeviceIds == hiddenStates->dataDeviceIds &&
                     mlpInjection.dataDeviceIds == hiddenStates->dataDeviceIds) {
                // Only the last prompt position feeds the final mixer and vocabulary head.
                const size_t lastRow = size_t(hiddenStates->dims[1] - 1);
                const size_t hRowBytes = size_t(hiddenStates->dims[2]) * hiddenStates->unitSize;
                const size_t mRowBytes = size_t(mlpOutput.dims.back()) * mlpOutput.unitSize;
                const size_t iRowBytes = size_t(mlpInjection.dims.back()) * mlpInjection.unitSize;
                Data lastHid, lastMlp, lastInj, lastRes;
                lastHid.FakeFrom(*hiddenStates, lastRow * hRowBytes);
                lastHid.Resize({1, 1, hiddenStates->dims[2]});
                lastMlp.FakeFrom(mlpOutput, lastRow * mRowBytes);
                lastMlp.Resize({1, 1, mlpOutput.dims.back()});
                lastInj.FakeFrom(mlpInjection, lastRow * iRowBytes);
                lastInj.Resize({1, 1, mlpInjection.dims.back()});
                HyperCombineRMSNorm(lastHid, lastMlp, lastInj,
                    weight[finalHyperPrefix + "hc_norm.weight"], lastRes, f.finalHyperNorm, nullptr);
                f.hasFinalHyperNorm = true;
                hasCarriedAttentionNorm = false;
            }
            else {
                f.AdvanceHyperResidual(mlpOutput, mlpInjection,
                    weight[finalHyperPrefix + "hc_norm.weight"], f.finalHyperNorm);
                f.hasFinalHyperNorm = true;
                hasCarriedAttentionNorm = false;
            }
        } else if (layer + 1 != this->pleLayer &&
                   SelectDeviceFromMap(this->deviceMap, layer + 1,
                                       this->block_cnt) ==
                   SelectDeviceFromMap(this->deviceMap, layer + 2,
                                       this->block_cnt)) {
            if (!qwen4MtpDecodeEquivalentTarget &&
                f.verificationCapture == nullptr && (!f.targetMultiHidden || f.hcSeqParallel) &&
                Qwen4TensorDumpDirectory() == nullptr &&
                hiddenStates && hiddenStates->dataDevice == DataDevice::CUDA &&
                hiddenStates->dataType == DataType::FLOAT32 &&
                hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
                (f.hcSeqParallel || hiddenStates->dims[1] >= qwen4::HyperPrefillTileRows * 2
                 || qwen4::CanFuseHyperPrefill(*hiddenStates, this->hcCount))) {
                carryMlpBlock = true;
                hasCarriedAttentionNorm = false;
                hasCarriedAttentionProjection = false;
            } else
            {
                const std::string nextAttentionHyperPrefix =
                    languagePrefix + "layers." +
                    std::to_string(layer + 1) +
                    ".attn_hyper_connection.";
                f.FinishScatter(mlpOutput);
                Data *carriedProjectionStorage =
                    f.ProjectionStorage(
                        nextAttentionHyperPrefix,
                        f.carriedAttentionProjection);
                f.AdvanceHyperResidual(mlpOutput, mlpInjection,
                    weight[nextAttentionHyperPrefix + "hc_norm.weight"],
                    f.carriedAttentionNorm, carriedProjectionStorage);
                hasCarriedAttentionNorm = true;
                hasCarriedAttentionProjection =
                    carriedProjectionStorage != nullptr;
            }
        } else {
            // PLE changes the residual before the next attention norm.
            // At a device boundary, carry only the residual and compute
            // the norm/projection on the receiving device; carrying both
            // intermediates would transfer the large activation again.
            // Neither the MLP input nor the old residual is needed by PLE.
            const int rows = f.inputIds.dims[1];
            f.FinishScatter(mlpOutput);
            const bool compact = !f.targetMultiHidden && !f.prefill && CompactPrefill(rows);
            const bool recycle = !f.verificationCapture && (compact || rows >= 32768) && ReusePrefillWorkspace(rows);
            if (compact && recycle) ReleasePrefillTemporary(f.layerData->mlpInput);
            // Before PLE the old residual has no remaining consumers. Each
            // vector belongs to one lane, so combine directly into its owner.
            if (!(f.fixedPrefill && fastq4::MappedExperts::active() &&
                    hiddenStates->dataType == FLOAT32 && mlpInjection.dataType == FLOAT32 &&
                    mlpOutput.dataType == FLOAT32 && !hiddenStates->isFake && !hiddenStates->cudaDataBorrowed &&
                    Q4CudaQwen4HyperCombine(*hiddenStates, mlpOutput, mlpInjection, *hiddenStates, hcCount))) {
                HyperCombine(*hiddenStates, mlpOutput, mlpInjection, *nextHiddenStates);
                std::swap(hiddenStates, nextHiddenStates);
            }
            if (recycle &&
                (nextHiddenStates == &f.hiddenBuffers[0] || nextHiddenStates == &f.hiddenBuffers[1]) &&
                !nextHiddenStates->cudaDataBorrowed)
                ReleasePrefillTemporary(*nextHiddenStates);
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
        }
        DumpTensorIfRequested("layer_" + std::to_string(layer) +
                              "_output", *hiddenStates);
        if (!carryMlpBlock) f.mlpBlock.reset();
        f.layerData.reset();
    }

    void Qwen4ExpModel::ProjectTargetLogits(Data &hidden, Data &logits, bool verifying) {
        Data &head = weight["lm_head.weight"];
        if (verifying) {
            bool adaptive;
            DraftMinProbability(&adaptive, true);
            if (qwen4::TryVerifyHead(hidden, head, logits, adaptive)) return;
        }
        Linear(hidden, head, Data(), logits);
    }

    std::vector<int> Qwen4ExpModel::FinishForward(ForwardWorkspace &f) {
        auto &inputIds = f.inputIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &generationConfig = f.generationConfig;
        auto &lastTokens = f.lastTokens;
        auto &retLogits = f.retLogits;
        auto &targetMultiHidden = f.targetMultiHidden;
        auto &allVerificationTokens = f.allVerificationTokens;
        auto &verificationAccepted = f.verificationAccepted;
        auto &verificationCapture = f.verificationCapture;
        auto &hostInputTokens = f.hostInputTokens;
        auto &prefill = f.prefill;
        auto &requestState = f.requestState;
        auto &hiddenStates = f.hiddenStates;
        auto &finalHyperNorm = f.finalHyperNorm;
        auto &hasFinalHyperNorm = f.hasFinalHyperNorm;
        auto &usedDecodeCudaGraph = f.usedDecodeCudaGraph;
        auto &logits = f.logits;
        auto &qsaPreviousLength = f.qsaPreviousLength;
        // The graph has submitted every expert reader. Retire the mailbox and
        // plan admissions while its final dense/head work is still running,
        // before sampling synchronizes the host. The backend keeps eviction
        // and uploads ordered after all submitted readers on this stream.
        const bool asynchronousVerification = allVerificationTokens && verificationAccepted &&
            !generationConfig.IsSimpleGreedy() && logits.dataDevice == CUDA &&
            requestState->mtpState != nullptr;
        auto finishExperts = [&] {
            if (usedDecodeCudaGraph && f.hybridStep && UseFullHybridGraph())
                f.hybridStep->decodeStep.Finish();
            if (f.samplingSubmitted) f.samplingSubmitted();
        };
        if (allVerificationTokens && verificationCapture && generationConfig.IsSimpleGreedy())
            PrepareTargetCommitPlan(pastKeyValues, *verificationCapture);
        if (!asynchronousVerification) finishExperts();
        if (prefill) {
            if (hiddenStates != prefill->hidden) prefill->hidden->CopyFrom(*hiddenStates);
            // Intermediate chunks still feed the draft's shifted prompt KV.
            if (targetMultiHidden && !prefill->sampleOutput)
                targetMultiHidden->CopyFrom(*hiddenStates);
            if (!prefill->sampleOutput) return {};
        }

        // Only rank zero owns retLogits. Use the shared request flag so all
        // vocabulary shards agree on whether to skip an intermediate chunk's logits.
        if (!prefill && !usedDecodeCudaGraph && !f.logitsReady && !f.batchSampledToken &&
            allVerificationTokens == nullptr && !generationConfig.output_logits && targetMultiHidden == nullptr &&
            (this->isIntermediateChunkedPrefill ||
             (generationConfig.input_token_length > 0 &&
              (qsaPreviousLength + inputIds.dims[1]) < generationConfig.input_token_length &&
              int(requestState->processedTokens.size()) < generationConfig.input_token_length))) {
            finalHyperNorm.FreeSpace();
            return {0};
        }
        if (!usedDecodeCudaGraph && !f.logitsReady) {
            Data lastHidden;
            Q4Check(hasFinalHyperNorm,
                            "Qwen4-Exp final hyper norm was not produced.");
            if (f.hcSeqParallel) {
                // Native MTP needs every final residual row to seed its shifted
                // prompt KV. Intermediate HC layers can stay sequence-sharded.
                if (targetMultiHidden) {
                    Q4Check(ThreadTpAllGatherRows(*hiddenStates, *targetMultiHidden, inputIds.dims[1]),
                                    "Qwen4 HC-SP MTP hidden AllGather failed.");
                }
                const int ownerRank = (int)threadTpOwner->devices.size() - 1;
                if (threadTpRank == ownerRank) {
                    Data finalHidden;
                    HyperMixNormalized(
                        finalHyperNorm, languagePrefix + "hyper_connection_mixer.",
                        finalHidden, nullptr);
                    finalHyperNorm.FreeSpace();
                    Split(finalHidden, 1, finalHidden.dims[1] - 1,
                          finalHidden.dims[1], lastHidden);
                    if (lastHidden.dataType != DataType::FLOAT32) {
                        ToDataType(lastHidden, DataType::FLOAT32);
                    }
                } else {
                    finalHyperNorm.FreeSpace();
                    lastHidden.dataType = DataType::FLOAT32;
                    lastHidden.UpdateUnitSize();
                    lastHidden.dataDevice = DataDevice::CUDA;
                    lastHidden.dataDeviceIds = {threadTpOwner->devices[threadTpRank]};
                    lastHidden.Resize({1, 1, this->embed_dim});
                    lastHidden.Allocate(false);
                }
                ThreadTpBroadcastFromRank(lastHidden, ownerRank);
            } else if (!allVerificationTokens && !Qwen4TensorDumpDirectory() &&
                       finalHyperNorm.dataDevice == DataDevice::CUDA && finalHyperNorm.dims.size() == 3 &&
                       finalHyperNorm.dims[0] == 1 && finalHyperNorm.dims[1] > 1) {
                // MTP consumes the residual stream, not the final mixer. Keep
                // the residual but only mix the position feeding the vocabulary.
                if (targetMultiHidden) targetMultiHidden->CopyFrom(*hiddenStates);
                Data lastNorm;
                const int end = finalHyperNorm.dims[1];
                Split(finalHyperNorm, 1, end - 1, end, lastNorm);
                HyperMixNormalized(lastNorm, languagePrefix + "hyper_connection_mixer.", lastHidden, nullptr);
                finalHyperNorm.FreeSpace();
            } else {
                if (targetMultiHidden != nullptr) {
                    targetMultiHidden->CopyFrom(*hiddenStates);
                }
                // The vocabulary projection must own its input through the GEMV.
                // Only a multi-row prompt needs a separate buffer to select its last row.
                const bool selectLastRow = !allVerificationTokens && finalHyperNorm.dims[1] > 1;
                Data allRows;
                Data &finalHidden = selectLastRow ? allRows : lastHidden;
                HyperMixNormalized(
                    finalHyperNorm, languagePrefix + "hyper_connection_mixer.",
                    finalHidden, nullptr);
                finalHyperNorm.FreeSpace();
                DumpTensorIfRequested("final_hidden", finalHidden);
                if (selectLastRow) {
                    Split(finalHidden, 1, finalHidden.dims[1] - 1,
                          finalHidden.dims[1], lastHidden);
                }
            }

            if (dflash && dflash->IsDSpine2() && !requestState->mtpDisabled &&
                requestState->mtpState && requestState->mtpState->dflashSession)
                dflash->Capture(*requestState->mtpState->dflashSession, block_cnt, lastHidden);
            ProjectTargetLogits(lastHidden, logits, allVerificationTokens != nullptr);
            ToDataType(logits, DataType::FLOAT32);
        }
        if (f.fixedPrefill) return {};
        if (f.batchSampledToken) return {*f.batchSampledToken};
        if (f.verificationPrecomputed) {
            Q4Check(allVerificationTokens && !allVerificationTokens->empty(),
                            "Qwen4 batch verification produced no tokens.");
            return {allVerificationTokens->front()};
        }
        // Greedy TP selects a local maximum on every rank. Mask each shard
        // before that reduction so all ranks still get the same accepted prefix.
        if (generationConfig.thinking && threadTpOwner && threadTpOwner->vocabSize > 0 &&
            generationConfig.IsSimpleGreedy() && !generationConfig.output_logits && !Qwen4TensorDumpDirectory()) {
            const auto range = qwen4_tp::VocabRange(threadTpOwner->vocabSize,
                                                    threadTpOwner->devices.size(), threadTpRank);
            const int width = range.second - range.first;
            std::vector<int> ids;
            f.AppendThinkingIds(ids, width, range.first);
            if (!ids.empty()) {
                Qwen4CudaDeviceGuard guard(logits.dataDeviceIds);
                f.MaskPrefix(static_cast<float *>(logits.cudaData), width, f.ThinkingRows(), ids);
            }
        }
        int tpToken;
        if (threadTpOwner != nullptr && threadTpOwner->TrySampleLogits(
                threadTpRank, logits, generationConfig,
                qsaPreviousLength + inputIds.dims[1], tpToken,
                allVerificationTokens)) {
            if (asynchronousVerification) finishExperts();
            return {tpToken};
        }
        if (!allVerificationTokens) {
            ResetLogitsOfEOS(1, &logits, pastKeyValues, generationConfig);
        } else if (generationConfig.thinking || generationConfig.output_token_least > 0) {
            Qwen4CudaDeviceGuard guard(logits.dataDeviceIds);
            f.MaskVerificationLogits(static_cast<float *>(logits.cudaData), logits.dims.back());
        }
        DumpTensorIfRequested("logits", logits);

        if (generationConfig.output_logits && retLogits != nullptr &&
            !retLogits->empty() && (*retLogits)[0] != nullptr) {
            logits.ToDevice(DataDevice::CPU);
            (*retLogits)[0]->resize(logits.Count(0));
            std::memcpy((*retLogits)[0]->data(), logits.cpuData,
                        (size_t)logits.Count(0) * sizeof(float));
        }

        int token;
        if (allVerificationTokens != nullptr) {
            const int rows = inputIds.dims[1];
            Q4Check(
                rows > 1 && hostInputTokens != nullptr &&
                (int)hostInputTokens->size() == rows,
                "Qwen4-Exp MTP target verification input is incomplete.");
            if (!generationConfig.IsSimpleGreedy()) {
                Q4Check(
                    verificationAccepted != nullptr,
                    "Qwen4-Exp MTP rejection sampling has no acceptance output.");
                Q4Check(
                    logits.dataDevice == DataDevice::CUDA &&
                    logits.dataType == DataType::FLOAT32 &&
                    logits.cudaData != nullptr && !logits.multiDeviceData &&
                    !logits.dims.empty() && logits.dims.back() > 0 &&
                    logits.Count(0) ==
                        (uint64_t)rows * logits.dims.back(),
                    "Qwen4-Exp MTP rejection sampling requires full CUDA logits.");
                const int device = logits.dataDeviceIds.empty()
                    ? Q4CudaGetDevice() : logits.dataDeviceIds[0];
                Q4Check(
                    device >= 0,
                    "Qwen4-Exp MTP rejection sampling has no CUDA device.");
                Qwen4CudaDeviceGuard samplingDeviceGuard({device});
                Q4Check(requestState->mtpState != nullptr,
                    "Qwen4-Exp MTP verification has no proposal state.");
                MtpRuntimeState &proposal = *requestState->mtpState;
                if (dflash && proposal.dflashSession) {
                    if (verificationCapture) PrepareTargetCommitPlan(pastKeyValues, *verificationCapture);
                    finishExperts();
                    dflash->Verify(*proposal.dflashSession, logits, *hostInputTokens, generationConfig,
                                   *allVerificationTokens, *verificationAccepted);
                } else {
                    VerifyNativeMtpLogits({&f}, logits, [&] {
                        if (verificationCapture) PrepareTargetCommitPlan(pastKeyValues, *verificationCapture);
                        finishExperts();
                    });
                }
            } else {
                if (verificationAccepted != nullptr) {
                    verificationAccepted->clear();
                }
                bool sampledOnCuda = false;
                if (verificationCapture != nullptr && rows <= 8 &&
                    logits.dataDevice == DataDevice::CUDA &&
                    logits.dataType == DataType::FLOAT32 &&
                    logits.cudaData != nullptr && !logits.multiDeviceData &&
                    !logits.dims.empty() &&
                    logits.Count(0) ==
                        (uint64_t)rows * logits.dims.back()) {
                    const int device = logits.dataDeviceIds.empty()
                        ? Q4CudaGetDevice() : logits.dataDeviceIds[0];
                    Data &tokenIds = verificationCapture->greedyTokenIds;
                    Data &tokenValues = verificationCapture->greedyTokenValues;
                    if (device >= 0 &&
                        Qwen4PrepareDecodeGraphWorkspace(
                            tokenIds, DataType::INT32, {rows}, device) &&
                        Qwen4PrepareDecodeGraphWorkspace(
                            tokenValues, DataType::FLOAT32, {rows}, device) &&
                        Q4CudaGreedySamplingWithFloatOutput(
                            reinterpret_cast<float *>(logits.cudaData),
                            reinterpret_cast<int *>(tokenIds.cudaData),
                            reinterpret_cast<float *>(tokenValues.cudaData),
                            rows, logits.dims.back())) {
                        allVerificationTokens->resize(rows);
                        Q4CudaCopyFromDeviceToHost(
                            allVerificationTokens->data(), tokenIds.cudaData,
                            (size_t)rows * sizeof(int));
                        sampledOnCuda = true;
                    }
                }
                if (!sampledOnCuda) {
                    Data top;
                    TopK(logits, top, 1);
                    top.ToDevice(DataDevice::CPU);
                    const float *topValues =
                        reinterpret_cast<const float *>(top.cpuData);
                    allVerificationTokens->resize(rows);
                    for (int row = 0; row < rows; row++) {
                        (*allVerificationTokens)[row] =
                            (int)(topValues[(size_t)row * 2] + 1e-3f);
                    }
                }
            }
            token = allVerificationTokens->back();
        } else if (generationConfig.IsSimpleGreedy()) {
            Data top;
            TopK(logits, top, 1);
            top.ToDevice(DataDevice::CPU);
            token = (int)(reinterpret_cast<float *>(top.cpuData)[0] + 1e-3f);
        } else {
            const LastTokensUnit &unit = lastTokens.units.empty()
                ? LastTokensUnit() : lastTokens.units[0];
            token = LLMSampling(logits, 0, generationConfig, unit);
        }
        return {token};
    }

} // namespace q4core
