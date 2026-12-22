#pragma once
#include "utils/qwen4_forward_scope.h"
#include "models/qwen4_prefill_capture.h"
#include "qwen_dflash_runtime.h"
#include "qwen4_exp.h"
#include "utils/adaptive_draft.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_tp.h"
#include "models/qwen4_paged_cache.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/sampling_api.cuh"
#include "devices/cuda/cuda-graph-workspace.h"
#include "cuda-mtp.cuh"
#include "devices/cuda/cuda-sampling.h"
#include "devices/cuda/cuda-moe-policy.h"
#include "devices/cuda/cuda-moe-activation.h"
#include "devices/cuda/cuda-device-scope.h"
#include "devices/cuda/cuda-moe-prefill.h"
#include "multicuda.cuh"
#include "qwen4_exp_decode_scope.h"
#include "qwen4_exp_transfer.h"

bool Q4CudaQwen4MaskEosLogits(
    float *logits, int rows, int vocab, const int *eosIds, int count, uint32_t rowMask);

namespace q4core {
    // Per-call tensor state shared by the math blocks. Execution order lives
    // in the GPU/Hybrid forward and graph strategies; this workspace owns math state.
    struct Qwen4ExpModel::ForwardWorkspace {
        Qwen4ExpModel &model;
        ExecutionMode graphMode;
        Qwen4ResidentExperts residentExperts;
        int batch;
        const Data &inputIds;
        const Data &attentionMask;
        const Data &positionIds;
        std::vector<std::pair<Data, Data>> &pastKeyValues;
        const GenerationConfig &generationConfig;
        const LastTokensManager &lastTokens;
        std::vector<std::vector<float> *> *retLogits;
        Data *targetMultiHidden;
        std::vector<int> *allVerificationTokens;
        std::vector<unsigned char> *verificationAccepted;
        TargetVerificationCapture *verificationCapture;
        BatchedRequest *pendingMtpInput = nullptr;
        int MinOutputRows() const {
            const auto &cfg = generationConfig;
            if (cfg.output_token_least <= 0) return 0;
            const int64_t remaining = int64_t(cfg.output_token_least) + cfg.input_token_length - qsaPreviousLength - 1;
            return int(std::clamp<int64_t>(remaining, 0, inputIds.dims[1]));
        }

        int CandidateMaskSize(bool includeEos) const {
            const auto &cfg = generationConfig;
            const size_t eos = includeEos && MinOutputRows() > 0
                ? 1 + model.eos_token_ids.size() + cfg.stop_token_ids.size() : 0;
            return int(eos + (cfg.thinking ? cfg.thinking->blocked.size() : 0));
        }

        // The sparse sampler materializes the proposal before reading candidates.
        bool MaskedCandidate(int row, int id, int minRows) const {
            const auto &cfg = generationConfig;
            if (row < minRows && (id == model.eos_token_id || model.eos_token_ids.count(id) ||
                                  cfg.stop_token_ids.count(id))) return true;
            return cfg.thinking && cfg.thinking->Blocks(id) &&
                   (row == 0 || row < cfg.thinking->MaskedRows(hostInputTokens->data() + 1, row));
        }

        int ThinkingRows() const {
            if (!generationConfig.thinking) return 0;
            if (!allVerificationTokens) return 1;
            const int count = inputIds.dims[1] - 1;
            Q4Check(hostInputTokens && int(hostInputTokens->size()) == count + 1,
                            "Qwen4 missing verification tokens.");
            const int *draft = hostInputTokens->data() + 1;
            // Dense DFlash verification can still have placeholders on the host.
            if (requestState->activeDeviceProposalTokens && model.dflash &&
                requestState->mtpState && requestState->mtpState->dflashSession) {
                auto pv = model.dflash->PendingProposal(*requestState->mtpState->dflashSession);
                if (pv.pending) {
                    Q4Check(pv.hostTokens && pv.slots >= count, "Qwen4 missing DFlash prefix.");
                    if (pv.readyEvent) Q4CudaEventSynchronize(pv.readyEvent);
                    draft = pv.hostTokens;
                }
            }
            return generationConfig.thinking->MaskedRows(draft, count);
        }

        // The CUDA kernel takes up to 16 IDs and a 32-bit row mask per launch.
        static void MaskPrefix(float *logits, int width, int rows, const std::vector<int> &ids) {
            for (int r = 0; r < rows; r += 32) {
                const int n = std::min(rows - r, 32);
                for (int i = 0; i < int(ids.size()); i += 16) {
                    Q4Check(::Q4CudaQwen4MaskEosLogits(
                        logits + size_t(r) * width, n, width, ids.data() + i,
                        std::min(16, int(ids.size()) - i), UINT32_MAX >> (32 - n)),
                        "Qwen4 verification logit mask failed.");
                }
            }
        }

        std::vector<int> MinimumIds(int width, int offset) const {
            std::vector<int> ids;
            auto add = [&](int id) {
                if (id >= offset && id - offset < width) ids.push_back(id - offset);
            };
            add(model.eos_token_id);
            for (int id : model.eos_token_ids) add(id);
            for (int id : generationConfig.stop_token_ids) add(id);
            return ids;
        }

        void AppendThinkingIds(std::vector<int> &ids, int width, int offset) const {
            if (generationConfig.thinking) {
                for (int id : generationConfig.thinking->blocked)
                    if (id >= offset && id - offset < width) ids.push_back(id - offset);
            }
        }

        void MaskMinimumLogits(float *logits, int width, int offset = 0) const {
            const int rows = MinOutputRows();
            if (rows) MaskPrefix(logits, width, rows, MinimumIds(width, offset));
        }

        void MaskVerificationLogits(float *logits, int width) const {
            if (generationConfig.thinking)
                MaskPrefix(logits, width, ThinkingRows(), generationConfig.thinking->blocked);
            MaskMinimumLogits(logits, width);
        }

        Q4MtpProposalView ProposalView() const {
            const auto &q = *requestState->mtpState;
            return {static_cast<const float*>(q.proposalLogits.cudaData),
                    static_cast<const float*>(q.proposalLogsumexp.cudaData),
                    static_cast<const int*>(q.sampledTokenIds.cudaData)};
        }
        std::function<void()> samplingSubmitted;
        bool recordPrefixSnapshot;
        bool allowDecodeCudaGraph;
        bool decodeEquivalentGdn;
        const std::vector<int> *hostInputTokens;
        std::vector<int> ownedHostTokens;
        bool materializeCausalMaskOnGraphFallback;
        const Data *precomputedEmbedding;
        PrefillStageContext *prefill;
        int firstLayer = 0;
        int endLayer = 0;
        RequestState *requestState = nullptr;
        DiskEmbeddingRowReader::Ticket plePrefetch;
        std::unique_ptr<PrefillWorkspaceScope> prefillWorkspace;
        int prefetchLoanDevice = -1;
        Data pleGraphEmbedding;
        bool fixedPrefill = false;
        Data pleAsyncEmbedding;
        bool pleAsyncPending = false;
        int pleAsyncNextP1 = -1;
        int pleAsyncNextP2 = -1;
        std::vector<int> pleAsyncTokens;
        Data embedding;
        Data hiddenBuffers[2];
        Data *hiddenStates = nullptr;
        Data *nextHiddenStates = nullptr;
        Data carriedAttentionNorm;
        Data carriedAttentionProjection;
        // A tiled HC read may consume these two tensors in the next layer.
        // Keep their owning Data objects alive across the layer boundary.
        struct MlpBlock { Data injection, output; };
        std::optional<MlpBlock> mlpBlock;
        Data finalHyperNorm;
        bool hasCarriedAttentionNorm = false;
        bool hasCarriedAttentionProjection = false;
        bool hasFinalHyperNorm = false;
        bool hcSeqParallel = false;
        bool usedDecodeCudaGraph = false;
        bool logitsReady = false;
        bool packedEmbeddingReady = false;
        bool verificationPrecomputed = false;
        std::shared_ptr<void> *mtpVerifierSlot = nullptr;
        std::optional<int> batchSampledToken;
        Data logits;
        int qsaPreviousLength = 0;
        std::optional<Qwen4KvPrefetch> kvPrefetch;
        std::unique_ptr<Data> fallbackCausalMask;
        const Data *effectiveAttentionMask = nullptr;
        bool qsaDeviceCompatibleMask = false;
        int decodeReserveTokens = 0;
        std::map<int, Data> cudaPositionIds;
        struct LayerWorkspace {
            // Preserve the original stack declaration/destruction order. The
            // CUDA temporary allocator reuses these buffers across layers.
            Data attentionNorm, attentionInput, attentionInjection, attentionOutput;
            Data mlpNorm, mlpProjection;
            Data mlpInput, mlpHalfInput;
            // Match default-initialized stack Data objects: optional::emplace
            // must not zero the whole aggregate before each Data constructor.
            LayerWorkspace() {}
        };
        std::optional<LayerWorkspace> layerData;
        Qwen4MtpGdnModeGuard mtpGdnMode;
        Qwen4ForwardScope qwenDispatch;
        std::optional<qwen4::HyperShardScope> hyperShard;
        // Scalar warmup must use the same weight layout as batched verification.
        qwen4::DirectVerifyWeights directWeights{graphMode == ExecutionMode::Hybrid &&
            model.dflash && model.threadTpRank < 0 && !model.threadTpState && model.deviceMap.size() == 1};
        std::optional<HybridExecutionScope> hybridStep;
        int previousLinearExactBatchThreshold = Q4CudaGetLinearExactBatchThreshold();
        ForwardWorkspace(Qwen4ExpModel &model, ExecutionMode graphMode,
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
            : model(model), graphMode(graphMode), batch(batch), inputIds(inputIds), attentionMask(attentionMask), positionIds(positionIds), pastKeyValues(pastKeyValues), generationConfig(generationConfig), lastTokens(lastTokens), retLogits(retLogits), targetMultiHidden(targetMultiHidden), allVerificationTokens(allVerificationTokens), verificationAccepted(verificationAccepted), verificationCapture(verificationCapture), recordPrefixSnapshot(recordPrefixSnapshot), allowDecodeCudaGraph(allowDecodeCudaGraph), decodeEquivalentGdn(decodeEquivalentGdn), hostInputTokens(hostInputTokens), materializeCausalMaskOnGraphFallback(materializeCausalMaskOnGraphFallback), precomputedEmbedding(precomputedEmbedding), prefill(prefill), mtpGdnMode(decodeEquivalentGdn) {}
        void EnsureFallbackCausalMask() {
            if (!materializeCausalMaskOnGraphFallback ||
                !effectiveAttentionMask->dims.empty()) {
                return;
            }
            fallbackCausalMask = std::make_unique<Data>(
                Qwen4BuildCausalMask(
                    qsaPreviousLength, inputIds.dims[1]));
            effectiveAttentionMask = fallbackCausalMask.get();
        }
        const Data &PositionsFor(const Data &reference) {
            if (reference.dataDevice == DataDevice::CUDA) {
                const int device = reference.dataDeviceIds.empty()
                    ? Q4CudaGetDevice()
                    : reference.dataDeviceIds[0];
                if (positionIds.dataDevice == DataDevice::CUDA &&
                    positionIds.dataType == DataType::FLOAT32 &&
                    (positionIds.dataDeviceIds.empty() ||
                     positionIds.dataDeviceIds[0] == device)) {
                    return positionIds;
                }
                Data &cached = cudaPositionIds[device];
                if (cached.dims.empty()) {
                    ToDataType(positionIds, cached,
                               DataType::FLOAT32);
                    if (cached.dataDevice == DataDevice::CPU && cached.cpuData && cached.GetBytes() > 0) {
                        const auto bytes = cached.GetBytes();
                        std::vector<uint8_t> hostCopy(cached.cpuData, cached.cpuData + bytes);
                        cached.FreeSpace();
                        cached.dataDevice = DataDevice::CUDA;
                        cached.dataDeviceIds = {device};
                        cached.Allocate(false);
                        CudaDeviceScope guard({device});
                        if (Q4CudaGraphIsCapturingFast() ||
                            !Q4CudaUploadHostSnapshot(cached.cudaData, hostCopy.data(), bytes)) {
                            Q4CudaCopyFromHostToDevice(cached.cudaData, hostCopy.data(), bytes);
                        }
                    } else {
                        cached.ToDevice(
                            DataDevice::CUDA,
                            std::vector<int>({device}));
                    }
                }
                return cached;
            }
            return positionIds;
        }

        Data *ProjectionStorage(const std::string &prefix, Data &storage) {
            if (!verificationCapture && qwen4::UseHyperProjectionStorage(*hiddenStates,
                    model.weight[prefix + "input_mix_weight_down.weight"],
                    model.weight[prefix + "block_inject_weight.weight"], inputIds.dims[1])) {
                return &storage;
            }
            return nullptr;
        }

        void AdvanceHyperResidual(const Data &block, const Data &injection, Data &weight,
                                  Data &normalized, Data *projection = nullptr) {
            if (projection && !qwen4MtpDecodeEquivalentTarget) {
                // Each CTA reads and updates its own residual row. Only consume
                // local workspace storage; a pipeline or verifier may retain its input.
                const bool consume = !verificationCapture && !targetMultiHidden &&
                    (hiddenStates == &hiddenBuffers[0] || hiddenStates == &hiddenBuffers[1]) &&
                    !hiddenStates->isFake && !hiddenStates->cudaDataBorrowed;
                Data &dest = consume ? *hiddenStates : *nextHiddenStates;
                if (qwen4::TryFactoredNorm(*hiddenStates, block, injection, weight, model.hcCount,
                                           model.rms_norm_eps, dest, normalized, *projection)) {
                    if (!consume) std::swap(hiddenStates, nextHiddenStates);
                    return;
                }
            }
            model.HyperCombineRMSNorm(*hiddenStates, block, injection, weight, *nextHiddenStates, normalized, projection);
            std::swap(hiddenStates, nextHiddenStates);
        }

        bool PeerHyperTile() const {
            if (!hcSeqParallel || !model.threadTpOwner || !model.threadTpOwner->peerHyperPrefill ||
                !hiddenStates || hiddenStates->dims.size() != 3 || inputIds.dims.size() < 2) return false;
            const int n = inputIds.dims[1];
            return n >= 1024 && n <= 2 * (qwen4::HyperPrefillTileRows + 32) &&
                hiddenStates->dims.back() == 8192;
        }

        // A deferred FP16 projection still has all rows. If the consumer
        // declines peer fusion, reduce it before invoking any local path.
        void FinishScatter(Data &block) {
            if (hcSeqParallel && block.dims.size() == 3 && block.dims[1] == inputIds.dims[1]) {
                Q4Check(model.ThreadTpReduceScatterRows(block),
                                "Qwen4 TP deferred row reduce-scatter failed.");
            }
        }

        bool TryTiledFactoredHyperRead(const Data &block, const Data &prevInjection,
                                       const std::string &prefix, Data &mixedOut,
                                       Data &injectionOut, DataType mixedType,
                                       Data &fullMix, bool &gathered,
                                       bool preserveFp8Float = true, Data *mixedHalfOut = nullptr) {
            const int tileRowsCfg = qwen4::HyperPrefillTileRows;
            if (qwen4MtpDecodeEquivalentTarget ||
                verificationCapture != nullptr || (targetMultiHidden && !hcSeqParallel) ||
                !hiddenStates || hiddenStates->dataDevice != DataDevice::CUDA ||
                hiddenStates->dataType != DataType::FLOAT32 ||
                hiddenStates->dims.size() != 3 || hiddenStates->dims[0] != 1) {
                return false;
            }
            const int rows = hiddenStates->dims[1];
            const int fullWidth = hiddenStates->dims[2];
            const bool fusedHc = qwen4::CanFuseHyperPrefill(*hiddenStates, model.hcCount);
            if (rows < (hcSeqParallel ? 64 : (fusedHc ? 128 : tileRowsCfg * 2)) || model.hcCount != 4 || (fullWidth % 16) != 0) {
                return false;
            }
            const int width = fullWidth / model.hcCount;
            const int fullRows = inputIds.dims[1];
            const bool deferred = hcSeqParallel && block.dims.size() == 3 && block.dims[1] == fullRows;
            if (deferred && (block.dataType != FLOAT16 || prevInjection.dataType != FLOAT32)) return false;
            if (block.dataDevice != DataDevice::CUDA || prevInjection.dataDevice != DataDevice::CUDA ||
                block.Count(0) != size_t(deferred ? fullRows : rows) * width ||
                prevInjection.Count(0) != size_t(rows) * model.hcCount ||
                hiddenStates->dataDeviceIds.size() != 1) {
                return false;
            }
            const int device = hiddenStates->dataDeviceIds.front();
            if (device != Q4CudaGetDevice()) return false;
            Data &normWeight = model.weight[prefix + "hc_norm.weight"];
            if (normWeight.dataDevice != DataDevice::CUDA || normWeight.dataType != DataType::FLOAT32) return false;
            Data &rawDown = model.weight[prefix + "input_mix_weight_down.weight"];
            Data &rawUp = model.weight[prefix + "input_mix_weight_up.weight"];
            Data &rawInject = model.weight[prefix + "block_inject_weight.weight"];
            const bool consume = (hiddenStates == &hiddenBuffers[0] || hiddenStates == &hiddenBuffers[1]) &&
                !hiddenStates->isFake && !hiddenStates->cudaDataBorrowed;
            Data &dest = consume ? *hiddenStates : *nextHiddenStates;
            auto prepFull = [&](Data &d, DataType dt, const std::vector<int> &dims) {
                if (d.dataDevice != DataDevice::CUDA || d.dataType != dt || d.dims != dims ||
                    !d.cudaData || d.dataDeviceIds != std::vector<int>{device} ||
                    d.expansionBytes < size_t(dims[0]) * dims[1] * dims[2] * (dt == DataType::FLOAT32 ? 4 : 2)) {
                    d.FreeSpace();
                    d.dataType = dt;
                    d.UpdateUnitSize();
                    d.Resize(dims);
                    d.ToDevice(DataDevice::CUDA, {device}, false);
                    d.Allocate(false);
                }
            };
            if (!deferred && fullWidth == 8192 &&
                rawDown.dataDevice == DataDevice::CUDA && rawDown.dataType == DataType::BFLOAT16 &&
                rawUp.dataDevice == DataDevice::CUDA && rawUp.dataType == DataType::BFLOAT16 &&
                rawInject.dataDevice == DataDevice::CUDA && rawInject.dataType == DataType::BFLOAT16 &&
                (mixedType == DataType::BFLOAT16 || mixedType == DataType::FLOAT32)) {
                if (!consume) prepFull(dest, DataType::FLOAT32, hiddenStates->dims);
                prepFull(mixedOut, mixedType, {1, rows, width});
                prepFull(injectionOut, DataType::FLOAT32, {1, rows, model.hcCount});
                if (mixedHalfOut) mixedHalfOut->FreeSpace();
                if (Q4CudaQwen4HyperReadBf16(*hiddenStates, &block, &prevInjection, normWeight,
                        rawDown, rawUp, &rawInject, &dest, mixedOut, &injectionOut,
                        model.hcCount, model.rms_norm_eps)) {
                    if (!consume) std::swap(hiddenStates, nextHiddenStates);
                    return true;
                }
            }
            Data downScratch, injectScratch, upScratch;
            auto *inject = qwen4::HyperPrefillWeight(model.weight[prefix + "block_inject_weight.weight"], injectScratch, device);
            if (!inject) return false;
            if (!consume) prepFull(dest, DataType::FLOAT32, hiddenStates->dims);
            const DataType effectiveMixType = (fusedHc && !preserveFp8Float)
                ? mixedType : qwen4::HyperPrefillMixType(*inject, mixedType);
            const bool direct = PeerHyperTile() && effectiveMixType == FLOAT16 && mixedType == FLOAT16;
            if (deferred && !direct) return false;
            if (!direct) prepFull(mixedOut, effectiveMixType, {1, rows, width});
            const bool wantDualHalf = (mixedHalfOut != nullptr && effectiveMixType == DataType::FLOAT32 &&
                                       inject->dataType == DataType::FP8_E4M3 && fusedHc);
            if (wantDualHalf) prepFull(*mixedHalfOut, DataType::FLOAT16, {1, rows, width});
            else if (mixedHalfOut) mixedHalfOut->FreeSpace();
            prepFull(injectionOut, DataType::FLOAT32, {1, rows, model.hcCount});

            auto makeRowView = [&](Data &v, const Data &src, int firstRow, int cnt, int cols) {
                const size_t elemBytes = (src.dataType == DataType::FLOAT32) ? 4 : 2;
                v.isFake = false;
                v.cudaDataBorrowed = true;
                v.multiDeviceData = false;
                v.dataDevice = DataDevice::CUDA;
                v.dataDeviceIds = {device};
                v.dataType = src.dataType;
                v.UpdateUnitSize();
                v.dims = {1, cnt, cols};
                v.strides = {size_t(cnt) * cols, size_t(cols), 1};
                v.expansionDims = v.dims;
                v.expansionSize = size_t(cnt) * cols;
                v.expansionBytes = v.expansionSize * elemBytes;
                v.cudaData = static_cast<uint8_t *>(src.cudaData) + size_t(firstRow) * cols * elemBytes;
            };

            Data tileScales, tileProj;
            // One batch amortizes the low-rank GEMM and per-token conversions. The backend
            // declines before updating the residual if its full-size scratch cannot be reserved.
            if (!direct && qwen4::TryPackedHyperPrefill(*hiddenStates, block, prevInjection, model.rms_norm_eps, dest, tileScales,
                                   normWeight, model.weight[prefix + "input_mix_weight_down.weight"],
                                   model.weight[prefix + "input_mix_weight_up.weight"], *inject, mixedOut, injectionOut)) {
                if (!consume) std::swap(hiddenStates, nextHiddenStates);
                return true;
            }
            auto *down = qwen4::HyperPrefillWeight(model.weight[prefix + "input_mix_weight_down.weight"], downScratch, device);
            auto *up = qwen4::HyperPrefillWeight(model.weight[prefix + "input_mix_weight_up.weight"], upScratch, device);
            // The generic mix writes FP32. It must not inherit an FP16
            // allocation with an equal element count from a declined fusion.
            if (!down || !up) {
                mixedOut.FreeSpace();
                if (wantDualHalf) mixedHalfOut->FreeSpace();
                return false;
            }
            if (!direct && fusedHc && qwen4::TryFusedHyperPrefill(*hiddenStates, &block, &prevInjection,
                    normWeight, *down, *up, inject, model.hcCount, model.rms_norm_eps,
                    dest, mixedOut, &injectionOut, wantDualHalf ? mixedHalfOut : nullptr)) {
                if (!consume) std::swap(hiddenStates, nextHiddenStates);
                return true;
            }
            if (wantDualHalf) mixedHalfOut->FreeSpace();
            // The tiled fallback updates the residual in place before projecting it.
            if (down->dataType != FLOAT16 || up->dataType != FLOAT16 || inject->dataType != FLOAT16) {
                if (effectiveMixType != DataType::FLOAT32) mixedOut.FreeSpace();
                return false;
            }
            // Each rank writes its own rows to both destinations in the HC
            // epilogue. Both ranks must agree on one tile using the global
            // row count, including when the split is uneven.
            if (direct) {
                prepFull(fullMix, FLOAT16, {1, fullRows, width});
                const int first = ThreadTpState::RowStart(fullRows, 2, model.threadTpRank);
                auto produce = [&](void *peer, const void *peerBlock) {
                    Data out, local;
                    makeRowView(out, fullMix, first, rows, width);
                    if (deferred) makeRowView(local, block, first, rows, width);
                    Q4Check(qwen4::TryFactoredNorm(*hiddenStates, deferred ? local : block,
                        prevInjection, normWeight, model.hcCount, model.rms_norm_eps,
                        dest, tileScales, tileProj, peerBlock) &&
                        qwen4::TryFactoredHyperMix(dest, tileProj, tileScales, normWeight,
                        *down, *inject, *up, model.hcCount, out, injectionOut, mixedType, peer),
                        "Qwen4 TP peer HC projection failed.");
                };
                if (Q4TryTP2DirectP2PWrite(fullMix.cudaData, size_t(first) * width * 2, device,
                                                deferred ? block.cudaData : nullptr, std::ref(produce))) {
                    gathered = true;
                    if (!consume) std::swap(hiddenStates, nextHiddenStates);
                    return true;
                }
                if (deferred) return false;
                prepFull(mixedOut, effectiveMixType, {1, rows, width});
            }
            for (int first = 0; first < rows; ) {
                const int rem = rows - first;
                const int cnt = (rem <= tileRowsCfg + 32) ? rem : tileRowsCfg;
                Data inV, blkV, prevInjV, dstV, mixV, injV;
                makeRowView(inV, *hiddenStates, first, cnt, fullWidth);
                makeRowView(blkV, block, first, cnt, width);
                makeRowView(prevInjV, prevInjection, first, cnt, model.hcCount);
                makeRowView(dstV, dest, first, cnt, fullWidth);
                makeRowView(mixV, mixedOut, first, cnt, width);
                makeRowView(injV, injectionOut, first, cnt, model.hcCount);
                if (qwen4::TryPackedHyperPrefill(inV, blkV, prevInjV, model.rms_norm_eps, dstV, tileScales, normWeight,
                                       model.weight[prefix + "input_mix_weight_down.weight"],
                                       model.weight[prefix + "input_mix_weight_up.weight"], *inject, mixV, injV)) {
                    first += cnt;
                    continue;
                }
                if (!qwen4::TryFactoredNorm(inV, blkV, prevInjV, normWeight, model.hcCount,
                                            model.rms_norm_eps, dstV, tileScales, tileProj) ||
                    !qwen4::TryFactoredHyperMix(dstV, tileProj, tileScales, normWeight,
                                                *down, *inject, *up, model.hcCount,
                                                mixV, injV, mixedType)) {
                    Q4Check(first == 0, "Qwen tiled prefill HC failed mid-sequence.");
                    mixedOut.FreeSpace();
                    return false;
                }
                first += cnt;
            }
            if (!consume) std::swap(hiddenStates, nextHiddenStates);
            return true;
        }

        ~ForwardWorkspace() {
            if (pleAsyncPending && model.pinnedPleCtx) {
                Q4CudaQwen4SyncPinnedPleAsync(model.pinnedPleCtx);
                pleAsyncPending = false;
            }
            Q4CudaSetLinearExactBatchThreshold(previousLinearExactBatchThreshold);
        }
    };
} // namespace q4core
