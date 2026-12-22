#pragma once
// Private to the batch, verification and graph capture implementations.
// A request keeps the same state and deferred work across these units.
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
#include "utils/qwen4_forward_scope.h"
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
#include "qwen4_exp_staging.h"
#include "qwen4_exp_draft_graph.h"
#include "qwen4_exp_transfer.h"

#include "utils/recurrent_prefix_cache.h"
#include "qwen4_exp_slot.h"
#include "qwen4_exp_workspace.h"
#include "qwen4_exp_helpers.h"
#include "qwen4_exp_graph_policy.h"

namespace q4core {
// Graph storage belongs to persistent serving slots or caller-owned requests.
// The stage cache retains bounded shape/slot combinations across Forward calls.
// Slot release invalidates compositions before captured storage is destroyed.
struct Qwen4ExpModel::BatchGraph {
    // TP with a shared host table has a collective expert dispatcher, not
    // an independent native expert graph per rank. Keep that boundary eager.
    static bool HostTpVerify(const Qwen4ExpModel &m, int rows = 1) {
        const auto *tp = m.threadTpOwner ? m.threadTpOwner : m.threadTpState.get();
        return rows > 0 && rows <= FASTQ4_CUDA_MOE_FP8_EP_MAX_ROWS && tp && tp->hasDFlash &&
            tp->hybrid.expertParallel && !tp->hybrid.hybridEp &&
            !m.kvMemConfig.enabled && m.dataType == FLOAT16 && GraphPolicy::HybridGraphEnabled() &&
            int(m.weights.size()) >= m.block_cnt &&
            std::all_of(tp->hybrid.hostMoeLayers.begin(), tp->hybrid.hostMoeLayers.end(), [](bool v) { return v; }) &&
            std::all_of(m.weights.begin(), m.weights.begin() + m.block_cnt, Q4CudaMoePackedFp8Candidate);
    }
    bool hostTpVerify = false;
    // Only the dense backbone is resident. Keep the native expert graphs
    // between dense segments so the host dispatcher still owns each route.
    static bool LocalHybridTarget(const Qwen4ExpModel &m) {
        if (!m.dflash) return m.UsesNativeMtpServingGraphs() && GraphPolicy::HybridMtp(m);
        if (!GraphPolicy::LocalHybridGraphEnabled(m) || m.autoWarmupRunning.load() ||
            !m.MoeCudaCacheRequested() || m.targetMoePlans.size() != size_t(m.block_cnt))
            return false;
        return std::all_of(m.targetMoePlans.begin(), m.targetMoePlans.end(), [](const auto &p) {
            return p.backend == ExecutionMode::Hybrid && p.weights && Qwen4HasNvfp4Experts(*p.weights);
        });
    }
    // Per-rank target batches execute serially. Verification records have
    // additional asynchronous readers; DFlash features remain graph-owned.
    struct Records { Data conv, alpha, beta, rawKeys, updates; };
    struct PinnedBuffer {
        void *pinnedHost = nullptr;
        size_t pinnedBytes = 0;
        PinnedBuffer() = default;
        PinnedBuffer(const PinnedBuffer &) = delete;
        PinnedBuffer &operator=(const PinnedBuffer &) = delete;
        ~PinnedBuffer() { if (pinnedHost) fastq4::memory::unstage(pinnedHost); }
        void *EnsurePinnedHost(size_t bytes) {
            if (bytes > pinnedBytes) {
                if (Q4CudaGraphIsCapturingFast()) return nullptr;
                if (pinnedHost) fastq4::memory::unstage(pinnedHost);
                pinnedHost = fastq4::memory::stage(bytes);
                pinnedBytes = pinnedHost ? bytes : 0;
            }
            return pinnedHost;
        }
    };
    struct SamplerWorkspace : PinnedBuffer {
        Data scratch, candidates;
        int reservedRows = 0;
    };
    struct TargetWorkspace {
        Data logits, hidden, afterAttention, residual, input, injection, readInjection;
        Data readInput, finalRead;
        // Paged indices use a common slab (null owner). Direct KVMem
        // indices can have a different capacity for every active request.
        std::map<const RequestState *, std::map<int, Data>> scores;
        Data selected, pleHistoryIn, pleHistoryOut, pleEmbeddings;
        SamplerWorkspace sampler;
        const BatchGraph *pleHistoryOwner = nullptr;
        std::map<int, Records> records;
        std::vector<std::weak_ptr<Qwen4RuntimeTensorTransfer>> readers;
        void WaitForRecords(int device) {
            for (auto &reader : readers) {
                if (auto transfer = reader.lock()) {
                    const auto it = transfer->devices.find(device);
                    if (it != transfer->devices.end()) {
                        it->second->RecordLaunchedUpdates();
                        Q4CudaCurrentThreadStreamWaitEvent(it->second->done);
                    }
                }
            }
            readers.clear();
        }

        static bool Bind(Data &view, Data &owner, DataType dtype, int device,
                         int maxRows, int start, std::initializer_list<int> shape) {
            // [rows, width], [1, rows, width] or [1, rows, heads, width] for GDN.
            const int *dims = shape.begin();
            if (shape.size() < 2 || shape.size() > 4 || (shape.size() > 2 && dims[0] != 1)) return false;
            const int rows = dims[shape.size() == 2 ? 0 : 1];
            const int64_t elements = int64_t(dims[shape.size() - 1]) * (shape.size() == 4 ? dims[2] : 1);
            if (elements <= 0 || elements > INT_MAX) return false;
            const int width = int(elements);
            if (rows <= 0 || start < 0 || rows > maxRows - start) return false;
            if (!owner.cudaData && !qwen4::PrepareOutput(owner, dtype, {maxRows, width}, device)) return false;
            // Never grow or move storage referenced by an existing graph.
            if (owner.dims[0] != maxRows || owner.dims[1] != width || owner.dataType != dtype) return false;
            auto *ptr = static_cast<uint8_t *>(owner.cudaData) + size_t(start) * width * owner.unitSize;
            if (view.cudaDataBorrowed && view.cudaData == ptr && view.dataType == dtype &&
                std::equal(shape.begin(), shape.end(), view.dims.begin(), view.dims.end())) return true;
            view.FreeSpace();
            Qwen4BorrowCudaStorage(view, owner);
            view.cudaData = ptr;
            view.Resize(shape);
            view.expansionSize = view.Count(0);
            view.expansionBytes = view.GetBytes();
            return true;
        }
    };
    std::shared_ptr<TargetWorkspace> targetWorkspace;
    struct Request {
        DecodeCudaGraphState attention;
        Data ple;
        Data pleConvHistoryIn, pleConvHistoryOut;
        PinnedInputStaging posUpload;
        int previous = 0, rows = 0, validRows = 0, width = 0;
        const RequestState *pleSyncedState = nullptr;
        const void *pleSyncedTensor = nullptr;
        size_t pleSyncedTokenCount = 0;
        int pleSyncedPrev1 = -2, pleSyncedPrev2 = -2;
    };
    struct Layer {
        Data input, injection, output, afterAttention, residual, readInput, readInjection, pagedQsaMeta;
        Data dflashBoundaryInput;
        // Verification records survive target execution. One slab per output and
        // layer keeps lane addresses stable without separate allocations per lane.
        Records records;
        MoEPrepared moe;
        bool stagingUnavailable = false;
    };
    int device = -1, firstLayer = 0, endLayer = 0;
    std::vector<uint64_t> signature;
    std::vector<std::unique_ptr<Request>> requests;
    std::map<int, Layer> layers;
    // A whole indirect target graph consumes these before the following
    // layer. Keep readInput (DFlash features) and recurrent state per layer.
    Layer serialLayer;
    Layer &LayerScratch(int layer) { return reuseLayerScratch ? serialLayer : layers[layer]; }
    Data hidden, logits, finalHidden, embeddings, pleEmbeddings;
    SamplerWorkspace sampler;
    // TP top-k is submitted after graph execution. Candidate readback finishes
    // before the next batch, so its scratch and output may span all shapes.
    SamplerWorkspace &Sampling() { return targetWorkspace ? targetWorkspace->sampler : sampler; }
    PinnedInputStaging pleUpload, decodeUpload, tokenUpload, pleHistoryUpload;
    bool usePinnedPle = false;
    bool capturedPinnedPle = false;
    bool usePackedDiskPle = false;
    bool capturedPackedDiskPle = false;
    bool indirectVerify = false;
    Data fusedPleInput, fusedPleNorm;
    bool pleHistoryInPlace = false;
    bool indirectSpecIsDecode = false;
    size_t indirectSpecCount = 0;
    PinnedInputStaging indirectSpecUpload;
    std::vector<size_t> convSpecOffsets, gdnSpecOffsets, qsaPackOffsets;
    std::vector<int> qsaMaxCaps;
    std::vector<int> cachedQsaCacheLayouts, cachedQsaMaxPageLens;
    std::vector<uint8_t> cachedQsaAllowTC;
    std::vector<uint64_t> indirectSpecFingerprint, indirectSpecScratchFp;
    size_t indirectSpecTotalBytes = 0;
    size_t gdnSpecBaseOffset = 0, gdnSpecTotalBytes = 0;
    std::vector<uint64_t> indirectSpecCacheKey, indirectSpecTmpKey, indirectSpecQsaSig;
    std::vector<uint64_t> indirectGdnCacheKey, indirectGdnTmpKey;
    std::vector<int> indirectSpecQsaCaps;
    bool indirectSpecValid = false;
    bool inGraphTopKValid = false;
    bool inGraphTopKBounded = false;
    int inGraphTopKCertK = 0;
    bool inGraphTopKEventValid = false;
    void *inGraphTopKReadyEvent = nullptr;
    float inGraphTopKInv = 0.0f;
    int inGraphTopKRows = 0;
    int inGraphTopKWidth = 0;
    const void *ConvSpecDevice(int layer) const {
        if (!indirectVerify || layer < 0 || layer >= int(convSpecOffsets.size()) ||
            convSpecOffsets[layer] == SIZE_MAX || !indirectSpecUpload.storage.cudaData) return nullptr;
        return static_cast<const uint8_t *>(indirectSpecUpload.storage.cudaData) + convSpecOffsets[layer];
    }
    const void *GdnSpecDevice(int layer) const {
        if (!indirectVerify || layer < 0 || layer >= int(gdnSpecOffsets.size()) ||
            gdnSpecOffsets[layer] == SIZE_MAX || !indirectSpecUpload.storage.cudaData) return nullptr;
        return static_cast<const uint8_t *>(indirectSpecUpload.storage.cudaData) + gdnSpecOffsets[layer];
    }
    const void *QsaPackDevice(int layer) const {
        if (!indirectVerify || layer < 0 || layer >= int(qsaPackOffsets.size()) ||
            qsaPackOffsets[layer] == SIZE_MAX || !indirectSpecUpload.storage.cudaData) return nullptr;
        return static_cast<const uint8_t *>(indirectSpecUpload.storage.cudaData) + qsaPackOffsets[layer];
    }
    int QsaMaxCap(int layer) const {
        return (indirectVerify && layer >= 0 && layer < int(qsaMaxCaps.size())) ? qsaMaxCaps[layer] : 0;
    }
    Data dflashPreComb, dflashPreProj, dflashPreProjBf16, dflashPreCtx, dflashPreHalf, dflashPreAllKvFp16, dflashPreAllKv;
    int dflashPreRows = 0;
    bool dflashPreValid = false;
    static constexpr int packetWords = 1 + Q4Qwen4PagedDecodeMeta::words;
    std::vector<int32_t> stagedNextInputs;

    static void FillDecodeMeta(int32_t *meta, bool paged, int previous, int rows, int budget, int ratio) {
        if (paged) {
            const auto params = Q4Qwen4PagedDecodeMeta::ForToken(previous, budget, ratio);
            std::memcpy(meta, &params, sizeof(params));
        } else {
            meta[0] = previous;
            meta[1] = rows;
        }
    }

    void StageNextInputs(const std::vector<ForwardState*> &frames, int budget, int ratio) {
        if (decodeUpload.device < 0) return;
        stagedNextInputs.assign(requests.size()*packetWords, 0);
        for (size_t i = 0; i < frames.size(); ++i) {
            const auto &position = frames[i]->work->positionIds;
            if (position.dataDevice != CPU || !position.cpuData || position.multiDeviceData) {
                stagedNextInputs.clear();
                return;
            }
            const auto &a = *requests[i];
            const float nextPosition = *reinterpret_cast<const float*>(position.cpuData) + 1.f;
            auto *packet = stagedNextInputs.data() + i*packetWords;
            std::memcpy(packet, &nextPosition, sizeof(nextPosition));
            FillDecodeMeta(packet+1, a.attention.decodeMeta.Count(0) == Q4Qwen4PagedDecodeMeta::words,
                           a.previous+1, 1, budget, ratio);
        }
        // Same stream as the graph and its host-mirror transfers. Only scratch
        // is updated: EOS, cancellation or another batch commits no extra KV.
        decodeUpload.Upload(decodeUpload.storage, stagedNextInputs.data(), stagedNextInputs.size()*sizeof(int32_t));
    }
    // The graph owns the preview, never the request. A later wave with
    // different tokens or a rolled-back history just fills pleEmbeddings anew.
    PinnedInputStaging rawPle;
    std::vector<std::array<int,3>> nextPleKeys;

    static std::array<int,3> PleKey(const RequestState &state, int token, int eos) {
        return {token, state.previousToken1 < 0 ? eos : state.previousToken1,
                       state.previousToken2 < 0 ? eos : state.previousToken2};
    }

    void StageSampledPLE(Qwen4ExpModel &model, const std::vector<ForwardState*> &frames) {
        if (model.threadTpRank != 0 || !complete || !pleEmbeddings.cudaData ||
            frames.empty() || !frames.front()->work->batchSampledToken ||
            int64_t(model.ngramHeads)*model.ngramHeadDim != model.pleEmbedDim) return;
        std::vector<std::array<int,3>> keys;
        keys.reserve(frames.size());
        for (const auto *frame : frames) {
            const auto &f = *frame->work;
            if (!f.batchSampledToken || *f.batchSampledToken < 0) return;
            keys.push_back(PleKey(*f.requestState, *f.batchSampledToken, model.eosToken));
        }
        if (!model.StagePackedPLE(keys, rawPle, pleEmbeddings, pleEmbeddings.dims, device)) return;
        nextPleKeys.swap(keys);
    }

    bool ConsumeSampledPLE(const std::vector<ForwardState*> &frames, int eos) {
        std::vector<std::array<int,3>> keys;
        keys.swap(nextPleKeys);
        if (keys.size() != frames.size()) return false;
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto &f = *frames[i]->work;
            if (keys[i] != PleKey(*f.requestState, f.hostInputTokens->front(), eos)) return false;
        }
        CommitPleHistory(frames, keys, eos);
        return true;
    }

    bool PrepareCurrentPle(Qwen4ExpModel &model, const std::vector<ForwardState*> &frames) {
        std::vector<std::array<int,3>> keys;
        for (const auto *frame : frames) {
            const auto &f = *frame->work;
            keys.push_back(PleKey(*f.requestState, f.hostInputTokens->front(), model.eosToken));
        }
        if (!model.StagePackedPLE(keys, rawPle, pleEmbeddings,
                {1, int(keys.size()), model.pleEmbedDim}, device)) return false;
        CommitPleHistory(frames, keys, model.eosToken);
        return true;
    }

    static void CommitPleHistory(const std::vector<ForwardState*> &frames,
            std::vector<std::array<int,3>> &keys, int eos) {
        for (size_t i = 0; i < keys.size(); ++i) {
            auto &s = *frames[i]->work->requestState;
            s.processedTokens.push_back(keys[i][0]);
            AdvancePLEHistory(keys[i][0], eos, keys[i][1], keys[i][2]);
            s.previousToken1 = keys[i][1];
            s.previousToken2 = keys[i][2];
        }
    }
    struct DecodeEmbedding;
    static bool CanUseCandidates(const ForwardWorkspace &f);
    void PrepareCandidates(const std::vector<ForwardState*> &frames, int vocab);
    void CollectCandidates();
    void SampleCandidates(const std::vector<ForwardState*> &frames);
    bool reuseLayerScratch = false;
    MtpDraftCudaGraphState recorder;
    std::unique_ptr<HostNVFP4Graph> staged;
    HybridMoeGraph complete;
    void *residentExec = nullptr; // Borrowed from recorder until Reset().
    void *residentExecPart1 = nullptr; // Optional post-PLE segment for overlapped disk PLE.
    bool CanReplay() const { return residentExec || complete; }
    bool HasSplitPleGraph() const { return residentExec != nullptr && residentExecPart1 != nullptr; }
    bool Replay() {
        if (staged) staged->WakeForReplay();
        return residentExec ? Q4CudaGraphLaunch(residentExec) : complete.Launch();
    }
    // Candidate scores are optional. Incompatible requests sample the full
    // logits without changing captured addresses or the graph signature.
    std::vector<float> candidateInvTemperatures;
    std::vector<const void*> children;
    std::vector<void*> handles;
    using TransferRef = std::weak_ptr<Qwen4RuntimeTensorTransfer>;
    std::set<TransferRef, std::owner_less<TransferRef>> activeTransfers;
    bool ready = true, changed = false;
    int minWarmups = 1;
    uint64_t dpGeneration = 0;
    Qwen4ExpModel *tpModel = nullptr;
    void *draftReady = nullptr;
    ~BatchGraph() { Reset(); }
    void Reset() {
        if (targetWorkspace && targetWorkspace->pleHistoryOwner == this)
            targetWorkspace->pleHistoryOwner = nullptr;
        for (auto &w : activeTransfers) {
            if (auto t = w.lock()) t->Synchronize();
        }
        activeTransfers.clear();
        dpGeneration = 0;
        residentExec = nullptr;
        residentExecPart1 = nullptr;
        complete.Reset();
        staged.reset();
        candidateInvTemperatures.clear();
        stagedNextInputs.clear(); nextPleKeys.clear();
        indirectSpecValid = false;
        indirectGdnCacheKey.clear();
        indirectSpecFingerprint.clear();
        for (auto &req : requests) if (req) req->pleSyncedState = nullptr;
        for (void *h : handles) Q4CudaReleaseNativeMoeFullGraph(h);
        handles.clear(); children.clear();
        recorder.Reset(device);
        inGraphTopKValid = false;
        inGraphTopKBounded = false;
        inGraphTopKCertK = 0;
        inGraphTopKEventValid = false;
        if (draftReady) {
            Qwen4CudaDeviceGuard g({device});
            Q4CudaEventDestroy(draftReady);
            draftReady = nullptr;
        }
        if (inGraphTopKReadyEvent) {
            Qwen4CudaDeviceGuard g({device});
            Q4CudaEventDestroy(inGraphTopKReadyEvent);
            inGraphTopKReadyEvent = nullptr;
        }
    }
    void Begin(int warmups = 1) { children.clear(); ready = true; minWarmups = std::max(1, warmups); }
    template<class F> void Dense(int key, F &&body) {
        auto &segment = recorder.segments[key];
        // Rank zero pins scratch on behalf of all TP participants.
        const void *family = tpModel && tpModel->threadTpOwner
            ? static_cast<const void *>(tpModel->threadTpOwner) : targetWorkspace.get();
        // Local verification has different live temporaries for each captured shape.
        // Keep the explicit target slabs shared, and pin transient buffers to their own graph.
        const bool privateTemps = indirectVerify && (!tpModel || !tpModel->threadTpOwner) && qwen4::DecodeFusion::Current().privateGraphTemps();
        // Consecutive draft steps run serially on each TP rank. Share their
        // transient allocations, separately from the target's live outputs.
        const bool tieredDraft = tpModel && tpModel->threadTpOwner && firstLayer == tpModel->block_cnt &&
            tpModel->kvMemConfig.enabled && tpModel->UsesNativeMtpServingGraphs();
        const void *scratch = reuseLayerScratch && !privateTemps ? family : nullptr;
        if (tieredDraft) scratch = &tpModel->threadTpOwner->draftShards;
        recorder.RunPrefix(segment, body, true, tpModel, minWarmups, scratch);
        ready &= segment.captured;
        if (segment.captured) children.push_back(segment.graph);
    }
    static void SharedExpert(Qwen4ExpModel &m, const MoEExecutionPlan &plan, Layer &layer) {
        Data x, gate, mid, scale, projected;
        x.FakeFrom(layer.input, 0); x.Resize({layer.input.dims[1], m.embed_dim});
        m.RunSharedExpert(plan.mlpPrefix, x, gate, mid, scale, projected);
        ToDataType(projected, layer.moe.result.sharedOutput, FLOAT32);
    }
    void Experts(Qwen4ExpModel &m, int key, const MoEExecutionPlan &plan, Layer &layer,
                 HybridMoeBatch &eager) {
        if (hostTpVerify) {
            Data result;
            // The activation scratch can be shared by every layer, but the
            // readback was captured (or declined) independently per segment.
            layer.moe.readbackPrepared = layers[plan.deviceLayer].moe.readbackPrepared;
            const auto previous = layer.output.cudaData;
            layer.moe.outputTarget = &layer.output;
            m.RunMoE(plan, layer.input, result, false, nullptr, &layer.moe, [] {});
            Q4Check(Qwen4PrepareDecodeGraphTensor(layer.output, result, device) &&
                (!previous || previous == layer.output.cudaData), "Qwen TP expert graph boundary changed storage.");
            ready = false;
            return;
        }
        const auto runWholeExpert = [&] {
            Data output;
            m.RunMoE(plan, layer.input, output);
            Q4Check(Qwen4PrepareDecodeGraphTensor(layer.output, output, device),
                "Qwen batch expert staging failed");
        };
        if (staged) {
            // Prepare may decline a layout or a device allocation. Decide once,
            // before capturing the shared branch or exposing its result to HC.
            if (layer.stagingUnavailable ||
                !staged->Prepare(plan.deviceLayer, *plan.weights, layer.input,
                                 layer.moe.index, layer.moe.score, layer.output)) {
                if (!layer.stagingUnavailable) {
                    Q4CudaClearLastError();
                    layer.moe.result.sharedOutput.Resize({});
                }
                layer.stagingUnavailable = true;
                ready = false;
                runWholeExpert();
                return;
            }
        } else
        if (Qwen4ResidentExperts::Get(&m) ||
            !Q4CudaNativeMoeGraphOwner(plan.weights->data(), plan.weights->size(), layer.input.dims[1])) {
            Dense(key, runWholeExpert);
            return;
        }
        auto &shared = recorder.segments[key];
        auto sharedBody = [&] { SharedExpert(m, plan, layer); };
        recorder.RunPrefix(shared, sharedBody, true, tpModel, minWarmups);
        if (staged) {
            const int id = plan.deviceLayer;
            Q4Check(staged->Launch(id), "Qwen staged expert launch failed");
            ready &= shared.captured;
            if (shared.captured) staged->AppendChildren(children, id, shared.graph);
            return;
        }
        Data x; x.FakeFrom(layer.input, 0); x.Resize({layer.input.dims[1], m.embed_dim});
        Q4Check(eager.Run(x, layer.moe.index, layer.moe.score, layer.output,
            plan.weights->data(), plan.weights->size(), plan.deviceLayer), "Qwen batch graph expert warmup failed");
        ready &= shared.captured;
        if (shared.captured) {
            void *child = nullptr;
            const auto *storage = layer.output.cudaData;
            void *handle = Q4CudaCreateNativeMoeFullGraph(x, layer.moe.index, layer.moe.score,
                layer.output, plan.weights->data(), plan.weights->size(), plan.deviceLayer, shared.graph, &child);
            Q4Check(storage == layer.output.cudaData, "Qwen batch graph expert storage changed");
            if (handle) handles.push_back(handle);
            if (child) children.push_back(child);
            ready &= handle && child;
        }
        layer.output.Reshape({1, layer.input.dims[1], m.embed_dim});
    }
    void Route(Qwen4ExpModel &m, const MoEExecutionPlan &plan, Layer &layer) {
        // Segmented KVMem graphs still reference the original host plan.
        // A resident target runs both routing and experts in RunGpuMoE.
        if (Qwen4ResidentExperts::Get(&m)) return;
        if (hostTpVerify) {
            m.PrepareMoERouting(plan.deviceLayer, layer.input, layer.moe);
            // Put routing, its mapped readback and the local shared expert
            // into the same dense graph. EP still fences the producer before
            // inspecting the routes and owns all host-side cache decisions.
            layers[plan.deviceLayer].moe.readbackPrepared =
                m.TryPipelineMoeReadback(layer.input, layer.moe.index, layer.moe.score);
            SharedExpert(m, plan, layer);
            return;
        }
        if (!staged && !Q4CudaCanRunMoeHybrid(plan.weights->data(), plan.weights->size())) return;
        Data x, logits;
        x.FakeFrom(layer.input, 0); x.Resize({layer.input.dims[1], m.embed_dim});
        Linear(x, m.weight[plan.mlpPrefix + "gate.weight"], Data(), logits);
        ToDataType(logits, FLOAT32); m.SelectMoEExperts(logits, layer.moe.index, layer.moe.score);
    }
    void Join(Layer &layer) {
        if ((!hostTpVerify || layer.moe.result.sharedDeferred) && !layer.moe.result.sharedOutput.dims.empty()) {
            layer.moe.result.sharedOutput.Reshape(layer.output.dims);
            AddTo(layer.output, layer.moe.result.sharedOutput);
        }
    }
    void Seal(const char *phase, int rows, bool resident = false, bool splitPle = false) {
        if (resident && ready) {
            residentExec = recorder.segments.at(0).exec;
            if (splitPle) residentExecPart1 = recorder.segments.at(1).exec;
        }
        bool sealed = resident ? (residentExec != nullptr && (!splitPle || residentExecPart1 != nullptr))
                               : ready && complete.Compose(children, std::move(handles));
        if (tpModel && !tpModel->AgreeGraph(sealed)) { complete.Reset(); residentExec = nullptr; sealed = false; }
        if (sealed)
            std::fprintf(stderr, "[fastq4] Qwen cross-request %s full graph ready: requests=%zu rows=%d cuda:%d.\n",
                phase, requests.size(), rows, device);
        for (void *h : handles) Q4CudaReleaseNativeMoeFullGraph(h);
        handles.clear();
    }
};

struct Qwen4ExpModel::RequestBatchState {
    std::map<int, AdaptiveDraftWindow> draftWindows;
    Data draftEmbeddingIds;
    Data draftPeaks;
    BatchGraph::PinnedBuffer hostDraftPeaks;
    static constexpr uint64_t kIndirectKeyTag = 0xfeedfacecafebeefULL;
    // Keep both QSA topologies in one LRU entry. They share the rank's target
    // workspace, but own their graph executables and request upload buffers.
    struct Entry {
        // Kernel choices are frozen at capture. Allocate each combination
        // lazily, sharing the target workspace and the shape's LRU slot.
        std::shared_ptr<BatchGraph> graphs[2][2]; // [short QSA][atomic reductions]
        std::shared_ptr<BatchGraph> &Select(bool shortQsa) {
            return graphs[shortQsa][!qwen4::Sm75ReductionScope::Ordered()];
        }
        uint64_t used = 0;
        size_t rows = 0;
    };
    static bool SupportsIndirectKvMem(const Qwen4ExpModel &m) {
        return m.UsesNativeMtpServingGraphs() && m.dataType == FLOAT16 &&
            (m.kvCacheDataType == FP8_E4M3 || m.kvCacheDataType == FLOAT16) &&
            m.head_dim == 256 && m.num_attention_heads == 8 * m.num_key_value_heads &&
            Q4CudaRuntimeArch() == 75;
    }
    // A single-lane serving pool owns the refill tables for the graph's lifetime.
    static bool CanRebindKvMem(const Qwen4ExpModel &m) {
        return m.maxBatch == 1 && !m.threadTpOwner && !m.threadTpState && m.threadTpRank < 0 &&
            m.deviceMap.size() == 1 && m.PrefixCacheEnabled() && m.servingCache &&
            m.servingCache->kvMemStorage.count(m.block_cnt) && SupportsIndirectKvMem(m);
    }
    static bool CanCaptureEmbedding(const Data &table, int device) {
        return !table.lockInCPU && !table.multiDeviceData && table.dataDevice == CUDA &&
            table.cudaData && table.dataDeviceIds.size() == 1 && table.dataDeviceIds.front() == device &&
            (table.dataType == BFLOAT16 || table.dataType == FLOAT16 || table.dataType == FLOAT32 ||
             (table.dataType == DATA_GGUF_FORMAT && !table.IsRepacked &&
              GGUFSupportsCudaEmbedding((ggml_type)table.ggmlType)));
    }
    // Fully resident storage cannot launch a refill, even at the end of
    // lookahead. The indirect QSA pack supplies every request-owned address.
    // Sharded TP indices still require the direct graph's ID exchange.
    static bool ResidentQsa(const Qwen4ExpModel &m, const Data &key, const RequestState &state) {
        const auto *store = Qwen4GetKvMem(key);
        return store && store->resident == store->capacity && state.kvMemTokens > 0 &&
            (!m.threadTpOwner || state.kvMemTokens <= m.threadTpOwner->replicatedIndexTokens);
    }
    static bool UseIndirectQsa(const Qwen4ExpModel &m, const std::vector<ForwardState*> &frames,
                              const std::vector<BatchedRequest*> &drafts = {});
    using Key = std::vector<uint64_t>;
    static Key IndirectKey(size_t batch, int rowsPerRequest) {
        return {kIndirectKeyTag, uint64_t(batch), uint64_t(rowsPerRequest)};
    }
    static bool IsIndirect(const Key &key) { return key.size() >= 3 && key.front() == kIndirectKeyTag; }
    std::map<int, std::shared_ptr<BatchGraph::TargetWorkspace>> targetWorkspaces;
    std::map<int, std::map<Key, Entry>> graphs;
    std::map<int, size_t> peakRows;
    size_t tieredBatch = 0;
    uint64_t clock = 0;
    std::shared_ptr<BatchGraph> &Select(int phase, const Key &key, int capacity,
                                       const ServingCache *cache = nullptr, bool shortQsa = false,
                                       size_t tieredWidths = 0) {
        auto &variants = graphs[phase];
        const bool isIndirect = IsIndirect(key);
        size_t rows = 0;
        if (isIndirect) {
            rows = size_t(key[1]) * size_t(key[2]);
        } else {
            for (size_t i = 1; i < key.size(); i += 2) rows += key[i];
        }
        peakRows[phase] = std::max(peakRows[phase], rows);
        // Tiered MTP shares target scratch across widths. Bound the entire
        // set of direct owner combinations, not each combination separately.
        if (isIndirect || tieredWidths > 0) {
            const size_t maxEntries = isIndirect ? GraphPolicy::IndirectCapacity(capacity) : tieredWidths;
            if (!variants.count(key)) {
                while (variants.size() >= maxEntries) {
                    auto oldest = variants.end();
                    for (auto it = variants.begin(); it != variants.end(); ++it) {
                        const auto &k = it->first;
                        if (cache && cache->graphBatchStride && k.size() == 3 && IsIndirect(k) &&
                            (k[2] == 1 || k[2] == uint64_t(cache->verifyLookahead + 1)) &&
                            ServingCache::GraphBatchPrefix(int(k[1]), capacity, cache->graphBatchStride) == int(k[1])) continue;
                        if (oldest == variants.end() || it->second.used < oldest->second.used) oldest = it;
                    }
                    if (oldest == variants.end()) break;
                    variants.erase(oldest);
                }
            }
            auto &entry = variants[key]; entry.used = ++clock; entry.rows = rows;
            return entry.Select(shortQsa);
        }
        // Cache reuse must not restore the old quadratic graph-memory budget.
        // Keep at most two largest observed row worksets per stage, with an
        // entry bound tied to admitted requests. This limits retention only;
        // every valid shape can still capture and run.
        size_t retained = 0;
        auto largest = variants.end();
        for (auto it = variants.begin(); it != variants.end(); ++it) {
            if (IsIndirect(it->first)) continue;
            retained += it->second.rows;
            if (it->second.rows == peakRows[phase] &&
                (largest == variants.end() || it->second.used > largest->second.used)) largest = it;
        }
        // Draining requests create many smaller slot combinations. Retain the
        // most recently used largest batch so those tails do not evict the
        // steady serving graph before the next wave. Keep the same bounds.
        const bool retainLargest = rows < peakRows[phase] && capacity > 1;
        if (!variants.count(key)) while (!variants.empty() &&
                (variants.size() >= size_t(std::max(1, capacity)) ||
                 retained + rows > 2 * peakRows[phase])) {
            auto oldest = variants.end();
            for (auto it = variants.begin(); it != variants.end(); ++it) {
                if (IsIndirect(it->first)) continue;
                if (retainLargest && it == largest) continue;
                if (oldest == variants.end() || it->second.used < oldest->second.used) oldest = it;
            }
            if (oldest == variants.end()) break;
            retained -= oldest->second.rows; variants.erase(oldest);
        }
        auto &entry = variants[key]; entry.used = ++clock; entry.rows = rows;
        return entry.Select(false);
    }
    // Direct refill tables bind a graph to the exact active owners. As
    // prefill admits another lane, release the old group's pins before
    // preparing the next draft, keeping all widths for the current group.
    void RetainTieredBatch(size_t batch) {
        if (batch == tieredBatch) return;
        tieredBatch = batch;
        for (auto &phase : graphs) {
            auto &variants = phase.second;
            for (auto it = variants.begin(); it != variants.end();) {
                if (!IsIndirect(it->first) && it->first.size() != 2 * batch)
                    it = variants.erase(it);
                else
                    ++it;
            }
        }
    }
    void Remove(const RequestState *state) {
        for (auto &phase : graphs) for (auto it = phase.second.begin(); it != phase.second.end();) {
            if (IsIndirect(it->first)) {
                ++it;
                continue;
            }
            bool owns = false;
            for (size_t i = 0; i < it->first.size(); i += 2)
                owns |= it->first[i] == uint64_t(uintptr_t(state));
            if (owns) it = phase.second.erase(it); else ++it;
        }
        for (auto &ws : targetWorkspaces)
            if (ws.second) ws.second->scores.erase(state);
    }
    std::map<int, HybridMoeBatch> experts;
};

struct Qwen4ExpModel::BatchedRequest {
    std::vector<std::pair<Data, Data>> *cache = nullptr;
    const GenerationConfig *config = nullptr;
    RequestState *state = nullptr;
    LastTokensManager lastTokens;
    std::vector<std::vector<float>*> logits;
    Data input, mask, position, hidden;
    std::vector<int> tokens, positions, output, verified;
    std::vector<unsigned char> accepted;
    bool verify = false;
    bool outputEnd = false;
    bool overlapDraft = false;
    int resultIndex = 0;

    // Native MTP and DFlash can stage IDs on device before the host prefix
    // is available. Only the PLE owner advances the n-gram history.
    void PublishProposalPrefix(int eos, bool ownsPleHistory = true) {
        const auto &ids = state->mtpState->proposals;
        Q4Check(tokens.size() >= ids.size() + 1, "Qwen4 proposal prefix length mismatch.");
        std::copy(ids.begin(), ids.end(), tokens.begin() + 1);
        if (input.cpuData)
            std::copy(ids.begin(), ids.end(), reinterpret_cast<float *>(input.cpuData) + 1);
        if (!state->deferredPinnedPleAdvance) return;
        if (ownsPleHistory) {
            int p1 = state->previousToken1 < 0 ? eos : state->previousToken1;
            int p2 = state->previousToken2 < 0 ? eos : state->previousToken2;
            for (int tok : tokens) AdvancePLEHistory(tok, eos, p1, p2);
            state->previousToken1 = p1;
            state->previousToken2 = p2;
        }
        state->processedTokens.insert(state->processedTokens.end(), tokens.begin(), tokens.end());
        state->deferredPinnedPleAdvance = false;
    }

    bool TryResidentDecode(Qwen4ExpModel &model, Qwen4ResidentExperts &resident) const {
        if (model.servingCache->residentPlan == ResidentPlan::Fixed)
            return model.EnterResidentExperts(resident);
        ApplyDeviceMap(model.deviceMap, 1, model.block_cnt);
        const bool ready = state->servingCache == model.servingCache &&
            (!verify || (model.dataType == FLOAT16 && state->mtpState)) &&
            Q4CudaResidentExpertsReady(model.weights, model.block_cnt);
        if (!model.ThreadTpAllTrue(ready)) return false;

        // Reserve both the verifier and the draft continuation first.
        // KV growth on any rank may invalidate captured expert addresses.
        Qwen4PagedAppendBatch pages;
        const int rows = 1 + (verify ? int(state->mtpState->proposals.size()) : 0);
        model.PlanServingPages(pages, *cache, *state, rows);
        model.CommitServingPages(pages);
        if (!model.EnterResidentExperts(resident)) return false;
        if (verify && !model.HasDFlashDraft() && model.servingCache->nativeMtpVerifiers.empty())
            model.servingCache->nativeMtpVerifiers.resize(1);
        return true;
    }

    int DraftGraphRows(int validRows) const {
        return std::max(validRows, state->mtpState->proposals.empty() ? state->mtpState->capacity + 1 : 1);
    }
};

inline std::vector<int> Qwen4HostInts(const Data &input) {
    Data converted;
    const Data *host = &input;
    if (input.dataDevice != CPU || input.dataType != FLOAT32 || !input.cpuData ||
        input.multiDeviceData || input.strides.empty() || input.strides.back() != 1 ||
        input.Count(0) != uint64_t(input.dims.back())) {
        ToDataType(input, converted, FLOAT32);
        converted.ToDevice(CPU);
        host = &converted;
    }
    std::vector<int> values(host->Count(0));
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = int(reinterpret_cast<const float*>(host->cpuData)[i] + .01f);
    return values;
}

// A draft can queue copies which the next target pass must finish on
// the same thread. Never duplicate these objects per translation unit.
inline thread_local void *qwen4DeferredAsyncProposalEvent = nullptr;
inline void Qwen4WaitDeferredAsyncProposalEvent() {
    if (qwen4DeferredAsyncProposalEvent) {
        Q4CudaCurrentThreadStreamWaitEvent(qwen4DeferredAsyncProposalEvent);
        qwen4DeferredAsyncProposalEvent = nullptr;
    }
}

struct Qwen4DeferredPleCommitState {
    bool deferRequested = false;
    int device = -1;
    std::vector<void*> dests;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    void Flush() {
        if (!dests.empty()) {
            if (device >= 0) Q4CudaSetDevice(device);
            Q4Check(Q4CudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                dests.data(), srcs.data(), sizes.data(), int(dests.size())),
                "Qwen deferred indirect PLE history commit failed");
            dests.clear(); srcs.clear(); sizes.clear();
        }
        deferRequested = false;
    }
};
inline thread_local Qwen4DeferredPleCommitState qwen4DeferredPleCommit;

} // namespace q4core
