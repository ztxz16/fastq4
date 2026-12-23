#pragma once

#include "core/runtime.h"
#include "core/generation.h"
#include "draft.h"
#include "dspine2.h"
#include "utils.h"
#include "cuda_common.cuh"
#include "devices/cuda/sampling_api.cuh"

namespace q4core {
    struct QwenDFlashSession;

    // The DFlash checkpoint owns its transformer and selector. The target supplies
    // feature rows, the embedding and the vocabulary projection at execution time.
    class QwenDFlashRuntime : private DraftWeights {
        friend struct FastQ4Replay;
    public:
        using Session = DFlashContext;
        QwenDFlashRuntime(ModelRuntime &target, int block, bool dspine2) {
            embed_dim = target.embed_dim;
            block_cnt = target.block_cnt;
            max_positions = target.max_positions;
            weight.dicts = target.weight.dicts;
            if (dspine2) {
                Q4Check(block_cnt == 40 && embed_dim == 2048 && (block == 0 || (block >= 2 && block <= 8)),
                        "DSpine2 b8 requires Qwen4-35B-A3B and a block size in [2,8].");
                spinePath = weight.dicts.at("dflash.model_path");
                dflashCheckpointBlockSize = 8;
                dflashRuntimeBlockSize = block ? block : 8;
                dflashSelectorTopK = DSpine2::Candidates;
                // Five HC taps, two GDN convolution boundaries and the final mixer.
                dflashTargetLayerIds = {19, 23, 27, 31, 33, 35, 37, 39};
                return;
            }
            ConfigureDFlash(block);
            Q4Check(std::is_sorted(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end()) &&
                std::adjacent_find(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end()) == dflashTargetLayerIds.end() &&
                dflashTargetLayerIds.back() + 1 < block_cnt, "DFlash capture layers must precede an attention block.");
            target.weightMergeRules.insert(target.weightMergeRules.end(), weightMergeRules.begin(), weightMergeRules.end());
            target.weight.linearNames.insert(weight.linearNames.begin(), weight.linearNames.end());
        }

        auto MapExternalWeights(const std::vector<std::string> &names) {
            std::vector<std::string> external;
            for (const auto &name : names) {
                if (name.rfind("layers.", 0) == 0 || name.rfind("candidate_selector.", 0) == 0 ||
                    name == "fc.weight" || name == "hidden_norm.weight" || name == "norm.weight") {
                    external.push_back(name);
                }
            }
            return GetTensorMap(external);
        }
        bool IsDSpine2() const { return !spinePath.empty(); }
        bool CapturesIndices(int layer) const {
            return IsDSpine2() && layer >= 23 && layer <= 39 && (layer - 23) % 4 == 0;
        }
        void CaptureIndices(QwenDFlashSession &session, int layer, const Data &indices) const;
        using DraftWeights::ReserveDFlashProposalSlots;
        int Lookahead() const { return dflashRuntimeBlockSize - 1; }
        using DraftWeights::DFlashCacheBytes;
        using DraftWeights::DFlashWindowReserveBytes;
        long long DraftGraphBytes(int device, bool root, long long vocab, int maxBatch, bool largestFirst) const {
            if (IsDSpine2()) return 0;
            // Qwen4 runs the draft on the root, with an optional peer vocabulary
            // shard. Use the loaded shard width, including alignment padding.
            long long localVocab = root ? vocab : 0;
            if (HasTp2DraftHeads()) localVocab = DFlashTp2HeadRows(device);
            const long long graphLanes = int64_t(maxBatch) * (maxBatch + 1LL) / 2;
            long long scratchLanes = graphLanes;
            if (largestFirst) {
                // The serial proposal and peer-head graphs each share scratch.
                // The CUDA pool can reuse a block up to twice the requested
                // size. Allow a workset per size class and a separate scalar path.
                scratchLanes = maxBatch > 1 ? 1 : 0;
                for (int lanes = maxBatch; lanes > 0; lanes /= 2) scratchLanes += lanes;
            }
            const long long headRows = Lookahead();
            long long bytes = scratchLanes * headRows * localVocab * (sizeof(float) + sizeof(uint16_t));
            if (root) {
                const long long qkv = int64_t(dflashHeads + 2 * dflashKvHeads) * dflashHeadDim;
                const long long layerElements = 6LL * embed_dim + 2 * qkv + 3LL * dflashIntermediateSize;
                bytes += scratchLanes * dflashCheckpointBlockSize * dflashLayers * layerElements * sizeof(uint16_t);
                // Each batch owns the transition scores read by its selector.
                bytes += graphLanes * headRows * dflashSelectorTopK * dflashSelectorTopK * sizeof(float);
            }
            return bytes;
        }
        int SelectorTopK() const { return dflashSelectorTopK; }
        size_t PrefillFeatureBytes(int rows, DataType activation) const {
            return dflashTargetLayerIds.size() * GetDataBytes(activation, rows, embed_dim);
        }
        bool Captures(int layer) const {
            return std::binary_search(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end(), layer - 1);
        }
        void Capture(QwenDFlashSession &session, int layer, const Data &input, bool borrow = false) const;
        void EnsureBound(ModelRuntime &target, int device);
        void BindForTpRank0(ModelRuntime &parent, int device, bool deferHeadForTp2 = false,
                            const std::vector<int> &tpDevices = {});
        void BindTp2DraftHeads(const std::vector<int> &devices, const std::vector<Data*> &lmHeadShards) {
            PrepareDFlashTp2DraftHeads(devices, lmHeadShards);
        }
        int DraftableAfterCommit(const std::vector<QwenDFlashSession*> &sessions,
                                 const std::vector<int> &committed) const;
        bool HasTp2DraftHeads() const { return bool(dflashPeerHeadCache); }
        bool UsesTp2PeerDraftHead(const std::vector<const GenerationConfig*> &configs) const {
            if (!HasTp2DraftHeads() || configs.empty()) return false;
            // Peer GPU spin-wait draft head requires the allocation-free graphed sampled path;
            // eager greedy draft allocates temporary tensors on rank 0 which can deadlock with
            // rank 1 peer spin-wait kernels under CUDA peer-access/MPS.
            return GetBackendOptions().cudaGraph && std::all_of(configs.begin(), configs.end(),
                [](const GenerationConfig *c) { return c && !c->IsSimpleGreedy(); });
        }
        bool UsesGraphTpBackbone() const { return dflashTpPairedMlpPrepared && boundTpDevices.size() > 1; }
        void SetTp2PeerHeadActive(bool active) { dflashTpPeerHeadActive = active; }
        void LaunchTp2PeerDraftHead(int peerDevice, int rows) {
            LaunchDFlashTp2PeerDraftHead(peerDevice, rows);
        }
        bool HasSplitPeerDraftReady() const { return HasDFlashSplitPeerDraftReady(); }
        void LaunchSplitPeerDraftRank(int peerDevice) { LaunchDFlashSplitPeerDraftRank(peerDevice); }
        void *GetSplitPeerL0DoneEvent(int peerDevice) const { return GetDFlashSplitPeerL0DoneEvent(peerDevice); }
        void SetSplitPeersLaunched(bool launched) { dflashSplitPeersLaunched = launched; }
        void BindEmbedding(ModelRuntime &target, int device, const Data *peerHead = nullptr);
        bool PreparePrecomputeScratch(int device, int rows,
                                      Data &scComb, Data &scProj, Data &scProjBf16,
                                      Data &scCtx, Data &scHalf, Data &scAllKvFp16,
                                      Data &outAllKv) {
            return PrepareDFlashPrecomputeScratch(device, rows, scComb, scProj, scProjBf16,
                scCtx, scHalf, scAllKvFp16, outAllKv);
        }
        const void *sm70FcPeerShards[8] = {};
        bool PrepareSm70Tp4Fc(int device) {
            return PrepareDFlashSm70Tp4Fc(device, sm70FcPeerShards);
        }
        bool PrecomputeAllKv(int device, int rows, std::vector<Data> &features,
                             Data &scComb, Data &scProj, Data &scProjBf16,
                             Data &scCtx, Data &scHalf, Data &scAllKvFp16,
                             Data &outAllKv,
                             bool tp4FcSharded = false) {
            return PrecomputeDFlashTargetAllKv(device, rows, features, scComb, scProj, scProjBf16,
                scCtx, scHalf, scAllKvFp16, outAllKv, tp4FcSharded);
        }
        void SetPrecomputedAllKv(QwenDFlashSession &session, const Data &allKv, int rows) const;
        void ClearPrecomputedAllKv(QwenDFlashSession &session) const;
        std::vector<int> Advance(ModelRuntime &target, QwenDFlashSession &session, int committed, int anchor,
                                 const GenerationConfig &config, bool allowDeviceProposal = false);
        int AppendBatch(ModelRuntime &target, const std::vector<QwenDFlashSession*> &sessions,
                        const std::vector<int> &committed);
        using DraftBatchAsync = DFlashDraftBatchAsync;
        std::vector<std::vector<int>> DraftBatch(ModelRuntime &target, int device,
                                                 const std::vector<QwenDFlashSession*> &sessions,
                                                 const std::vector<int> &anchors,
                                                 const std::vector<const GenerationConfig*> &configs,
                                                 DraftBatchAsync *asyncOut = nullptr);
        std::vector<std::vector<int>> FinishDraftBatch(DraftBatchAsync &state);
        void SetBatchPendingProposals(DraftBatchAsync &state) const;
        DFlashDeviceProposalView PendingProposal(const QwenDFlashSession &session) const;
        void ClearPendingProposal(QwenDFlashSession &session) const;
        void MaterializePendingPrefix(QwenDFlashSession &session, std::vector<int> &tokens) const;
        struct HostProposal {
            const int *tokens;
            const int *ids;
            const float *probs;
        };
        HostProposal ReadHostProposal(const QwenDFlashSession &session,
                                      const std::vector<int> &targetInputs) const;
        void Verify(const QwenDFlashSession &session, Data &logits, const std::vector<int> &targetInputs,
                    const GenerationConfig &config, std::vector<int> &output, std::vector<unsigned char> &accepted);
        void VerifyBatch(const std::vector<const QwenDFlashSession*> &sessions, Data &logits,
                         const std::vector<const std::vector<int>*> &targetInputs,
                         const std::vector<const GenerationConfig*> &configs,
                         std::vector<std::vector<int>*> &outputs,
                         std::vector<std::vector<unsigned char>*> &accepteds);
    private:
        bool bound = false;
        std::string spinePath;
        std::unique_ptr<DSpine2> spine;
    };

    struct QwenDFlashSession {
        QwenDFlashRuntime::Session proposal;
        std::vector<Data> features;
        std::unique_ptr<DSpineState> spine;

        explicit QwenDFlashSession(bool dspine2) {
            if (dspine2) spine = std::make_unique<DSpineState>();
        }
    };

    inline void QwenDFlashRuntime::CaptureIndices(QwenDFlashSession &s, int layer, const Data &indices) const {
        if (!CapturesIndices(layer)) return;
        auto &dst = s.spine->indices[(layer - 23) / 4];
        if (indices.dims.empty()) {
            dst.FreeSpace();
            dst.dims.clear();
        } else {
            // Prefill commits the whole chunk. Verification may commit any
            // prefix of its block, so retain all rows only for short blocks.
            if (indices.dims.size() == 2 && indices.dims[0] > dflashCheckpointBlockSize) {
                Data last;
                last.FakeFrom(indices, (size_t)(indices.dims[0] - 1) * indices.dims[1] * indices.unitSize);
                last.Resize({1, indices.dims[1]});
                dst.CopyFrom(last);
            } else {
                dst.CopyFrom(indices);
            }
        }
    }

    inline int QwenDFlashRuntime::DraftableAfterCommit(const std::vector<QwenDFlashSession*> &sessions,
                                                        const std::vector<int> &committed) const {
        int count = 0;
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int64_t next = int64_t(sessions[i]->proposal.committedTokens) + committed[i];
            if (DFlashDraftFitsContext(max_positions, dflashCheckpointBlockSize, next)) ++count;
        }
        return count;
    }

    inline void QwenDFlashRuntime::SetBatchPendingProposals(DraftBatchAsync &state) const {
        SetDFlashBatchPendingProposals(state);
        state.active = false;
        state.contexts.clear();
    }
    inline DFlashDeviceProposalView QwenDFlashRuntime::PendingProposal(const QwenDFlashSession &session) const {
        return GetDFlashDeviceProposalView(session.proposal);
    }
    inline void QwenDFlashRuntime::ClearPendingProposal(QwenDFlashSession &session) const {
        ClearDFlashDeviceProposalPending(session.proposal);
    }
    inline void QwenDFlashRuntime::MaterializePendingPrefix(QwenDFlashSession &session, std::vector<int> &tokens) const {
        const size_t width = tokens.size();
        MaterializeDFlashDeviceProposal(session.proposal, tokens);
        Q4Check(tokens.size() >= width, "Incomplete DFlash token prefix.");
        tokens.resize(width);
    }

    inline void QwenDFlashRuntime::Capture(QwenDFlashSession &session, int layer, const Data &input, bool borrow) const {
        // Qwen HC features are read by the following layer's attention input mixer.
        auto it = std::lower_bound(dflashTargetLayerIds.begin(), dflashTargetLayerIds.end(), layer - 1);
        if (it == dflashTargetLayerIds.end() || *it != layer - 1) return;
        session.features.resize(dflashTargetLayerIds.size());
        auto &dst = session.features[it - dflashTargetLayerIds.begin()];
        if (borrow && input.dataDevice == CUDA && input.cudaData && !input.multiDeviceData) {
            dst.FreeSpace();
            dst.isFake = false;
            dst.dataType = input.dataType;
            dst.UpdateUnitSize();
            dst.dataDevice = DataDevice::CUDA;
            dst.dataDeviceIds = input.dataDeviceIds;
            dst.dims = input.dims;
            dst.strides = input.strides;
            dst.expansionDims = input.expansionDims;
            dst.expansionSize = input.expansionSize;
            dst.expansionBytes = input.expansionBytes;
            dst.cudaData = input.cudaData;
            dst.cudaDataBorrowed = true;
            dst.multiDeviceData = false;
        } else {
            if (dst.cudaDataBorrowed) dst.FreeSpace();
            if (IsDSpine2() && input.Count(0) > embed_dim * dflashCheckpointBlockSize) {
                // Only the GDN convolution taps require a three-token history.
                const int rows = (layer == 34 || layer == 38) ? 3 : 1;
                Data tail;
                tail.FakeFrom(input, (input.Count(0) - rows * embed_dim) * input.unitSize);
                tail.Resize({rows, embed_dim});
                dst.CopyFrom(tail);
            } else {
                dst.CopyFrom(input);
            }
        }
    }

    inline void QwenDFlashRuntime::EnsureBound(ModelRuntime &target, int device) {
        if (bound) return;
        if (IsDSpine2()) {
            spine = std::make_unique<DSpine2>(spinePath, device, target.weight.weight.at("lm_head.weight"));
            BindEmbedding(target, device);
        } else {
            auto &source = target.weight.weight;
            for (auto it = source.begin(); it != source.end();) {
                auto current = it++;
                if (current->first.rfind("dflash.", 0) == 0) weight.weight.insert(source.extract(current));
            }
            BindEmbedding(target, device);
            auto original = weight.weight.find(QwenDFlashCheckpointHead);
            Data &head = original == weight.weight.end() ? source.at("lm_head.weight") : original->second;
            head.ToDevice(CUDA, {device}, true);
            dflashTargetLmHead = &head;
            Q4Check(HasDFlashWeights(), "DFlash draft checkpoint is incomplete.");
        }
        bound = true;
    }

    inline void QwenDFlashRuntime::BindForTpRank0(ModelRuntime &parent, int device, bool deferHeadForTp2,
                                                  const std::vector<int> &tpDevices) {
        if (bound) return;
        Q4CudaSetDevice(device);
        if (IsDSpine2()) {
            spine = std::make_unique<DSpine2>(spinePath, device, parent.weight.weight.at("lm_head.weight"), tpDevices.at(1));
            bound = true;
            return;
        }
        const bool enableSm70Tp4Mlp =
            deferHeadForTp2 && tpDevices.size() >= 2 && Q4CudaRuntimeArch() == 70 &&
            tpDevices.front() == device;
        dflashTpBackboneDecisionMade = !enableSm70Tp4Mlp;
        if (enableSm70Tp4Mlp) boundTpDevices = tpDevices;
        auto &source = parent.weight.weight;
        for (auto it = source.begin(); it != source.end();) {
            auto current = it++;
            if (current->first.rfind("dflash.", 0) == 0) weight.weight.insert(source.extract(current));
        }
        auto original = weight.weight.find(QwenDFlashCheckpointHead);
        const bool independentHead = original != weight.weight.end();
        Data &parentHead = independentHead ? original->second : source.at("lm_head.weight");
        const bool wasCpu = parentHead.dataDevice == CPU;
        if (!deferHeadForTp2) {
            parentHead.ToDevice(CUDA, {device}, true);
        }
        {
            Data &view = weight["lm_head.weight"];
            if (deferHeadForTp2) {
                view.dataType = parentHead.dataType;
                // Resize derives packed row strides even for a metadata-only TP head.
                view.ggmlType = parentHead.ggmlType;
                view.isGGUFData = parentHead.isGGUFData;
                view.UpdateUnitSize();
                view.Resize(parentHead.dims);
                view.name = "lm_head.weight";
                view.weightType = parentHead.weightType;
            } else {
                view.FakeFrom(parentHead, 0);
                view.Resize(parentHead.dims);
                view.blockK = parentHead.blockK;
                view.blockM = parentHead.blockM;
                view.scales = parentHead.scales;
                view.name = "lm_head.weight";
                view.weightType = parentHead.weightType;
            }
            const std::string embName = language_prefix + "embed_tokens.weight";
            Data &parentEmb = source.at(embName);
            Data &eview = weight[embName];
            eview.FakeFrom(parentEmb, 0);
            eview.Resize(parentEmb.dims);
            eview.name = embName;
            eview.weightType = parentEmb.weightType;
        }
        Q4Check(HasDFlashWeights(), "DFlash TP draft checkpoint is incomplete.");
        PrepareDFlashWeightsForDevice(device);
        if (!deferHeadForTp2) {
            if (!dflashNvfp4DraftLmHead.dims.empty()) {
                Data &view = weight["lm_head.weight"];
                view = Data();
                view.FakeFrom(dflashNvfp4DraftLmHead, 0);
                view.Resize(dflashNvfp4DraftLmHead.dims);
                view.name = "lm_head.weight";
                view.weightType = dflashNvfp4DraftLmHead.weightType;
                if (independentHead) weight.weight.erase(QwenDFlashCheckpointHead);
            } else if (independentHead) {
                weight.weight.erase("lm_head.weight");
                auto node = weight.weight.extract(QwenDFlashCheckpointHead);
                node.key() = node.mapped().name = "lm_head.weight";
                weight.weight.insert(std::move(node));
            } else {
                Data &owned = weight["lm_head.weight"];
                owned = Data();
                owned.CopyFrom(parentHead);
                owned.blockK = parentHead.blockK;
                owned.blockM = parentHead.blockM;
                owned.scales = parentHead.scales;
                owned.ToDevice(CUDA, {device}, true);
            }
            if (!independentHead && wasCpu) {
                parentHead.ToDevice(CPU);
            }
        }
        bound = true;
    }

    inline void QwenDFlashRuntime::BindEmbedding(ModelRuntime &target, int device, const Data *peerHead) {
        const std::string name = language_prefix + "embed_tokens.weight";
        Data &owner = target.weight.weight.at(name);
        if (IsDSpine2()) {
            Q4CudaSetDevice(device);
            spine->bindTarget(owner, target.weight.weight.at("lm_head.weight"), peerHead);
            return;
        }
        // Host TP ranks borrow the same table. Moving a rank's view to
        // CUDA can release the CPU storage still used by its peers.
        const bool hostLookup = owner.lockInCPU || GetLowMemMode() ||
            (!GetCudaEmbedding() && !owner.IsMappedCudaEmbedding());
        const bool peerCuda = !hostLookup && owner.dataDevice == CUDA && owner.cudaData != nullptr &&
            !owner.dataDeviceIds.empty() && owner.dataDeviceIds[0] != device;
        if (!peerCuda) {
            owner.ToDevice(hostLookup ? CPU : CUDA, {device}, true);
        }
        Data &view = weight[name];
        view = Data();
        view.FakeFrom(owner, 0);
        view.Resize(owner.dims);
        view.name = name;
        view.weightType = owner.weightType;
        view.lockInCPU = hostLookup;
    }

    inline void QwenDFlashRuntime::SetPrecomputedAllKv(QwenDFlashSession &session, const Data &allKv, int rows) const {
        auto &dst = session.proposal.precomputedAllKv;
        if (!dst.cudaDataBorrowed) dst.FreeSpace();
        dst.dataType = allKv.dataType;
        dst.UpdateUnitSize();
        dst.dataDevice = CUDA;
        dst.dataDeviceIds = allKv.dataDeviceIds;
        dst.dims = allKv.dims;
        dst.strides = allKv.strides;
        dst.expansionDims = allKv.expansionDims;
        dst.expansionSize = allKv.expansionSize;
        dst.expansionBytes = allKv.expansionBytes;
        dst.cudaData = allKv.cudaData;
        dst.cudaDataBorrowed = true;
        dst.multiDeviceData = false;
        session.proposal.precomputedRows = rows;
        session.proposal.hasPrecomputedAllKv = true;
    }

    inline void QwenDFlashRuntime::ClearPrecomputedAllKv(QwenDFlashSession &session) const {
        session.proposal.hasPrecomputedAllKv = false;
        session.proposal.precomputedRows = 0;
    }

    inline std::vector<int> QwenDFlashRuntime::Advance(ModelRuntime &target, QwenDFlashSession &session,
            int committed, int anchor, const GenerationConfig &config, bool allowDeviceProposal) {
        Q4Check(!session.features.empty() && session.features.front().dataDevice == CUDA,
                        "DFlash requires captured CUDA attention inputs.");
        const int device = session.features.front().dataDeviceIds.empty() ? Q4CudaGetDevice() :
            session.features.front().dataDeviceIds.front();
        EnsureBound(target, device);
        if (IsDSpine2()) {
            auto &q = session.proposal;
            q.committedTokens += committed;
            const int width = std::max(0, std::min(Lookahead(), max_positions - q.committedTokens - 1));
            spine->advance(*session.spine, session.features, committed, anchor, width, config,
                           q.proposalTokens, q.proposalCandidateIds, q.proposalCandidateProbs);
            session.features.clear();
            return q.proposalTokens;
        }
        AppendDFlashTargetHidden(device, committed, session.proposal, session.features);
        session.features.clear();
        if (anchor >= 0) return RunDFlashDraft(device, {device}, anchor, config, session.proposal, allowDeviceProposal);
        return {};
    }

    inline int QwenDFlashRuntime::AppendBatch(ModelRuntime &target,
            const std::vector<QwenDFlashSession*> &sessions,
            const std::vector<int> &committed) {
        Q4Check(!sessions.empty() && sessions.size() == committed.size(),
                        "DFlash batch append input mismatch.");
        Q4Check(!sessions[0]->features.empty() && sessions[0]->features.front().dataDevice == CUDA,
                        "DFlash batch append requires captured CUDA attention inputs.");
        const int device = sessions[0]->features.front().dataDeviceIds.empty() ? Q4CudaGetDevice() :
            sessions[0]->features.front().dataDeviceIds.front();
        EnsureBound(target, device);
        if (!(dflashWeightsPrepared && dflashWeightsPreparedDevice == device && dflashTpBackboneDecisionMade)) {
            PrepareDFlashWeightsForDevice(device);
        }
        const size_t batch = sessions.size();
        const size_t numFeat = dflashTargetLayerIds.size();
        bool packed = false;
        if (batch >= 1 && numFeat > 0) {
            bool contiguous = true;
            std::vector<int> offsets(batch, 0);
            int totalRows = 0;
            DataType featType = DataType::FLOAT32;
            for (size_t b = 0; b < batch && contiguous; ++b) {
                if (sessions[b]->features.size() != numFeat) { contiguous = false; break; }
                const auto &f0 = sessions[b]->features[0];
                if (f0.dataDevice != CUDA || !f0.cudaData || f0.dims.size() != 3 ||
                    f0.dims[0] != 1 || f0.dims[2] != embed_dim) { contiguous = false; break; }
                if (b == 0) featType = f0.dataType;
                offsets[b] = totalRows;
                totalRows += f0.dims[1];
            }
            const size_t elemBytes = (featType == DataType::FLOAT16 || featType == DataType::BFLOAT16) ? 2 : 0;
            if (contiguous && elemBytes > 0 && totalRows > 0) {
                for (size_t f = 0; f < numFeat && contiguous; ++f) {
                    const uint8_t *basePtr = static_cast<const uint8_t*>(sessions[0]->features[f].cudaData);
                    for (size_t b = 0; b < batch; ++b) {
                        const auto &df = sessions[b]->features[f];
                        const int devB = df.dataDeviceIds.empty() ? device : df.dataDeviceIds.front();
                        const uint8_t *expectPtr = basePtr + size_t(offsets[b]) * embed_dim * elemBytes;
                        if (df.dataDevice != CUDA || df.dataType != featType || devB != device ||
                            df.cudaData != expectPtr || df.dims.size() != 3 || df.dims[0] != 1 ||
                            df.dims[2] != embed_dim || df.strides.size() != 3 ||
                            df.strides[1] != size_t(embed_dim) || df.strides[2] != 1) {
                            contiguous = false;
                            break;
                        }
                    }
                }
            } else {
                contiguous = false;
            }
            if (contiguous) {
                bool allPre = sessions[0]->proposal.hasPrecomputedAllKv &&
                    sessions[0]->proposal.precomputedRows == totalRows &&
                    sessions[0]->proposal.precomputedAllKv.cudaData != nullptr;
                for (size_t b = 1; b < batch && allPre; ++b) {
                    if (!sessions[b]->proposal.hasPrecomputedAllKv ||
                        sessions[b]->proposal.precomputedRows != totalRows ||
                        sessions[b]->proposal.precomputedAllKv.cudaData != sessions[0]->proposal.precomputedAllKv.cudaData) {
                        allPre = false;
                    }
                }
                if (allPre) {
                    std::vector<DFlashContext*> contexts(batch);
                    for (size_t b = 0; b < batch; ++b) contexts[b] = &sessions[b]->proposal;
                    packed = AppendDFlashPrecomputedBatch(device, offsets, committed, contexts,
                        sessions[0]->proposal.precomputedAllKv);
                    for (size_t b = 0; b < batch; ++b) {
                        sessions[b]->proposal.hasPrecomputedAllKv = false;
                        sessions[b]->proposal.precomputedRows = 0;
                    }
                }
            }
            if (contiguous && !packed) {
                speculativeDFlashHiddenStates.clear();
                speculativeDFlashHiddenStates.resize(numFeat);
                for (size_t f = 0; f < numFeat; ++f) {
                    auto &view = speculativeDFlashHiddenStates[f];
                    const auto &src0 = sessions[0]->features[f];
                    view.dataType = featType;
                    view.UpdateUnitSize();
                    view.dataDevice = CUDA;
                    view.dataDeviceIds = {device};
                    view.dims = {1, totalRows, embed_dim};
                    view.strides = {size_t(totalRows) * embed_dim, size_t(embed_dim), 1};
                    view.expansionDims = view.dims;
                    view.expansionSize = size_t(totalRows) * embed_dim;
                    view.expansionBytes = view.expansionSize * elemBytes;
                    view.cudaData = src0.cudaData;
                    view.cudaDataBorrowed = true;
                    view.multiDeviceData = false;
                }
                std::vector<DFlashContext*> contexts(batch);
                for (size_t b = 0; b < batch; ++b) contexts[b] = &sessions[b]->proposal;
                Data packet, combined;
                packed = GatherDFlashAcceptedHidden(device, offsets, committed, contexts, packet, combined);
                speculativeDFlashHiddenStates.clear();
                if (packed) {
                    AppendDFlashAcceptedBatch(device, committed, contexts, packet, combined);
                }
            }
        }
        if (!packed) {
            for (size_t b = 0; b < batch; ++b) {
                AppendDFlashTargetHidden(device, committed[b], sessions[b]->proposal, sessions[b]->features);
            }
        }
        for (size_t b = 0; b < batch; ++b) sessions[b]->features.clear();
        return device;
    }

    inline std::vector<std::vector<int>> QwenDFlashRuntime::DraftBatch(ModelRuntime &target, int device,
            const std::vector<QwenDFlashSession*> &sessions,
            const std::vector<int> &anchors,
            const std::vector<const GenerationConfig*> &configs,
            DraftBatchAsync *asyncOut) {
        if (sessions.empty()) return {};
        EnsureBound(target, device);
        std::vector<DFlashContext*> contexts(sessions.size());
        for (size_t b = 0; b < sessions.size(); ++b) contexts[b] = &sessions[b]->proposal;
        const std::vector<int> draftDevs =
            (dflashTpPairedMlpPrepared && boundTpDevices.size() > 1) ? boundTpDevices : std::vector<int>{device};
        return RunDFlashDraftBatch(device, draftDevs, anchors, configs, contexts, asyncOut);
    }

    inline std::vector<std::vector<int>> QwenDFlashRuntime::FinishDraftBatch(DraftBatchAsync &state) {
        return FinishDFlashDraftBatchAsync(state);
    }

    inline QwenDFlashRuntime::HostProposal QwenDFlashRuntime::ReadHostProposal(
            const QwenDFlashSession &session, const std::vector<int> &targetInputs) const {
        const int count = int(targetInputs.size()) - 1;
        const auto pv = PendingProposal(session);
        if (pv.pending) {
            Q4Check(count > 0 && pv.slots >= count && pv.topK == dflashSelectorTopK &&
                pv.hostTokens && pv.hostIds && pv.hostProbs && pv.readyEvent,
                "DFlash pending proposal is incomplete.");
            // Both sparse and dense verification may read proposal probabilities on the host.
            Q4CudaEventSynchronize(pv.readyEvent);
            return {pv.hostTokens, pv.hostIds, pv.hostProbs};
        }
        const auto &q = session.proposal;
        Q4Check(count > 0 && q.proposalTokens.size() >= size_t(count) &&
            std::equal(q.proposalTokens.begin(), q.proposalTokens.begin() + count, targetInputs.begin() + 1) &&
            q.proposalCandidateIds.size() >= size_t(count) * dflashSelectorTopK &&
            q.proposalCandidateProbs.size() >= size_t(count) * dflashSelectorTopK,
            "DFlash proposal probabilities are missing.");
        return {q.proposalTokens.data(), q.proposalCandidateIds.data(), q.proposalCandidateProbs.data()};
    }

    inline void QwenDFlashRuntime::Verify(const QwenDFlashSession &session, Data &logits,
            const std::vector<int> &targetInputs, const GenerationConfig &config, std::vector<int> &output,
            std::vector<unsigned char> &accepted) {
        const int rows = int(targetInputs.size()), count = rows - 1;
        const auto proposal = ReadHostProposal(session, targetInputs);
        const std::vector<float> temps(rows, config.temperature), ps(rows, config.top_p);
        const std::vector<int> ks(rows, config.top_k);
        int length = 0;
        output.resize(rows);
        Q4Check(Q4CudaDFlashRejectionSampling((float*)logits.cudaData, temps.data(), ks.data(), ps.data(),
            proposal.tokens, proposal.ids, proposal.probs, output.data(), &length,
            1, count, dflashSelectorTopK, logits.dims.back()) && length >= 0 && length <= count,
            "DFlash rejection sampling failed.");
        accepted.assign(count, 0);
        std::fill_n(accepted.begin(), length, 1);
    }

    inline void QwenDFlashRuntime::VerifyBatch(
            const std::vector<const QwenDFlashSession*> &sessions, Data &logits,
            const std::vector<const std::vector<int>*> &targetInputs,
            const std::vector<const GenerationConfig*> &configs,
            std::vector<std::vector<int>*> &outputs,
            std::vector<std::vector<unsigned char>*> &accepteds) {
        const int batch = int(sessions.size());
        Q4Check(batch > 0 && targetInputs.size() == size_t(batch) &&
                        configs.size() == size_t(batch) && outputs.size() == size_t(batch) &&
                        accepteds.size() == size_t(batch), "DFlash batch verify shape mismatch.");
        const int rows = int(targetInputs[0]->size());
        const int count = rows - 1;
        const int topK = dflashSelectorTopK;
        const int vocab = logits.dims.back();
        std::vector<float> temps(size_t(batch) * rows), ps(size_t(batch) * rows);
        std::vector<int> ks(size_t(batch) * rows);
        std::vector<int> draftToks(size_t(batch) * count);
        std::vector<int> candIds(size_t(batch) * count * topK);
        std::vector<float> candProbs(size_t(batch) * count * topK);
        for (int b = 0; b < batch; ++b) {
            Q4Check(int(targetInputs[b]->size()) == rows, "DFlash batch verify row mismatch.");
            const auto proposal = ReadHostProposal(*sessions[b], *targetInputs[b]);
            const int rowBase = b * rows;
            for (int r = 0; r < rows; ++r) {
                temps[rowBase + r] = configs[b]->temperature;
                ks[rowBase + r] = configs[b]->top_k;
                ps[rowBase + r] = configs[b]->top_p;
            }
            std::memcpy(draftToks.data() + size_t(b) * count, proposal.tokens, size_t(count) * sizeof(int));
            std::memcpy(candIds.data() + size_t(b) * count * topK, proposal.ids,
                        size_t(count) * topK * sizeof(int));
            std::memcpy(candProbs.data() + size_t(b) * count * topK, proposal.probs,
                        size_t(count) * topK * sizeof(float));
        }
        std::vector<int> allOut(size_t(batch) * rows, -1);
        std::vector<int> lengths(batch, 0);
        Q4Check(Q4CudaDFlashRejectionSampling((float*)logits.cudaData,
            temps.data(), ks.data(), ps.data(), draftToks.data(), candIds.data(), candProbs.data(),
            allOut.data(), lengths.data(), batch, count, topK, vocab),
            "DFlash batch rejection sampling failed.");
        for (int b = 0; b < batch; ++b) {
            Q4Check(lengths[b] >= 0 && lengths[b] <= count,
                            "DFlash batch rejection sampling invalid accepted length.");
            outputs[b]->assign(allOut.begin() + size_t(b) * rows, allOut.begin() + size_t(b + 1) * rows);
            accepteds[b]->assign(count, 0);
            std::fill_n(accepteds[b]->begin(), lengths[b], 1);
        }
    }
}
