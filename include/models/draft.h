#pragma once
#include "basellm.h"
#include "devices/cuda/fastllm-dflash-graph.h"
#include "cmath"
#include "utils/persistent_worker_group.h"

#include <array>
#include <atomic>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

namespace fastllm {
    inline bool Qwen35DFlashDraftFitsContext(
            int maxPositions, int checkpointBlockSize,
            int64_t committedTokens) {
        // The checkpoint always evaluates its full trained block, even when
        // the runtime exposes fewer draft slots. Rotary therefore needs room
        // for checkpointBlockSize positions, not only the visible drafts.
        return committedTokens >= 0 &&
            checkpointBlockSize > 0 &&
            maxPositions >= committedTokens &&
            checkpointBlockSize <= maxPositions - committedTokens;
    }

    class CudaWorkspace;
    int Qwen35ConfiguredMtpDrafts();
    int Qwen35MtpProfileInterval();
    inline constexpr char QwenDFlashCheckpointHead[] = "dflash.source_lm_head.weight";
    struct Qwen35DFlashDeviceProposal;
    struct DFlashDeviceProposalView {
        const void *tokensCuda = nullptr;
        const int *hostTokens = nullptr;
        const int *hostIds = nullptr;
        const float *hostProbs = nullptr;
        void *readyEvent = nullptr;
        int slots = 0;
        int topK = 0;
        bool pending = false;
    };
    struct Qwen35DFlashBatchReadback;
    struct Qwen35VisionTPState;
    struct Qwen35DFlashTpMlpWorkspace;


    class DraftWeights {
    public:
        WeightMap weight;
        int maxBatch = -1;
        std::vector<int> boundTpDevices;
        std::vector<Data> speculativeDFlashHiddenStates;
        std::atomic<bool> threadTpWeightsPrepared{false};
        std::vector<int> threadTpPreparedDevices;
        std::map<int,std::vector<std::pair<int,int>>> threadTpLmHeadScheme;
        PersistentWorkerGroup threadTpWorkerGroup;
        std::unordered_map<std::string,Data> threadTpEmptyBiases;
        Data &GetThreadTensorParallelBias(const std::string &name);
        std::vector<WeightMergeRule> weightMergeRules;
        int embed_dim = 0, block_cnt = 0, max_positions = 0;
        DataType dataType = FLOAT16;
        inline static const std::string language_prefix = "model.language_model.";
        std::map<std::string, std::vector<std::pair<std::string,DataType>>>
            GetTensorMap(const std::vector<std::string> &tensorNames);
        long long DFlashCacheBytes(int chunkRows) const;
        long long DFlashWindowReserveBytes(int batch, int chunkRows) const;
        struct DFlashContext {
            std::shared_ptr<Qwen35DFlashDeviceProposal> deviceProposal;
            std::shared_ptr<Qwen35DFlashBatchReadback> batchReadback;
            int readbackRow = 0;
            int committedTokens = 0;
            std::vector <std::pair <Data, Data> > draftKeyValues;
            std::vector <int> proposalTokens;
            std::vector <int> proposalCandidateIds;
            std::vector <float> proposalCandidateProbs;
            Data precomputedAllKv;
            int precomputedRows = 0;
            bool hasPrecomputedAllKv = false;
        };
        bool dflashEnabled = false;
        bool dflashWeightsPrepared = false;
        Data dflashNvfp4DraftLmHead;
        // External drafts may borrow the target head or own a head prepared from the checkpoint.
        Data *dflashTargetLmHead = nullptr;
        Data &DFlashLmHead() {
            return dflashTargetLmHead ? *dflashTargetLmHead : weight["lm_head.weight"];
        }
        std::unordered_map<int, Data> dflashDraftLmHeads;
        struct DFlashPeerHeadCache;
        std::shared_ptr<DFlashPeerHeadCache> dflashPeerHeadCache;
        bool dflashTpPeerHeadActive = false;
        bool dflashSplitPeerReady = false;
        bool dflashSplitPeersLaunched = false;
        void *dflashSplitPeerExecs[8] = {};
        void *dflashSplitPeerStreams[8] = {};
        void *dflashSplitPeerStartEvs[8] = {};
        void *dflashSplitPeerL0DoneEvs[8] = {};
        // Logical IDs only: aligned duplicate rows are removed before top-k.
        std::unordered_map<int, std::vector<int>> dflashDraftTokenIds;
        std::unordered_map<std::string, Data> dflashNvfp4ViewWeights;
        int dflashWeightsPreparedDevice = -1;
        bool dflashTpBackboneDecisionMade = false;
        bool dflashTpBackbonePrepared = false;
        bool dflashTpPairedMlpPrepared = false;
        std::vector<int> dflashTpPreparedDevices;
        std::map<int, int> dflashTpPreparedRatios;
        int dflashCheckpointBlockSize = 0;
        int dflashRuntimeBlockSize = 0;
        int dflashLayers = 0;
        int dflashHeads = 0;
        int dflashKvHeads = 0;
        int dflashHeadDim = 0;
        int dflashIntermediateSize = 0;
        int dflashMaskTokenId = -1;
        int dflashConvGroupSize = 0;
        int dflashConvKernelSize = 0;
        int dflashSelectorRank = 0;
        int dflashSelectorTopK = 0;
        std::mutex dflashProposalMutex;
        std::vector<std::shared_ptr<Qwen35DFlashDeviceProposal>> dflashProposalSlots;
        void ReserveDFlashProposalSlots(int device, int count);
        int dflashSlidingWindow = 0;
        float dflashRmsNormEps = 1e-6f;
        float dflashRopeTheta = 10000000.0f;
        std::vector <int> dflashTargetLayerIds;
        Data dflashRopeInvFreq;
        float dflashRopeInvFreqTheta = 0.0f;
        void ConfigureDFlash(int block);
        void AppendDFlashTargetHidden(int device, int tokens, DFlashContext &context,
                                      std::vector<Data> &features);
        bool PrepareDFlashPrecomputeScratch(int device, int rows,
                                            Data &scComb, Data &scProj, Data &scProjBf16,
                                            Data &scCtx, Data &scHalf, Data &scAllKvFp16,
                                            Data &outAllKv);
        bool PrepareDFlashSm70Tp4Fc(int device, const void **peerShards);
        bool PrecomputeDFlashTargetAllKv(int device, int rows,
                                         std::vector<Data> &features,
                                         Data &scComb, Data &scProj, Data &scProjBf16,
                                         Data &scCtx, Data &scHalf, Data &scAllKvFp16,
                                         Data &outAllKv,
                                         bool tp4FcSharded = false);
        bool HasDFlashWeights() const;
        int DFlashDraftsPerStep() const;
        // Borrowed for the lifetime of the sealed, single-device scheduler.
        void *PrepareReplayProposal(DFlashContext &context, void *&packet);
        void PrepareDFlashWeightsForDevice(int device);
        void PrepareDFlashBackboneTensorParallelWeights(int device);
        bool PrepareDFlashDraftShortlist(const std::vector<int> &devices);
        void MapDFlashShortlistCandidates(Data &candidates) const;
        void RunDFlashLmHead(int device, Data &input, Data &originalHead, const Data &bias, Data &output,
                            bool useShortlist = false);
        void RunDFlashLinear(Data &input, Data &weight, const Data &bias, Data &output, Data *halfInputScratch = nullptr);
        void RunDFlashGateupLinear(int device, Data &input,
                                   Data &linearWeight, Data &output);
        bool RunDFlashTensorParallelMlp(int device, Data &input,
                                       Data &gateupWeight,
                                       Data &downWeight, Data &output,
                                       Qwen35DFlashTpMlpWorkspace *workspace = nullptr);
        void RunDFlashDynamicConvolutionFallback(
                const Data &source, Data &dynamicProjection,
                Data &baseKernel, int side, int blockSize, Data &output);
        std::vector<int> SelectDFlashDraftTokens(
                const float *candidateTopK, const float *selectorHidden,
                int anchorToken, const GenerationConfig &generationConfig,
                DFlashContext &context);
        void PrepareDFlashRotary(int device);
        void AppendDFlashTargetHidden(int device, int tokens,
                                      DFlashContext &context);
        bool GatherDFlashAcceptedHidden(int device, const std::vector<int> &offsets,
                const std::vector<int> &lengths, const std::vector<DFlashContext*> &contexts,
                Data &packet, Data &combined);
        void AppendDFlashAcceptedBatch(int device, const std::vector<int> &lengths,
                const std::vector<DFlashContext*> &contexts, Data &packet, Data &combined);
        bool AppendDFlashPrecomputedBatch(int device, const std::vector<int> &offsets,
                const std::vector<int> &lengths, const std::vector<DFlashContext*> &contexts,
                const Data &precomputedAllKv);
        void FinishDFlashAppend(DFlashContext &context, int tokens);
        std::vector<int> RunDFlashDraft(int device,
                                       const std::vector<int> &devices,
                                       int anchorToken,
                                       const GenerationConfig &generationConfig,
                                       DFlashContext &context, bool allowDeviceProposal = false);
        DFlashDeviceProposalView GetDFlashDeviceProposalView(const DFlashContext &context) const;
        void ClearDFlashDeviceProposalPending(DFlashContext &context) const;
        void MaterializeDFlashDeviceProposal(DFlashContext &context, std::vector<int> &outTokens) const;
        struct DFlashDraftBatchAsync {
            bool active = false;
            int device = -1;
            int batch = 0;
            int slots = 0;
            int topK = 0;
            const void *resultsCuda = nullptr;
            const int *pinnedHost = nullptr;
            void *doneEvent = nullptr;
            std::vector<DFlashContext*> contexts;
        };
        std::vector<std::vector<int> > RunDFlashDraftBatch(
                int device, const std::vector<int> &devices,
                const std::vector<int> &anchorTokens,
                const std::vector<const GenerationConfig*> &generationConfigs,
                const std::vector<DFlashContext*> &contexts,
                DFlashDraftBatchAsync *asyncOut = nullptr);
        void PrepareDFlashTp2DraftHeads(
                const std::vector<int> &devices,
                const std::vector<Data*> &lmHeadShards);
        int DFlashTp2HeadRows(int device) const;
        void LaunchDFlashTp2PeerDraftHead(int peerDevice, int rows);
        bool HasDFlashSplitPeerDraftReady() const { return dflashSplitPeerReady; }
        void LaunchDFlashSplitPeerDraftRank(int peerDevice);
        void *GetDFlashSplitPeerL0DoneEvent(int peerDevice) const {
            return (peerDevice >= 0 && peerDevice < 8) ? dflashSplitPeerL0DoneEvs[peerDevice] : nullptr;
        }
        void RunDFlashTp2HostDraftHead(
                int device, Data &slotHidden, int rows, bool inGraph, bool peerActive,
                Data &candidateTopK, const std::function<void()> &onRank0AfterHead);
        std::vector<std::vector<int> > FinishDFlashDraftBatchAsync(DFlashDraftBatchAsync &state);
        void SetDFlashBatchPendingProposals(const DFlashDraftBatchAsync &state) const;

    };
}
