#pragma once
#include "parallel/prefill_combine.h"

#include "cuda_common.cuh"

extern "C" {
bool Q4CudaQuantizeActivationGroup32(const q4core::Data &input, q4core::Data &output);

bool Q4CudaPrepareScaledMoeDownInput(
                              const q4core::Data &gateUp,
                              q4core::Data &downInput,
                              const float *routeScales,
                              float swigluLimit,
                              bool quantize, int activationQuantBlock = 128);

bool Q4CudaHalfMergeMOEInt4GroupMarlinIndexed(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &activation, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk);
bool Q4CudaMergeMOENVFP4E4M3MarlinIndexed(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &activation, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk);
bool Q4CudaMergeMOENVFP4E4M3MarlinIndexedClamped(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &activation, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk, float swigluLimit);
// Below this crossover the expert backend can select a small-batch kernel
// that consumes the original activation. Keep its input and dispatch intact.
inline bool Q4CudaCanShareMarlinPrefillInput(q4core::Data *const *weights, int count, uint64_t routes) {
    return weights && count >= 4 && count % 2 == 0 && !weights[0] && !weights[1] && weights[2] &&
        weights[2]->dataType == q4core::NVFP4_BLOCK_16_E4M3 && routes > uint64_t(count / 2 - 1) * 16;
}
bool Q4CudaTryMarlinPrefillAddShared(const q4core::Data &input, const q4core::Data &index,
        const q4core::Data &score, const q4core::Data &shared, q4core::Data &output,
        q4core::Data &gateUp, q4core::Data &middle, q4core::Data **weights, int count, bool bf16Output = false,
        const q4core::Data *sharedGate = nullptr);
bool Q4CudaTryMarlinPrefillAddSharedTyped(const q4core::Data &input, const q4core::Data &index,
        const q4core::Data &score, const q4core::Data &shared, q4core::Data &output,
        q4core::Data &gateUp, q4core::Data &middle, q4core::Data **weights, int count, q4core::DataType outputType,
        const q4core::Data *sharedGate);
inline bool Q4CudaCanShareSm70PrefillInput(q4core::Data *const *weights, int count, uint64_t routes) {
    return weights && count >= 4 && count % 2 == 0 && !weights[0] && !weights[1] && weights[2] && weights[3] &&
        ((weights[2]->dataType == q4core::NVFP4_BLOCK_16_S884 && weights[3]->dataType == q4core::NVFP4_BLOCK_16_S884) ||
         (weights[2]->dataType == q4core::NVFP4_BLOCK_16_S884_E4M3 && weights[3]->dataType == q4core::NVFP4_BLOCK_16_S884_E4M3)) &&
        routes > 256;
}
bool Q4CudaTrySm70PrefillAddSharedTyped(const q4core::Data &input, const q4core::Data &index,
        const q4core::Data &score, const q4core::Data &shared, q4core::Data &output,
        q4core::Data &gateUp, q4core::Data &middle, q4core::Data **weights, int count, q4core::DataType outputType,
        const q4core::Data *sharedGate);
bool Q4CudaTrySm70DecodeAddShared(
        const q4core::Data &input, const q4core::Data &index,
        const q4core::Data &score, const q4core::Data &shared,
        q4core::Data &output, q4core::Data &gateUp, q4core::Data &middle,
        q4core::Data &metadata, q4core::Data **weights, int count,
        int parallelJoinLayer, bool fp16Output);
bool Q4CudaTryMarlinPrefillCombineRows(const q4core::Data &input, const q4core::Data &index,
        const q4core::Data &score, const q4core::Data &shared, q4core::Data &output,
        q4core::Data &gateUp, q4core::Data &middle, q4core::Data **weights, int count, q4core::DataType outputType,
        const q4core::Data *sharedGate, q4core::TpPrefillCombine *combine);
// Independent BF16 rows preserve the batch-1 Marlin reduction schedule.
// Returns false before launching when the shape cannot share bounded scratch.
bool Q4CudaMergeMOENVFP4E4M3MarlinRows(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &activation, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk);
bool Q4CudaSwigluClamped(
        const q4core::Data &input, float limit, q4core::Data &output);
// Model-facing interface for the opt-in GPU expert cache. Preparation validates
// compact GGUF, NVFP4 or FP8 SwiGLU weights behind this format-independent interface.
struct Q4CudaMoeCacheLayer {
    q4core::Data *const *weights = nullptr;
    int weightsBatch = 0;
    // Opt in explicitly: V4.1 applies scores before FP8 block-32 activation
    // quantization and requires BF16 rounding at both projections.
    bool deepSeekV41 = false;
    float swigluLimit = 0.0f;
    // GLM: BF16 projections, scores before block-128 FP8 down activation,
    // without V4.1's block-32 quantization of the incoming activation.
    bool glm5 = false;
    // PP cache placement only; -1 permits every device. Expert-distributed
    // execution supplies its own ownership and does not use this restriction.
    int cacheDevice = -1;
    bool qwen38FlashNext = false; // Explicit caller profile; Standard arithmetic.
    bool standardFp8Graph = false; // Opt in to FP32 routed FP8 decode and verification.
};
// One anchor plus up to eight speculative tokens. Larger prefill batches
// keep using the configured MoE backend.
constexpr int FASTQ4_CUDA_MOE_CACHE_MAX_BATCH = 9;
// Packed FP8 expert parallelism has independent metadata and scratch.
// Do not enlarge the fixed-size native decode graphs for other formats.
constexpr int FASTQ4_CUDA_MOE_FP8_EP_MAX_ROWS = 32;

// A registered NUMA table may expose packed rows instead of its original
// block scales. The EP backend checks the registered layout before launch.
inline bool Q4CudaMoePackedFp8Candidate(const std::vector<q4core::Data *> &weights) {
    if (weights.size() < 4 || !weights[2] || !weights[3]) return false;
    const auto &gate = *weights[2], &down = *weights[3];
    const auto type = gate.dataType;
    return type == down.dataType && (type == q4core::FP8_E4M3_BLOCK_128 || type == q4core::FP8_E4M3) &&
        gate.dims.size() == 2 && down.dims.size() == 2 &&
        gate.dims[1] > 0 && down.dims[1] > 0 && gate.dims[1] % 256 == 0 && down.dims[1] % 256 == 0;
}

// Startup only, once warmup users have quiesced and before serving graphs.
bool Q4CudaAllocateMoePages(q4core::PagedCacheManager &pool);
void Q4CudaShareMoePages(const q4core::WeightMap &weights,
                             const std::vector<q4core::PagedCacheManager *> &pools);
void Q4CudaGrowMoeCache(const std::vector<std::vector<q4core::Data *>> &weights,
                            int device, uint64_t extraBytes, uint64_t headroom);
bool Q4CudaMoeCacheRequested();
// With a registration callback, retain only original metadata and borrow the
// registered pinned NUMA weights through byte-layout views. No duplicate
// host weight snapshot is made, including during preparation. The callback
// must not reenter cache APIs. Unsupported layouts or failed registration
// leave no published cache; the configured MoE backend remains usable.
// Borrowed shards must remain alive and unchanged until cache release.
// Without a callback, snapshot the host weights for the ordinary CUDA cache.
// allowStreaming permits a zero resident-cache budget when a registered NUMA
// backend can execute misses with temporary GPU uploads. It requires a callback.
bool Q4CudaPrepareMoeCache(
        const Q4CudaMoeCacheLayer *layers, int layerCount,
        const std::function<void()> &registerNumaWeights = {}, bool allowStreaming = false);
// Explicit subgroup reservations remain inside the model's per-device budget.
// Fully resident groups fail if their executing device cannot hold every record.
bool Q4CudaPrepareMoeCacheWithBudgets(
        const Q4CudaMoeCacheLayer *layers, int layerCount,
        const std::function<void()> &registerNumaWeights, bool allowStreaming,
        const std::map<int, uint64_t> &deviceBudgets, bool fullyResident);
bool Q4CudaMoeCacheIsQwen38(q4core::Data **weights, int weightsBatch);
bool Q4CudaCanRunMoeCache(
        q4core::Data **weights, int weightsBatch);

// Snapshot of canonical or native shared expert records on this GPU.
// create permits lazy allocation of a prepared cache; no admission/eviction
// is performed. The caller must finish
// using these pointers before the next decode/cache mutation or cache release.
struct Q4CudaMoePrefillResidents {
    std::vector<const void *> weights; // gate/down pairs, zero-based expert IDs
    int weightType = -1;
    int gateType = -1, downType = -1, hidden = 0, inter = 0;
    int ownerRank = 0, ownerCount = 1;
    bool nativeGlm = false; // GGUF grouped backend math compatibility
    bool nativeGGUF = false; // Preserve packed NUMA records; grouped prefill restores its working tiles.
    bool nativeWeights = false; // Directly consumed by existing host-prefill kernels.
    bool sharedWeights = false; // Native or losslessly restored NUMA layout.
};
bool Q4CudaGetMoePrefillResidents(q4core::Data **weights, int experts,
                                  Q4CudaMoePrefillResidents &view, bool create = false);

// Reservations exclude all currently active resident experts. Compatible layouts
// upload directly into these gate/down destinations; other native NUMA uploads
// use StoreMoePrefillExpert. Publish after both projections are ready on the same
// stream. The model serializes calls on each device.
struct Q4CudaMoePrefillPlan {
    std::vector<void *> weights;
    std::vector<int> keys, slots;
    // Count host transfers only. Slot relocation and reuse stay on the GPU.
    uint64_t uploadBytes = 0;
    void *cache = nullptr;
    int table = -1;
};
void Q4CudaPlanMoePrefill(q4core::Data **weights, int experts,
    const int32_t *indices, const float *scores, int rows, int topk,
    const std::unordered_set<int> &selected, Q4CudaMoePrefillPlan &plan);
void Q4CudaPublishMoePrefill(const Q4CudaMoePrefillPlan &plan);
// Retain an already-uploaded NUMA expert without uploading its weights again.
// The source tensors remain valid until the current compute stream completes.
void Q4CudaStoreMoePrefillExpert(const Q4CudaMoePrefillPlan &plan,
    int expert, const q4core::Data &gate, const q4core::Data &down);

struct Q4CudaMoeGGUFCacheView {
    const uint8_t *records;
    const int32_t *routeSlots;
    size_t recordStride, downOffset;
    int gateType, downType, hidden, inter;
    void *workspace = nullptr;
    size_t workspaceBytes = 0;
    const uint64_t *slotOffsets = nullptr;
    // Reuse the Q8_1 input prefix produced by an earlier call on this stream.
    // Only valid for the same input/shape and workspace within one MoE call.
    // Gate/down scratch may change; the input prefix must remain untouched.
    bool q8InputPrepared = false;
    bool preserveMissing = false; // A second sparse pass must retain resident results.
    // Optional compact list of active routes into the original [rows, topk]
    // batch. Input rows and perExpert destinations use this mapping; slots
    // and activation scratch use compact order. Entries must be distinct.
    const int32_t *routeMap = nullptr;
    int routeCount = 0;
    // Temporary DMA and whole-expert GLM cache records can retain NUMA's
    // cross-interleaved gate/up and R4 packing. -1 means canonical GGUF.
    int numaGateType = -1, numaDownType = -1;
    // Optional device table of separately allocated canonical records. Disk
    // caches can batch resident experts without copying them into one arena.
    const uint8_t *const *recordPointers = nullptr;
    // Optional device-side count for compact perExpert calls. routeCount is
    // the launch bound; only the first *activeRouteCount entries are read or
    // written. Keep this count and the routing arrays alive through replay.
    const int32_t *activeRouteCount = nullptr;
    // Immutable Q8_1 [rows, hidden] input shared by forked resident/miss
    // branches. The producer must precede both branches; gate scratch stays
    // private. Null retains this view's ordinary workspace/input preparation.
    const void *preparedQ8Input = nullptr;
    bool exactSubwarp = false; // Qwen verification; other callers retain warp kernels.
    float swigluLimit = 0.f;
};
bool Q4CudaMoeGGUFCacheNeedsPreparation(const q4core::Data &input,
    const Q4CudaMoeGGUFCacheView &view, int topk);
bool Q4CudaMoeGGUFPrepareQ8Input(const q4core::Data &input, void *destination, size_t bytes);
bool Q4CudaMoeGGUFCacheSupported(int type, int columns);
bool Q4CudaMoeGGUFCacheNumaSupported(int gateType, int downType,
    int hidden, int inter, int rows);
bool Q4CudaMoeGlm5GGUFCacheSupported(int gateType, int downType, int hidden, int inter);
bool Q4CudaMoeGlm5GGUFCacheNumaSupported(int gateType, int downType, int hidden, int inter);
// Canonical or supported NUMA IQ/K-quant records. Match GLM GGUF's Q8_K
// activations, asymmetric clamp, score placement and BF16 boundaries.
bool Q4CudaMoeGlm5GGUFCacheCompute(
        const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view,
        const float *scores, int topk, float swigluLimit, float *perExpert);
// Two-rank row TP: each record contains half the gate/up rows
// and half the down output rows. Gate activations must be all-gathered before
// the down stage; outputs retain full strides and original BF16 boundaries.
bool Q4CudaMoeGlm5GGUFTpStage(bool down, int rank,
        const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view, const float *scores,
        int topk, float swigluLimit, float *perExpert);
// GPU-only GLM GGUF experts; shares the scored cache arithmetic and keeps
// routing on CUDA. Long prefills are tiled with bounded scratch storage.
bool Q4CudaMergeMOEGlm5GGUFResident(
        const q4core::Data &input, q4core::Data &activation,
        q4core::Data &workspace, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk, float swigluLimit);
// V4.1 cache records borrow NUMA's cross-interleaved Q2_K/Q4_K R4 blocks.
// Input already has the model's block-32 FP8 boundary. Scores precede
// down-input quantization, and per-expert outputs are rounded to BF16.
bool Q4CudaMoeV41GGUFCacheCompute(
        const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view,
        const float *scores, int topk, float swigluLimit, float *perExpert);
// Q8_1 input/mid activations and per-expert down results, reused on one stream.
size_t Q4CudaMoeGGUFCacheWorkspaceBytes(int hidden, int inter);
size_t Q4CudaMoeGGUFCacheBatchWorkspaceBytes(int hidden, int inter, int rows, int topk);
// True when both stages support Q8 for single-token decode. Each supported
// stage can run independently for decode/verifier rows. Large prefill batches
// retain their existing grouped MMQ or legacy dispatch.
bool Q4CudaMoeGGUFCacheQ8Supported(int gateType, int downType, int hidden, int inter);
bool Q4CudaMoeGGUFCacheCompute(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &output, const Q4CudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert = nullptr);
// Gate weights are already ready on the calling stream. Down weights may
// still be uploading; optional timing events exclude that wait from compute.
struct Q4CudaMoeStageEvents {
    // Keep this host-facing header independent of CUDA runtime types.
    void *downReady = nullptr, *gateDone = nullptr, *downStart = nullptr;
};
bool Q4CudaMoeGlm5GGUFCacheComputeStaged(
        const q4core::Data &input, q4core::Data &activation,
        const Q4CudaMoeGGUFCacheView &view,
        const float *scores, int topk, float swigluLimit, float *perExpert,
        const Q4CudaMoeStageEvents &events);
bool Q4CudaMoeGGUFCacheComputeStaged(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &output, const Q4CudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert,
        const Q4CudaMoeStageEvents &events);
// perExpert, when provided, receives unweighted FP32 [rows, topk, hidden]
// results; missing route slots write zero. The caller owns the final reduction.
// Use the same fused kernels with immutable GPU weight pointers. Routing stays
// on CUDA; only a pointer table is uploaded, without copying/repacking weights.
// Accepts 1..32 rows with the decode kernels; larger batches use grouped MMQ
// when supported. Indices/scores are contiguous [rows, topk]. Decode rows
// retain the single-token expert order and rounding. Scratch is caller-owned.
bool Q4CudaMergeMOEGGUFResidentIndexed(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &workspace, q4core::Data &output,
        q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk);
// Invalidate pointer tables before any participating weight changes storage.
void Q4CudaReleaseMoeGGUFResident(const q4core::Data *weight);

// GPU route grouping and packed expert MMQ for prefill. Workspace sizing also
// checks type, shape and device support; zero leaves the ordinary path intact.
size_t Q4CudaMoeGGUFGroupedWorkspaceBytes(
    int gateType, int downType, int rows, int hidden, int inter,
    int experts, int topk, bool deepSeekV41 = false);
bool Q4CudaMoeGGUFGrouped(
    const q4core::Data &input, q4core::Data &gate, q4core::Data &output,
    const void *weightPointers, const int32_t *indices, const float *scores,
    void *workspace, int gateType, int downType, int hidden, int inter,
    int experts, int topk, bool deepSeekV41 = false, float swigluLimit = 0.0f);
// NUMA GPU-assisted prefill: reuse resident experts and stream the worker's
// misses through upload, layout restoration and grouped MMQ. Ordinary GGUF
// can retain uploaded weights in the cache; host weights stay immutable.
// Caller serializes and retains scratch on this GPU.
bool Q4CudaMergeMOEGGUFHost(const q4core::Data &input,
    q4core::Data &gate, q4core::Data &workspace, q4core::Data &output,
    q4core::Data **weights, int expertCount, const int32_t *indices,
    const float *scores, int topk, const std::unordered_set<int> &experts,
    bool crossSwiglu, bool deepSeekV4Mode = false, float swigluLimit = 0.0f,
    int activationQuantBlock = 128);
// Eager single-token decode: generic FP32 or explicitly registered V4.1
// BF16 math. Adapters execute disjoint CPU/CUDA subsets with shared scheduling.
bool Q4CudaCanRunMoeHybrid(q4core::Data **weights, int weightsBatch);
// Registered backend has a bounded, cache-aware multi-row implementation.
bool Q4CudaCanRunMoeHybridPrefill(q4core::Data **weights, int weightsBatch);
bool Q4CudaMoeCacheFullyResident(q4core::Data **weights, int weightsBatch);
// Optional single-token callback runs once after routing copies, never on
// rejection. It must not reenter the cache or alter its tensor allocations.
bool Q4CudaMergeMOEHybrid(const q4core::Data &input,
        const q4core::Data &index, const q4core::Data &score,
        q4core::Data &output, q4core::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &launchParallel = {});
// Cooperative eager decode/verify: every TP rank calls once with the same
// context and row count (up to FASTQ4_CUDA_MOE_CACHE_MAX_BATCH, or
// FASTQ4_CUDA_MOE_FP8_EP_MAX_ROWS for packed FP8).
// routingRank supplies routes and executes the single NUMA subset (default 0).
// Each GPU computes its resident experts (expert ID modulo rank count); the
// caller sums the returned rank-local contributions. Physical expert ownership
// stays fixed when a PP layer changes routingRank.
// Rejection is collective and precedes every launchParallel callback.
struct Q4CudaMoeExpertParallel;
struct Q4CudaMoeExpertParallelStats {
    uint64_t steps = 0, cpuRoutes = 0, multiGpuSteps = 0;
    std::vector<uint64_t> gpuRoutes, admissions;
    // gpuRoutes includes temporary uploads; the difference is streamed work.
    std::vector<uint64_t> residentRoutes;
};
// Capture the single-row routing readback after an established EP warmup.
// Buffers remain owned by state; callers must retain it for the graph lifetime.
bool Q4CudaMoeExpertParallelReadback(Q4CudaMoeExpertParallel &state, int rank,
        const q4core::Data &input, const q4core::Data &index, const q4core::Data &score);
bool Q4CudaMergeMOEExpertParallel(Q4CudaMoeExpertParallel &state, int rank,
        const q4core::Data &input, const q4core::Data &index, const q4core::Data &score,
        q4core::Data &output, q4core::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &launchParallel = {}, int routingRank = 0,
        bool preparedReadback = false);
bool Q4CudaCanRunMoeCacheSmallBatch(
        const q4core::Data &input, const q4core::Data &index,
        const q4core::Data &score, q4core::Data **weights,
        int weightsBatch, q4core::MoeGateType gateType);
void Q4CudaReleaseMoeCache(
        q4core::Data **weights, int weightsBatch);
bool Q4CudaMergeMOECache(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &output, q4core::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk);
// Slot pointer tables are device-resident and stable for the lifetime of a
// cache. Inputs/outputs are already allocated; this adapter only launches
// the existing indexed FP8 compute kernels on cudaStreamPerThread.
struct Q4CudaMoeFP8CacheView {
    q4core::DataType weightType;
    uint8_t **gateWeights;
    uint8_t **downWeights;
    float **gateScales;
    float **downScales;
    int gateBlockM, gateBlockK, downBlockM, downBlockK;
};
// Packed EP routes refer to the original token/Top-K positions, including
// repeated experts. The optional device count bounds padded graph launches.
bool Q4CudaMoeFP8CacheRoutes(
        const q4core::Data &input, q4core::Data &gate, const Q4CudaMoeFP8CacheView &view,
        const int32_t *slots, const int32_t *routes, int count, const int32_t *active,
        int topk, float *perExpert);
bool Q4CudaMoeFP8CacheCompute(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &output, const Q4CudaMoeFP8CacheView &view,
        const int32_t *slots, const float *scores, int topk,
        float *perExpert = nullptr);
bool Q4CudaMoeFP8CacheComputeStaged(
        const q4core::Data &input, q4core::Data &gateOutput,
        q4core::Data &output, const Q4CudaMoeFP8CacheView &view,
        const int32_t *slots, const float *scores, int topk, float *perExpert,
        const Q4CudaMoeStageEvents &events);
bool Q4CudaNVFP4E4M3GroupedMoeSupported(int device);
}

std::shared_ptr<Q4CudaMoeExpertParallel> Q4CudaCreateMoeExpertParallel(int ranks);
// Read only between calls, after all ranks have finished expert dispatch.
Q4CudaMoeExpertParallelStats Q4CudaGetMoeExpertParallelStats(
        const Q4CudaMoeExpertParallel &state);

// Exact small-batch FP32 activation / FP16 weight shared expert fusion.
bool Q4CudaQwen4SharedExpert(
    const q4core::Data &input, q4core::Data &gateUpWeight,
    q4core::Data &downWeight, q4core::Data &gateWeight,
    q4core::Data &gateUp, q4core::Data &hidden,
    q4core::Data &gate, q4core::Data &output);


// Snapshot completed GPU cache counters. values: hits, misses, payload bytes,
// slots, host records. Synchronizes the device; call outside timed inference.
extern "C" bool q4_moe_cuda_cache_stats(int device, uint64_t *values, bool reset);

bool Q4CudaTryNvfp4MarlinAddShared(
        const q4core::Data &input, const q4core::Data &index,
        const q4core::Data &score, const q4core::Data &shared,
        q4core::Data &output, q4core::Data &gateUp, q4core::Data &middle,
        q4core::Data **weights, int count,
        int parallelJoinLayer, bool fp16Output);

// One compact expert, arbitrary routed rows; FP32 per-route output retains
// GLM's BF16 boundaries and score placement. Enqueues on the calling stream.
bool Q4CudaGlm5DiskExpert(const q4core::Data &input, const q4core::Data &scores,
    const q4core::Data &gate, const q4core::Data &down, q4core::Data &activation,
    q4core::Data &output, float limit);

// Stream native NVFP4 records and reduce token-ordered BF16 expert outputs.
void Q4CudaPackDiskMxfp4(const void *source, void *destination,
    int rows, int columns, bool cross, void *stream);
void Q4CudaReduceDiskMxfp4(const void *values, float *sum,
    const int *indices, int rows, int columns);

// Only these two cache-owned projections may adopt the reversible layout.
// The enclosing disk cache lock protects their storage throughout this scope.
struct Q4CudaDiskMxfp4Scope {
    const q4core::Data *gate, *down;
    Q4CudaDiskMxfp4Scope *previous;
    Q4CudaDiskMxfp4Scope(const q4core::Data *gate, const q4core::Data *down);
    ~Q4CudaDiskMxfp4Scope();
    Q4CudaDiskMxfp4Scope(const Q4CudaDiskMxfp4Scope &) = delete;
    Q4CudaDiskMxfp4Scope &operator=(const Q4CudaDiskMxfp4Scope &) = delete;
};


// Return the owning cache only when a complete layer can use a native child
// at the requested row count. Equal non-null owners can share one launch.
void *Q4CudaNativeMoeGraphOwner(q4core::Data **weights, int count, int rows);
// Prepare optional expert plans before opening the parent graph memory pool.
// Unsupported formats and unavailable records keep their ordinary fallback.
bool Q4CudaGraphAppendChild(const void *child);
// Release only after all parent graphs and executables referencing this child.
void Q4CudaReleaseNativeMoeFullGraph(void *handle);

// Native single-GPU NUMA MoE child graph. The model keeps the source buffers
// and weight objects alive; the cache owns the returned handle and graph.
void *Q4CudaCreateNativeMoeFullGraph(const q4core::Data &input, const q4core::Data &index,
    const q4core::Data &score, q4core::Data &output, q4core::Data **weights, int weightsBatch,
    int layer, const void *sharedGraph, void **graph);
// Handles must follow the composed graph's sequential layer order. The
// exec must contain exactly these children; timed must match that exec.
// Queue ownership and CUDA launch are atomic with respect to the CPU
// dispatcher: a rejected launch leaves no pending CPU requests.
bool Q4CudaLaunchNativeMoeFullGraph(void *exec, void *const *handles, int count, bool timed = true);
bool Q4CudaCreateNativeMoeReplayGraph(void *graph, void *const *handles, int count, void **exec);
