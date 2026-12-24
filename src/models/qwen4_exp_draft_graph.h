#include <fastllm_runtime/paths.h>
#pragma once
#include "devices/cuda/moe_capture.h"
#include "qwen4_exp.h"
#include "qwen4_exp_graph.h"
#include "cuda_common.cuh"
#include "devices/cuda/cuda-graph-workspace.h"
#include "cuda-mtp.cuh"

namespace q4core {
    struct Qwen4ExpModel::MtpDraftCudaGraphState {
        struct Segment {
            flrt::paths::Recipe paths;
            bool warmed = false;
            bool captured = false;
            bool disabled = false;
            bool parallelRegionsUnavailable = false;
            int captureFailures = 0;
            int warmupHits = 0;
            void *graph = nullptr;
            void *exec = nullptr;
            std::vector<void*> reservedPointers;
            std::vector<size_t> allocationRequests;
            Q4CudaSplitKGraphCounters splitKCounters;
            std::vector<uint64_t> inputSignature;
            Data projectedHidden;
            Data attentionOutput;
            Data attentionInjection;
            // Stable inputs to the captured tail: attention outputs for
            // resident experts, or MoE outputs when host dispatch stays eager.
            Data tailHidden;
            Data tailInjection;
            Data tailBranchOutput;
            Data multiHidden;
            Data logits;
            Data greedyOutput;
            Data sourceHidden, sourceEmbeds, attentionInput;
        };

        struct FullSegment {
            DecodeCudaGraphState attention;
            Segment prefix, shared, tail;
            std::vector<uint64_t> signature;
            Data sourceHidden, sourceEmbeds, controlInputs, sourceTokenIds, afterAttention, mlpInput, mlpInjection;
            float *pinnedInputs = nullptr;
            size_t pinnedCapacity = 0;
            void *inputCopied = nullptr;
            ~FullSegment() {
                Qwen4CudaDeviceGuard guard(attention.device >= 0 ?
                    std::vector<int>{attention.device} : std::vector<int>{});
                if (inputCopied) {
                    Q4CudaEventSynchronize(inputCopied);
                    Q4CudaEventDestroy(inputCopied);
                }
                Q4CudaHostFree(pinnedInputs);
            }
            Data moeOutput, multiHidden, logits, greedy;
            MoEPrepared moe;
            HybridMoeGraph graph;
            bool unavailable = false;
        };
        std::map<std::pair<int, int>, std::unique_ptr<FullSegment>> fullSegments;
        std::mutex mutex;
        int device = -1;
        std::map<int, Segment> segments;

        void DestroySegment(Segment &segment) {
            if (segment.exec != nullptr) {
                Q4CudaGraphExecDestroy(segment.exec);
                segment.exec = nullptr;
            }
            if (segment.graph != nullptr) {
                Q4CudaGraphDestroy(segment.graph);
                segment.graph = nullptr;
            }
            if (!segment.reservedPointers.empty()) {
                Q4CudaGraphMemoryPoolRelease(
                    segment.reservedPointers);
                segment.reservedPointers.clear();
            }
            segment.splitKCounters.Release();
            segment.warmed = false;
            segment.captured = false;
            segment.disabled = false;
            segment.parallelRegionsUnavailable = false;
            segment.captureFailures = 0;
            segment.warmupHits = 0;
        }

        template <class Compute>
        void RunPrefix(Segment &segment, Compute &&compute, bool allowCapture, Qwen4ExpModel *tpModel = nullptr,
                       int minWarmups = 1, const void *serialWorkspace = nullptr) {
            auto agree = [&](bool value) { return tpModel ? tpModel->AgreeGraph(value) : value; };
            if (segment.captured) {
                if (Q4CudaGraphLaunch(segment.exec)) {
                    flrt::paths::replay(segment.paths);
                    return;
                }
                Q4Check(!tpModel, "Qwen TP graph replay failed");
                DestroySegment(segment);
                segment.disabled = true;
                Q4CudaClearThreadError();
                Q4CudaClearGraphError();
            }
            if (!allowCapture) {
                compute();
                return;
            }
            if (segment.disabled || !segment.warmed) {
                segment.allocationRequests.clear();
                Q4CudaAllocationRecorder record(&segment.allocationRequests);
                Q4CudaGraphPreparation preparation;
                Q4CudaSplitKGraphCounters::Scope counters(
                    segment.splitKCounters, Q4CudaSplitKGraphCounters::Scope::Measure);
                Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
                compute();
                segment.disabled = !agree(!Q4CudaMergeMOEUsedGraphUnsafeFallback() && !segment.disabled);
                ++segment.warmupHits;
                segment.warmed = agree(segment.warmupHits >= std::max(1, minWarmups));
                return;
            }
            // These dense children are chained by the complete graph. The
            // separate native MoE factory stays outside this scratch group.
            Q4CudaGraphScratchGroup scratchGroup(serialWorkspace ? serialWorkspace : this);
            void *graph = nullptr, *exec = nullptr;
            bool pool = false;
            const bool parallel = !segment.parallelRegionsUnavailable;
            bool ok = agree(Q4CudaGraphPrepareCaptureDevice());
            if (ok) {
                ForceDeviceSync();
                segment.splitKCounters.Reserve();
                ok = !Q4CudaGetThreadError() &&
                    Q4CudaReserveGraphWorkspace(segment.allocationRequests);
            }
            ok = agree(ok);
            if (ok && (!tpModel || std::max(tpModel->threadTpRank, tpModel->attentionDpRank) == 0)) ok = pool = Q4CudaGraphMemoryPoolBegin();
            ok = agree(ok);
            bool capturing = false;
            if (ok) {
                Q4CudaClearThreadError();
                Q4CudaClearGraphError();
                ok = capturing = Q4CudaGraphBeginCapture();
            }
            ok = agree(ok);
            if (ok) {
                bool failed = false;
                Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
                const bool previousMarkers = Q4CudaGraphSetParallelMarkersEnabled(parallel);
                try {
                    Q4CudaSplitKGraphCounters::Scope counters(
                        segment.splitKCounters, Q4CudaSplitKGraphCounters::Scope::Capture);
                    flrt::paths::Capture capture(segment.paths);
                    compute();
                } catch (...) { failed = true; }
                Q4CudaGraphSetParallelMarkersEnabled(previousMarkers);
                segment.disabled |= Q4CudaMergeMOEUsedGraphUnsafeFallback();
                failed |= segment.disabled || Q4CudaGetThreadError() || Q4CudaGetGraphError() ||
                    Q4CudaGraphCaptureInvalidated();
                ok = Q4CudaGraphEndCapture(&graph) && graph && !failed;
                capturing = false;
            }
            if (capturing) Q4CudaGraphEndCapture(&graph);
            ok = agree(ok);
            if (ok && pool) {
                ok = Q4CudaGraphMemoryPoolEnd(segment.reservedPointers);
                pool = false;
            }
            if (pool) Q4CudaGraphMemoryPoolAbort();
            if (ok && parallel) {
                const int regions = Q4CudaGraphOptimizeParallelRegions(graph);
                segment.parallelRegionsUnavailable |=
                    regions == FASTQ4_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS;
                ok = regions >= 0;
            }
            if (tpModel) {
                segment.parallelRegionsUnavailable = !agree(!segment.parallelRegionsUnavailable);
            }
            if (ok) ok = Q4CudaGraphInstantiate(graph, &exec) && exec;
            ok = agree(ok);
            if (ok) {
                segment.graph = graph;
                segment.exec = exec;
                segment.captured = true;
                if (Q4CudaGraphLaunch(exec)) {
                    flrt::paths::replay(segment.paths);
                    return;
                }
                Q4Check(!tpModel, "Qwen TP captured graph launch failed");
            } else {
                if (exec) Q4CudaGraphExecDestroy(exec);
                if (graph) Q4CudaGraphDestroy(graph);
            }
            const int failures = segment.captureFailures + 1;
            const bool disabled = !agree(!segment.disabled);
            const bool parallelUnavailable = segment.parallelRegionsUnavailable;
            DestroySegment(segment);
            segment.parallelRegionsUnavailable = parallelUnavailable;
            segment.captureFailures = failures;
            segment.disabled = disabled || failures >= 3;
            Q4CudaClearThreadError();
            Q4CudaClearGraphError();
            Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
            compute();
            segment.warmed = true;
        }

        void Reset(int newDevice) {
            const int previousDevice = Q4CudaGetDevice();
            if (device >= 0) {
                Q4CudaSetDevice(device);
            }
            for (auto &item : fullSegments) {
                auto &full = *item.second;
                full.graph.Reset();
                DestroySegment(full.prefix); DestroySegment(full.shared); DestroySegment(full.tail);
            }
            fullSegments.clear();
            for (auto &item : segments) {
                DestroySegment(item.second);
            }
            segments.clear();
            if (previousDevice >= 0) {
                Q4CudaSetDevice(previousDevice);
            }
            device = newDevice;
        }

        ~MtpDraftCudaGraphState() {
            Reset(-1);
        }
    };
} // namespace q4core
