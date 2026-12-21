#ifndef FASTQ4_CUDA_GRAPH_WORKSPACE_H
#define FASTQ4_CUDA_GRAPH_WORKSPACE_H
#include <cstddef>
#include <vector>

// Record one eager warmup's distinct physical blocks, keeping the largest
// request for each block reused during that scope. Nested scopes restore the
// previous recorder; recording never changes allocation or free behavior.
void *Q4CudaBeginAllocationRecording(std::vector<size_t> *requests);
void Q4CudaEndAllocationRecording(void *recording);
// True when the active pool retains allocations captured on cudaStreamPerThread.
bool Q4CudaGraphPoolTracksCurrentCapture();
class Q4CudaAllocationRecorder {
    void *recording;
public:
    explicit Q4CudaAllocationRecorder(std::vector<size_t> *requests)
        : recording(Q4CudaBeginAllocationRecording(requests)) {}
    ~Q4CudaAllocationRecorder() { Q4CudaEndAllocationRecording(recording); }
    Q4CudaAllocationRecorder(const Q4CudaAllocationRecorder &) = delete;
    Q4CudaAllocationRecorder &operator=(const Q4CudaAllocationRecorder &) = delete;
};
// Warmup must exercise the same eligible implementations as capture. This
// scope excludes eager-only kernels without suppressing allocation, tuning or
// immutable-weight preparation. Nested scopes preserve the caller's policy.
bool Q4CudaGraphPreparationActive();
bool Q4CudaSetGraphPreparation(bool active);
class Q4CudaGraphPreparation {
    bool previous;
public:
    explicit Q4CudaGraphPreparation(bool active = true)
        : previous(Q4CudaSetGraphPreparation(active || Q4CudaGraphPreparationActive())) {}
    ~Q4CudaGraphPreparation() { Q4CudaSetGraphPreparation(previous); }
    Q4CudaGraphPreparation(const Q4CudaGraphPreparation &) = delete;
    Q4CudaGraphPreparation &operator=(const Q4CudaGraphPreparation &) = delete;
};
// Outside capture, reserve all requested blocks simultaneously, then return
// them to the pool. Capture can subsequently pin its actual scratch addresses.
// Between segments this may reuse idle blocks protected by the current graph
// transaction: reservation never reads/writes them. Other graph owners stay pinned.
// A capacity failure preserves live allocations and CUDA error flags.
bool Q4CudaReserveGraphWorkspace(const std::vector<size_t> &requests);
// Captures in one group may alias transient scratch. The caller must execute
// those graphs serially (or establish stream dependencies), prepare persistent
// outputs before capture, and keep the identity alive until all graphs die.
// Only reservation/capture can borrow pinned scratch; eager/prefill allocations
// and live Data storage remain isolated. Nested scopes restore the prior group.
const void *Q4CudaSetGraphScratchGroup(const void *group);
class Q4CudaGraphScratchGroup {
    const void *previous;
public:
    explicit Q4CudaGraphScratchGroup(const void *group)
        : previous(Q4CudaSetGraphScratchGroup(group)) {}
    ~Q4CudaGraphScratchGroup() { Q4CudaSetGraphScratchGroup(previous); }
    Q4CudaGraphScratchGroup(const Q4CudaGraphScratchGroup &) = delete;
    Q4CudaGraphScratchGroup &operator=(const Q4CudaGraphScratchGroup &) = delete;
};
#endif
