#pragma once

#include "core/tensor.h"
#include <thread>
#include "devices/cuda/cuda_common.cuh"
#include "devices/cuda/cudaworkspace.h"

namespace q4core {
// Return only after the upload event has completed on this device.
void *AcquirePrefillHostBuffer(size_t bytes);
void ReleasePrefillHostBuffer(void *ptr, size_t bytes);

// Reuse idle, unpinned warmup storage across prefill shapes.
std::shared_ptr<CudaWorkspace> TakeIdleCudaPrefillWorkspace(size_t continuationBytes = 0);
void *TryAllocatePrefillTemporary(int device, size_t bytes);
class CudaPrefillReservationScope {
public:
    explicit CudaPrefillReservationScope(const std::shared_ptr<CudaWorkspace> *workspace);
    ~CudaPrefillReservationScope();
    // Pass only stream-ordered storage to workers on the same GPU.
    static std::shared_ptr<CudaWorkspace> ForWorker(int device);
    CudaPrefillReservationScope(const CudaPrefillReservationScope &) = delete;
    CudaPrefillReservationScope &operator=(const CudaPrefillReservationScope &) = delete;
private:
    const std::shared_ptr<CudaWorkspace> *previous;
};

// Explicit tensor binding only: this scope does NOT redirect unrelated
// allocations made by attention, weight loaders, KV caches or graph warmup.
inline std::shared_ptr<CudaWorkspace> &CurrentPrefillWorkspace() {
    static thread_local std::shared_ptr<CudaWorkspace> workspace;
    return workspace;
}
class PrefillWorkspaceScope {
    std::shared_ptr<CudaWorkspace> previous;
public:
    explicit PrefillWorkspaceScope(std::shared_ptr<CudaWorkspace> workspace)
        : previous(std::move(CurrentPrefillWorkspace())) {
        CurrentPrefillWorkspace() = std::move(workspace);
    }
    ~PrefillWorkspaceScope() { CurrentPrefillWorkspace() = std::move(previous); }
    PrefillWorkspaceScope(const PrefillWorkspaceScope &) = delete;
    PrefillWorkspaceScope &operator=(const PrefillWorkspaceScope &) = delete;
};
inline void BindPrefillTemporaries(std::initializer_list<Data *> tensors) {
    for (auto *tensor : tensors) tensor->cudaWorkspace = CurrentPrefillWorkspace();
}

// Release after the last consumer on this thread's stream. A CPU MoE worker
// may allocate on a different stream: the pool event prevents early reuse.
// Captured, borrowed and persistent tensors must be excluded by the caller.
inline void ReleasePrefillTemporary(Data &data) {
    if (data.isFake) return;
    if (data.cudaData != nullptr && !data.cudaDataBorrowed) {
        const int original = Q4CudaGetDevice();
        const int device = data.dataDeviceIds.empty() ? original : data.dataDeviceIds[0];
        Q4CudaSetDevice(device);
        if (!data.directMemory && Q4CudaFreeAfterCurrentThreadStream(data.cudaData)) {
            data.cudaData = nullptr;
        } else {
            ForceDeviceSync();
        }
        Q4CudaSetDevice(original);
    }
    data.FreeSpace();
    data.expansionDims.clear();
    data.dims.clear();
    data.strides.clear();
    data.cudaWorkspace.reset();
}
} // namespace q4core
