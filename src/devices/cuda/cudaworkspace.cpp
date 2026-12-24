#include "core/runtime.h"
#include "../../../app/memory.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/prefill-workspace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace q4core {
namespace {
struct WorkspaceBackend {
    static constexpr const char *name = "fastq4";
    static constexpr auto capacityFailure = FASTQ4_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
    static constexpr auto GetDevice = Q4CudaGetDevice;
    static constexpr auto SetDevice = Q4CudaSetDevice;
    static constexpr auto TryDirectMalloc = Q4CudaTryDirectMalloc;
    static constexpr auto DirectMalloc = Q4CudaDirectMalloc;
    static constexpr auto EventSynchronize = Q4CudaEventSynchronize;
    static constexpr auto EventDestroy = Q4CudaEventDestroy;
    static constexpr auto DirectFree = Q4CudaDirectFree;
    static constexpr auto EventComplete = Q4CudaEventComplete;
    static constexpr auto CurrentThreadStreamWaitEvent = Q4CudaCurrentThreadStreamWaitEvent;
    static constexpr auto EventCreate = Q4CudaEventCreate;
    static constexpr auto EventRecordCurrentThread = Q4CudaEventRecordCurrentThread;
    static constexpr auto EventRecord = Q4CudaEventRecord;
    static constexpr auto StreamSynchronize = Q4CudaStreamSynchronize;
    static constexpr auto synchronize = ForceDeviceSync;
    static bool profile() { return GetBackendOptions().printProfile; }
    static void check(size_t bytes) {
        if (fastq4::memory::strict()) fastq4::memory::denied("CUDA workspace", bytes);
    }
};
}
#include <fastllm_runtime/memory/workspace.inc>

std::shared_ptr<CudaWorkspace> CudaPrefillReservationScope::ForWorker(int device) {
    if (!prefillReservation || !*prefillReservation) return {};
    const auto &workspace = *prefillReservation;
    return workspace->Device() == device && workspace->Borrowed() ? workspace : nullptr;
}
} // namespace q4core
