#pragma once
#include "devices/cuda/moe_api.cuh"

#include "core/operators.h"
#include "utils.h"
#include <mutex>
#include <optional>
#include "utils/cuda_chunked_prefill.h"
#include "devices/cuda/moe-prefetch.h"
#include "devices/numas/numasdevice.h"
#ifdef __linux__
#include <sched.h>
#endif

namespace q4core {
// The model owns layer/request state; the hybrid runtime owns host-worker
// exclusion, per-stage NUMA staging and submission-thread placement.
struct HybridPrefillContext {
    int firstLayer;
    std::mutex *hostExperts;
    std::vector<int> devices;
};

class HybridMoePipelineGuard {
public:
    HybridMoePipelineGuard(const Data &input, const std::string &expertDevice,
                           std::mutex *mutex, int workspace) {
        const bool numa = expertDevice == "numa" || expertDevice.rfind("numa:", 0) == 0;
        if (mutex && (numa || expertDevice == "cpu")) {
            lock = std::unique_lock<std::mutex>(*mutex, std::defer_lock);
            // Large NUMA batches release/reacquire the pool around GPU work.
            // Generic CPU work and decode keep the guard throughout the call.
            if (input.dataDevice != DataDevice::CUDA || input.dims[0] < 512) lock.lock();
        }
        pipeline.emplace(workspace, mutex && (numa || HostMoeIsUnbound()) ? &lock : nullptr);
    }
    void LockCpu() { if (lock.mutex() && !lock.owns_lock()) lock.lock(); }
    bool HoldsCpuPool() const { return lock.owns_lock(); }
private:
    std::unique_lock<std::mutex> lock;
    std::optional<NumasMoePipelineScope> pipeline;
};

class HybridPrefillScope {
public:
    HybridPrefillScope(const std::vector<int> &devices, bool numa)
        : devices(devices), workerCpus(devices.size()) {
        if (numa) workerCpus = GetNumasCudaWorkerCpuSets(devices);
    }
    void BindWorker(int rank) {
        BindNumasWorkerCpuSet(workerCpus.at(rank));
    }
    ~HybridPrefillScope() {
        const int previous = Q4CudaGetDevice();
        for (int device : devices) {
            Q4CudaSetDevice(device);
            Q4CudaClearMoeGGUFHostPrefetch();
        }
        Q4CudaSetDevice(previous);
    }
    std::mutex hostExperts;
private:
    std::vector<int> devices;
    std::vector<std::vector<int>> workerCpus;
};
// Two-device expert cooperation for layouts supported by the parallel backend.
// Stable buffers/events survive decode and verify shape changes. The result is
// reduced on the layer owner; a deferred peer result must be consumed before
// the next Run. Rejection leaves the model's ordinary host fallback available.
class HybridMoePeerRuntime {
public:
    explicit HybridMoePeerRuntime(const std::vector<CudaPrefillStage> &stages);
    ~HybridMoePeerRuntime();
    bool Readback(const Data &input, const Data &index, const Data &score);
    bool Run(int layer, const Data &input, const Data &index, const Data &score,
             Data &output, Data **weights, int count,
             const std::function<void()> &sharedExpert, Data **deferredPeer = nullptr,
             bool preparedReadback = false);
#if defined(USE_NUMAS) && defined(__linux__)
    struct CallerAffinity {
        cpu_set_t original;
        bool restore = false;
        explicit CallerAffinity(HybridMoePeerRuntime *state);
        ~CallerAffinity();
    };
#endif
private:
    std::vector<int> devices;
    std::vector<std::vector<int>> workerCpus;
    std::thread::id boundPeerThread;
    bool peerAccess = false;
    PersistentWorkerGroup workers;
    std::shared_ptr<Q4CudaMoeExpertParallel> experts;
    Data peerInput[2], peerOutput[2], sum[2];
    void *ready[2] = {nullptr, nullptr}, *done[2] = {nullptr, nullptr};
};

}
