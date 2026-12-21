#pragma once
#include "core/tensor.h"
#include <thread>
#include <functional>
#include <memory>
#include <vector>

// Private transport for ordinary canonical GGUF disk decode. CPU accessors
// below never call CUDA; the submitting thread owns all GPU operations.
struct Q4CudaDiskMoeAsyncLayout {
    int gateType, downType, hidden, inter, experts;
    size_t gateBytes, recordBytes;
};
class Q4CudaDiskMoeAsync {
    struct Impl;
    std::unique_ptr<Impl> impl;
    explicit Q4CudaDiskMoeAsync(std::unique_ptr<Impl> state);
public:
    struct HostRequest {
        const float *input;
        const int32_t *ids;
        const float *scores;
        const int32_t *gpu;
        float *output;
    };
    static std::unique_ptr<Q4CudaDiskMoeAsync> Create(
        const std::vector<Q4CudaDiskMoeAsyncLayout> &layers, int device);
    ~Q4CudaDiskMoeAsync();
    const uint8_t **Records(int layer);
    unsigned Published(int layer) const;
    bool Failed() const;
    void ResetFailure();
    HostRequest Request(int layer) const;
    void Complete(int layer, unsigned sequence);
    bool CanRun(int layer, const q4core::Data &input, const q4core::Data &index,
                const q4core::Data &score, const q4core::Data &output) const;
    bool Run(int layer, const q4core::Data &input, const q4core::Data &index,
             const q4core::Data &score, q4core::Data &output, unsigned sequence,
             const std::function<void()> &sharedExpert);
};
