#pragma once
#include "core/tensor.h"
#include <memory>

// Fixed operands for V4.1 disk experts. The CPU producer never submits CUDA
// while a replay is waiting for it; resident record addresses are leased.
class Q4CudaDiskV41Graph {
    struct Impl;
    std::unique_ptr<Impl> impl;
    explicit Q4CudaDiskV41Graph(std::unique_ptr<Impl>);

public:
    struct Host {
        float *input, *output;
        int32_t *ids, *resident;
        float *scores;
        const uint8_t **records, **downRecords;
    };
    static std::unique_ptr<Q4CudaDiskV41Graph>
    Create(const q4core::Data &input, const q4core::Data &index, const q4core::Data &score,
           q4core::Data &output, q4core::DataType weightType, int gateType, int downType, int inter,
           int experts, size_t gateBytes, size_t recordBytes, float limit);
    ~Q4CudaDiskV41Graph();
    void *Graph() const;
    Host Request() const;
    void Reset();
    bool Published() const;
    void Complete();
};
