#pragma once

#include <cstddef>

// One bank per executable graph. Warmup measures the number of arrival
// counters; capture assigns disjoint slices, including to parallel branches.
class Q4CudaSplitKGraphCounters {
public:
    Q4CudaSplitKGraphCounters() = default;
    ~Q4CudaSplitKGraphCounters();
    Q4CudaSplitKGraphCounters(const Q4CudaSplitKGraphCounters &) = delete;
    Q4CudaSplitKGraphCounters &operator=(const Q4CudaSplitKGraphCounters &) = delete;
    void Reserve();
    void Release();

    class Scope {
    public:
        enum Mode { Measure, Capture };
        Scope(Q4CudaSplitKGraphCounters &bank, Mode mode);
        ~Scope();
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
        static int *Take(std::size_t words);
    private:
        static thread_local Scope *current;
        Scope *previous;
        Q4CudaSplitKGraphCounters &bank;
        Mode mode;
        std::size_t used = 0;
    };
private:
    int *data = nullptr;
    std::size_t required = 0, capacity = 0;
};
