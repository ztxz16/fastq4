#pragma once

// Opt in on the model's hybrid execution thread. Nested scopes restore the
// caller's policy; GPU-only forwards and decode retain their existing kernels.
bool Q4CudaSetHybridPrefill(bool enabled);

class Q4CudaHybridPrefillScope {
    bool previous;
public:
    explicit Q4CudaHybridPrefillScope(bool enabled)
        : previous(Q4CudaSetHybridPrefill(enabled)) {}
    ~Q4CudaHybridPrefillScope() { Q4CudaSetHybridPrefill(previous); }
    Q4CudaHybridPrefillScope(const Q4CudaHybridPrefillScope &) = delete;
    Q4CudaHybridPrefillScope &operator=(const Q4CudaHybridPrefillScope &) = delete;
};
