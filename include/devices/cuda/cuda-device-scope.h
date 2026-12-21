#pragma once
#include "devices/cuda/cuda_common.cuh"

namespace q4core {
    class CudaDeviceScope {
    public:
        CudaDeviceScope()
            : previousDevice(Q4CudaGetDevice()), changed(true) {}

        explicit CudaDeviceScope(const std::vector<int> &deviceIds)
            : previousDevice(Q4CudaGetDevice()), changed(false) {
            if (!deviceIds.empty() && deviceIds[0] != previousDevice) {
                Q4CudaSetDevice(deviceIds[0]);
                changed = true;
            }
        }

        CudaDeviceScope(const CudaDeviceScope &) = delete;
        CudaDeviceScope &operator=(const CudaDeviceScope &) = delete;

        ~CudaDeviceScope() {
            if (changed) Q4CudaSetDevice(previousDevice);
        }

    private:
        int previousDevice;
        bool changed;
    };
}
