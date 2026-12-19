#include <cuda_runtime.h>

extern "C" int FastllmCudaRuntimeArch() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    // Arch is immutable. Avoid a CUDA property query in each decoder layer.
    static thread_local int known[64] = {};
    if (unsigned(device) < 64 && known[device]) return known[device];
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return 0;
    int arch = 10 * prop.major + prop.minor;
    if (unsigned(device) < 64) known[device] = arch;
    return arch;
}
