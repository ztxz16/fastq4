// Deliberately built as a separate shared object without linker wrappers.
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <new>
#include <sys/mman.h>
extern "C" void *libraryAllocation(int op) {
    void *p = nullptr;
    CUdeviceptr d = 0;
    switch (op) {
        case 0: return malloc(8);
        case 1: return calloc(8,1);
        case 2: return mmap(nullptr,4096,3,MAP_ANONYMOUS | MAP_PRIVATE,-1,0);
        case 4: cudaMalloc(&p, 16); return p;
        case 5: cudaHostAlloc(&p, 16, 0); return p;
        case 6: cudaMallocAsync(&p, 16, nullptr); return p;
        case 7: cuMemAlloc(&d, 16); return reinterpret_cast<void *>(d);
        default: return ::operator new(8, std::nothrow);
    }
}
