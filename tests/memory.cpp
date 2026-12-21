#include "deny.h"
#include "../app/pool.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <cstdlib>
#include <new>
#include <malloc.h>
#include <thread>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

int main() {
    dies("duplicate seal", []{fastq4::memory::seal(1u<<20);});
    dies("pinned reserve", []{fastq4::memory::pin(4096);});
    dies("malloc", []{sink = malloc(1);});
    dies("calloc", []{sink = calloc(1,17);});
    dies("memalign", []{sink = memalign(64,1);});
    dies("valloc", []{sink = valloc(1);});
    dies("pvalloc", []{sink = pvalloc(1);});
    dies("reallocarray", []{sink = reallocarray(nullptr,2,2);});
    dies("mmap64", []{sink = mmap64(nullptr,4096,3,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);});
    dies("realloc", []{sink = realloc(nullptr,1024);});
    dies("posix_memalign", []{void *p; (void)posix_memalign(&p,64,1); sink = p;});
    dies("mmap", []{sink = mmap(nullptr,4096,3,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);});
    dies("cudaMalloc", []{void *p; cudaMalloc(&p,1);});
    dies("cudaHostAlloc", []{void *p; cudaHostAlloc(&p,8,0);});
    dies("cudaMallocAsync", []{void *p; cudaMallocAsync(&p,1,nullptr);});
    dies("host pool exhausted", []{sink = ::operator new(1u<<20);}, false);
    dies("malloc", []{sink = malloc(1);}, false);
    dies("operator new", []{sink = ::operator new(1);});
    dies("operator new", []{sink = ::operator new[](2);});
    dies("operator new", []{sink = ::operator new(4, std::nothrow);});
    dies("operator new", []{sink = ::operator new[](1, std::align_val_t(128), std::nothrow);});
    dies("operator new", []{sink = ::operator new(1, std::align_val_t(256));});
    dies("pinned workspace", []{sink = fastq4::memory::stage(1);});
    dies("aligned_alloc", []{sink = aligned_alloc(64,64);});
    dies("cudaMallocHost", []{void *p; cudaMallocHost(&p,1);});
    dies("cudaHostRegister", []{cudaHostRegister(nullptr,1,0);});
    dies("cudaMallocManaged", []{void *p; cudaMallocManaged(&p,1,0);});
    dies("cudaMallocFromPoolAsync", []{void *p; cudaMallocFromPoolAsync(&p,1,nullptr,nullptr);});
    dies("cudaMallocPitch", []{void *p; size_t pitch; cudaMallocPitch(&p,&pitch,1,1);});
    dies("cudaMalloc3D", []{cudaPitchedPtr p; cudaMalloc3D(&p,{1,1,1});});
    dies("cudaMallocArray", []{cudaArray_t p; cudaMallocArray(&p,nullptr,1,1,0);});
    dies("cudaMalloc3DArray", []{cudaArray_t p; cudaMalloc3DArray(&p,nullptr,{1,1,1},0);});
    dies("cudaMallocMipmappedArray", []{cudaMipmappedArray_t p; cudaMallocMipmappedArray(&p,nullptr,{1,1,1},1,0);});
    dies("cudaMemPoolCreate", []{cudaMemPool_t p; cudaMemPoolCreate(&p,nullptr);});
    dies("cuMemAlloc_v2", []{CUdeviceptr p; cuMemAlloc(&p,1);});
    dies("cuMemAllocPitch_v2", []{CUdeviceptr p; size_t pitch; cuMemAllocPitch(&p,&pitch,1,1,4);});
    dies("cuMemHostAlloc", []{void *p; cuMemHostAlloc(&p,1,0);});
    dies("cuMemAllocHost_v2", []{void *p; cuMemAllocHost(&p,1);});
    dies("cuMemHostRegister_v2", []{cuMemHostRegister(nullptr,1,0);});
    dies("cuMemAllocManaged", []{CUdeviceptr p; cuMemAllocManaged(&p,1,0);});
    dies("cuMemAllocAsync", []{CUdeviceptr p; cuMemAllocAsync(&p,1,nullptr);});
    dies("cuMemAllocFromPoolAsync", []{CUdeviceptr p; cuMemAllocFromPoolAsync(&p,1,nullptr,nullptr);});
    dies("cuMemCreate", []{CUmemGenericAllocationHandle p; cuMemCreate(&p,1,nullptr,0);});
    dies("cuMemAddressReserve", []{CUdeviceptr p; cuMemAddressReserve(&p,4096,0,0,0);});
    dies("cuMemPoolCreate", []{CUmemoryPool p; cuMemPoolCreate(&p,nullptr);});
    dies("operator new", []{
        while (!fastq4::memory::strict()) std::this_thread::yield();
        sink = ::operator new(1);
    }, true, true);
    std::atomic<bool> ready{false};
    auto *before = ::operator new(128);
    std::thread users[8];
    for (auto &t : users) t = std::thread([&]{
        while (!ready.load()) std::this_thread::yield();
        for (int i = 1; i <= 10000; ++i) {
            auto a = std::align_val_t(1 << (i % 8 + 5));
            auto *p = static_cast<unsigned char *>(::operator new(i, a));
            assert(reinterpret_cast<uintptr_t>(p) % size_t(a) == 0);
            p[i-1] = i;
            ::operator delete(p, a);
        }
    });
    fastq4::memory::seal(2u<<20);
    // Three power-of-two requests must fit in one MiB, with reusable bins.
    for (int pass = 0; pass < 2; ++pass) {
        void *large[3];
        for (auto &p : large) p = ::operator new(256u<<10);
        assert(fastq4::memory::stats().committed <= (1u<<20));
        for (auto p : large) ::operator delete(p);
    }
    ::operator delete(before);
    // Small bins include the header. Large bins round the payload alone.
    using namespace fastq4::memory::detail;
    assert(blockBytes(256) == 512);
    assert(blockBytes(payloadBin - 1) == blockBytes(payloadBin));
    assert(blockBytes(payloadBin) == payloadBin + sizeof(Header));
    assert(blockBytes(payloadBin + 1) == 2 * payloadBin + sizeof(Header));
    for (size_t bytes : {size_t(256) - 16, size_t(256), size_t(128) << 10}) {
        const auto previous = fastq4::memory::stats().used;
        auto *buffer = ::operator new(bytes);
        assert(fastq4::memory::stats().used - previous == blockBytes(bytes));
        ::operator delete(buffer);
    }
    ready = true;
    for (auto &t : users) t.join();
    auto s = fastq4::memory::stats();
    assert(s.borrows >= 80000 && !s.denied && s.peak <= s.committed && s.committed <= s.capacity);
    printf("concurrent borrows=%zu peak=%zu cursor=%zu\n",s.borrows,s.peak,s.committed);
}
