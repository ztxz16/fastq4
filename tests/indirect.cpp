#include "deny.h"
#include <sys/mman.h>
#include <new>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <cstdint>
#include <cstdio>
extern "C" void *libraryAllocation(int);
size_t fastq4ExternalBorrows();
int main() {
    auto *before=static_cast<char *>(std::malloc(64));
    assert(before);
    std::memset(before,123,64);
    dies("malloc", []{sink = libraryAllocation(0);});
    dies("mmap64", []{sink = mmap64(nullptr,4096,3,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);});
    dies("mremap", []{sink = mremap(nullptr,4096,8192,MREMAP_MAYMOVE);});
    dies("calloc", []{sink = libraryAllocation(1);});
    dies("mmap", []{sink = libraryAllocation(2);});
    dies("operator new", []{sink = libraryAllocation(3);});
    dies("cudaMalloc", []{sink = libraryAllocation(4);});
    dies("cudaHostAlloc", []{sink = libraryAllocation(5);});
    dies("cudaMallocAsync", []{sink = libraryAllocation(6);});
    dies("cuMemAlloc_v2", []{sink = libraryAllocation(7);});
    dies("realloc", []{sink = realloc(nullptr,0);});
    dies("reallocarray", []{sink = reallocarray(nullptr,1,1);});
    dies("memalign", []{sink = memalign(64,1);});
    dies("aligned_alloc", []{sink = aligned_alloc(64,64);});
    dies("posix_memalign", []{void *p; (void)posix_memalign(&p,64,1); sink=p;});
    dies("valloc", []{sink = valloc(1);});
    dies("pvalloc", []{sink = pvalloc(1);});
    fastq4::memory::seal(4<<20);
    auto *after=static_cast<char *>(std::realloc(before,8192));
    assert(after && malloc_usable_size(after)>=8192);
    for(int i=0;i<64;++i) assert(after[i]==123);
    std::free(after);
    auto *zero=static_cast<unsigned *>(std::calloc(512,4));
    assert(zero);
    for(int i=0;i<512;++i) assert(!zero[i]);
    std::free(zero);
    void *aligned=nullptr;
    assert(posix_memalign(&aligned,4096,100)==0 && !(uintptr_t(aligned)&4095));
    assert(malloc_usable_size(aligned)>=100);
    std::free(aligned);
    assert(posix_memalign(&aligned,4096,0)==0 && !(uintptr_t(aligned)&4095));
    assert(malloc_usable_size(aligned)>0);
    std::free(aligned);
    auto s=fastq4::memory::stats();
    assert(s.used==0 && s.borrows>=3 && fastq4ExternalBorrows()>=3 && s.denied==0);
    puts("C ABI allocations are served by the sealed pool");
}
