#include "memory.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <cstdint>
#include <cstdio>
size_t q4ExternalBorrows();
int main() {
    auto *before=static_cast<char *>(std::malloc(64));
    assert(before);
    std::memset(before,123,64);
    q4::memory::seal(4<<20);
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
    auto s=q4::memory::stats();
    assert(s.used==0 && s.borrows>=3 && q4ExternalBorrows()>=3 && s.denied==0);
    puts("C ABI allocations are served by the sealed pool");
}
