#include "memory.h"
#include <cuda_runtime_api.h>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <malloc.h>
#include <thread>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
void *volatile sink;
void dies(void (*action)()) {
    auto child = fork();
    assert(child >= 0);
    if (!child) {
        q4::memory::seal(1u << 20);
        action();
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 86);
}
}
int main() {
    dies([]{sink = malloc(1);});
    dies([]{sink = calloc(1,17);});
    dies([]{sink = memalign(64,1);});
    dies([]{sink = valloc(1);});
    dies([]{sink = pvalloc(1);});
    dies([]{sink = reallocarray(nullptr,2,2);});
    dies([]{sink = mmap64(nullptr,4096,3,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);});
    dies([]{sink = realloc(nullptr,1024);});
    dies([]{void *p; (void)posix_memalign(&p,64,1); sink = p;});
    dies([]{sink = mmap(nullptr,4096,3,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);});
    dies([]{void *p; cudaMalloc(&p,1);});
    dies([]{void *p; cudaHostAlloc(&p,8,0);});
    dies([]{void *p; cudaMallocAsync(&p,1,nullptr);});
    dies([]{sink = ::operator new(1u<<20);});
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
    q4::memory::seal(1u<<20);
    ::operator delete(before);
    ready = true;
    for (auto &t : users) t.join();
    auto s = q4::memory::stats();
    assert(s.borrows >= 80000 && !s.denied && s.peak <= s.committed && s.committed <= s.capacity);
    printf("concurrent borrows=%zu peak=%zu cursor=%zu\n",s.borrows,s.peak,s.committed);
}
