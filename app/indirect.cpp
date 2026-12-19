// Linux/glibc executable only. Keep ABI-visible heap calls issued by external
// libraries in the same bounded host pool. Direct calls from our own code
// still trap via --wrap. Do not link an alternative malloc or LD_PRELOAD one.
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <malloc.h>
#include <new>
#include <unistd.h>
#include "memory.h"

extern "C" {
void *__libc_malloc(size_t) noexcept;
void *__libc_calloc(size_t, size_t) noexcept;
void *__libc_realloc(void *, size_t) noexcept;
void *__libc_memalign(size_t, size_t) noexcept;
void __libc_free(void *) noexcept;
}
namespace q4::memory {
size_t pooledSize(void *) noexcept;
}
namespace {
std::atomic<size_t> external{0};
void *take(size_t n, size_t alignment=16) noexcept {
    external.fetch_add(1,std::memory_order_relaxed);
    return ::operator new(n, std::align_val_t(alignment), std::nothrow);
}
size_t usable(void *p) noexcept {
    if (!p) return 0;
    auto bytes = q4::memory::pooledSize(p);
    if (bytes) return bytes;
    using Fn = size_t (*)(void *);
    static const auto libcSize = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "malloc_usable_size"));
    if (!libcSize) _exit(86);
    return libcSize(p);
}
}
size_t q4ExternalBorrows() { return external.load(std::memory_order_relaxed); }
extern "C" {
void *malloc(size_t n) noexcept {
    if (!q4::memory::sealed()) return __libc_malloc(n);
    return take(n);
}
void free(void *p) noexcept {
    if (!p) return;
    if (q4::memory::pooledSize(p)) return ::operator delete(p);
    __libc_free(p);
}
size_t malloc_usable_size(void *p) noexcept { return usable(p); }
void *calloc(size_t k, size_t n) noexcept {
    if (!q4::memory::sealed()) return __libc_calloc(k,n);
    if (__builtin_mul_overflow(k,n,&n)) { errno=ENOMEM; return nullptr; }
    return std::memset(take(n),0,n);
}
static void *resizeBlock(void *p, size_t n) noexcept {
    if (!q4::memory::sealed()) return __libc_realloc(p,n);
    size_t have = usable(p);
    if (n && have>=n) return p;
    void *result = n ? take(n) : nullptr;
    if (result && have) std::memcpy(result,p,have);
    if (q4::memory::pooledSize(p)) ::operator delete(p);
    else __libc_free(p);
    return result;
}
void *realloc(void *p, size_t n) noexcept { return resizeBlock(p,n); }
void *reallocarray(void *p, size_t k, size_t n) noexcept {
    if (__builtin_mul_overflow(k,n,&n)) { errno=ENOMEM; return nullptr; }
    return resizeBlock(p,n);
}
void *memalign(size_t a, size_t n) noexcept {
    if (!q4::memory::sealed()) return __libc_memalign(a,n);
    if (!a || (a & (a-1))) { errno=EINVAL; return nullptr; }
    return take(n,a);
}
void *aligned_alloc(size_t a, size_t n) noexcept {
    return memalign(a,n);
}
int posix_memalign(void **p, size_t a, size_t n) noexcept {
    if (a<sizeof(void *) || (a & (a-1))) return EINVAL;
    auto r = memalign(a,n);
    if (!r) return ENOMEM;
    *p = r;
    return 0;
}
void *valloc(size_t n) noexcept { return memalign(size_t(getpagesize()),n); }
void *pvalloc(size_t n) noexcept {
    size_t page = size_t(getpagesize());
    if (n > SIZE_MAX-(page-1)) { errno=ENOMEM;return nullptr; }
    return memalign(page, n ? (n+page-1)&~(page-1) : page);
}
}
