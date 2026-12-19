// Linux/glibc executable. Interpose ABI-visible C calls from other DSOs.
// The compatibility scheduler uses the bounded pool. Strict replay rejects
// even attempts that could be satisfied from an existing block.
#include <sys/mman.h>
#include <sys/syscall.h>
#include <cstdarg>
#include <cuda_runtime_api.h>
#include <cuda.h>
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
namespace fastq4::memory {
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
    auto bytes = fastq4::memory::pooledSize(p);
    if (bytes) return bytes;
    using Fn = size_t (*)(void *);
    static const auto libcSize = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "malloc_usable_size"));
    if (!libcSize) _exit(86);
    return libcSize(p);
}
}
size_t fastq4ExternalBorrows() { return external.load(std::memory_order_relaxed); }
#define FASTQ4_DRIVER_CALL() fastq4::memory::driverCaller(__builtin_extract_return_addr(__builtin_return_address(0)))
extern "C" {
void *mmap(void *addr, size_t n, int prot, int flags, int fd, off_t off) noexcept {
    if (fastq4::memory::strict() && !FASTQ4_DRIVER_CALL()) fastq4::memory::denied("mmap", n);
    return reinterpret_cast<void *>(syscall(SYS_mmap, addr, n, prot, flags, fd, off));
}
void *mremap(void *old, size_t before, size_t n, int flags, ...) noexcept {
    if (fastq4::memory::strict() && !FASTQ4_DRIVER_CALL()) fastq4::memory::denied("mremap", n);
    void *target = nullptr;
    if (flags & MREMAP_FIXED) {
        va_list args;
        va_start(args, flags);
        target = va_arg(args, void *);
        va_end(args);
    }
    return reinterpret_cast<void *>(syscall(SYS_mremap, old, before, n, flags, target));
}
void *mmap64(void *addr, size_t n, int prot, int flags, int fd, off64_t off) noexcept {
    static_assert(sizeof(off_t) == sizeof(off64_t));
    if (fastq4::memory::strict() && !FASTQ4_DRIVER_CALL()) fastq4::memory::denied("mmap64", n);
    return reinterpret_cast<void *>(syscall(SYS_mmap, addr, n, prot, flags, fd, off));
}
void *malloc(size_t n) noexcept {
    if (!fastq4::memory::sealed()) return __libc_malloc(n);
    if (fastq4::memory::strict()) {
        if (FASTQ4_DRIVER_CALL()) return __libc_malloc(n);
        fastq4::memory::denied("malloc", n);
    }
    return take(n);
}
void free(void *p) noexcept {
    if (!p) return;
    if (fastq4::memory::pooledSize(p)) return ::operator delete(p);
    __libc_free(p);
}
size_t malloc_usable_size(void *p) noexcept { return usable(p); }
void *calloc(size_t k, size_t n) noexcept {
    if (!fastq4::memory::sealed()) return __libc_calloc(k,n);
    if (fastq4::memory::strict()) {
        if (FASTQ4_DRIVER_CALL()) return __libc_calloc(k,n);
        fastq4::memory::denied("calloc", n);
    }
    if (__builtin_mul_overflow(k,n,&n)) { errno=ENOMEM; return nullptr; }
    return std::memset(take(n),0,n);
}
static void *resizeBlock(void *p, size_t n) noexcept {
    if (fastq4::memory::strict()) fastq4::memory::denied("realloc", n);
    if (!fastq4::memory::sealed()) return __libc_realloc(p,n);
    size_t have = usable(p);
    if (n && have>=n) return p;
    void *result = n ? take(n) : nullptr;
    if (result && have) std::memcpy(result,p,have);
    if (fastq4::memory::pooledSize(p)) ::operator delete(p);
    else __libc_free(p);
    return result;
}
void *realloc(void *p, size_t n) noexcept {
    if (fastq4::memory::strict()) {
        if (FASTQ4_DRIVER_CALL()) return __libc_realloc(p,n);
        fastq4::memory::denied("realloc", n);
    }
    return resizeBlock(p,n);
}
void *reallocarray(void *p, size_t k, size_t n) noexcept {
    if (fastq4::memory::strict()) fastq4::memory::denied("reallocarray", n);
    if (__builtin_mul_overflow(k,n,&n)) { errno=ENOMEM; return nullptr; }
    return resizeBlock(p,n);
}
void *memalign(size_t a, size_t n) noexcept {
    if (fastq4::memory::strict()) fastq4::memory::denied("memalign", n);
    if (!fastq4::memory::sealed()) return __libc_memalign(a,n);
    if (!a || (a & (a-1))) { errno=EINVAL; return nullptr; }
    return take(n,a);
}
void *aligned_alloc(size_t a, size_t n) noexcept {
    if (fastq4::memory::strict()) fastq4::memory::denied("aligned_alloc", n);
    return memalign(a,n);
}
int posix_memalign(void **p, size_t a, size_t n) noexcept {
    if (fastq4::memory::strict()) fastq4::memory::denied("posix_memalign", n);
    if (a<sizeof(void *) || (a & (a-1))) return EINVAL;
    auto r = memalign(a,n);
    if (!r) return ENOMEM;
    *p = r;
    return 0;
}
void *valloc(size_t n) noexcept {
    if (fastq4::memory::strict()) fastq4::memory::denied("valloc", n);
    return memalign(size_t(getpagesize()),n);
}
void *pvalloc(size_t n) noexcept {
    if (fastq4::memory::strict()) fastq4::memory::denied("pvalloc", n);
    size_t page = size_t(getpagesize());
    if (n > SIZE_MAX-(page-1)) { errno=ENOMEM;return nullptr; }
    return memalign(page, n ? (n+page-1)&~(page-1) : page);
}
}


// ELF calls to CUDA from a separately linked DSO never pass through --wrap.
// Resolve lazily only before the seal or in compatibility mode. A cold call
// in strict mode must fail before touching dlsym or the runtime.
#define FASTQ4_GUARD(TYPE, FUNC, ARGS, FORWARD, N) \
    extern "C" TYPE FUNC ARGS { \
        if (fastq4::memory::strict() && !FASTQ4_DRIVER_CALL()) fastq4::memory::denied(#FUNC, (N)); \
        using Entry = TYPE (*) ARGS; \
        static const auto real = reinterpret_cast<Entry>(dlsym(RTLD_NEXT, #FUNC)); \
        if (!real) fastq4::memory::denied("unresolved " #FUNC, (N)); \
        return real FORWARD; \
    }
#include "cuda_alloc.inc"
#undef FASTQ4_GUARD
#undef FASTQ4_DRIVER_CALL
