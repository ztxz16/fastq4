#include <algorithm>
#include "memory.h"
#include "pool.h"
#include <atomic>
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <new>
#include <stdexcept>
#ifdef _WIN32
#include <cuda_runtime.h>
#include <cstdio>
// Only explicit CUDA staging uses the pinned pool below. The Windows CRT
// heap is not intercepted and must never be reported as sealed.
namespace fastq4::memory {
void sealStrict() { throw std::logic_error("Strict memory requires the Linux allocator"); }
void seal(size_t) {}
bool strict() noexcept { return false; }
bool sealed() noexcept { return false; }
Stats stats() noexcept { return {}; }
size_t driverRequests() noexcept { return 0; }
bool driverCaller(const void *) noexcept { return false; }
[[noreturn]] void denied(const char *name, size_t bytes) noexcept {
    std::fprintf(stderr, "fastq4: %s (%zu bytes)\n", name, bytes);
    std::fflush(stderr);
    std::_Exit(3);
}
}
#else
#include <sys/mman.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <link.h>
#include <dlfcn.h>

namespace {
using namespace fastq4::memory;
enum class Mode { loading, pooled, strict };
std::atomic<Mode> mode{Mode::loading};
std::atomic<size_t> blocked{0};
flrt::memory::HostArena<flrt::memory::Sizing::PayloadBins> arena;
// Resolve the actual driver once. Only the instruction immediately calling
// the ABI entry may be in a driver text segment. Never exempt an entire
// thread, a CUDA call scope, cuBLAS or a user callback.
struct TextRange { uintptr_t start, end; };
TextRange driverText[8]{};
size_t ranges = 0;
std::atomic<size_t> driverCount{0};

int findDriver(dl_phdr_info *info, size_t, void *base) {
    if (info->dlpi_addr != uintptr_t(base)) return 0;
    for (int i = 0; i < info->dlpi_phnum && ranges < 8; ++i) {
        auto &p = info->dlpi_phdr[i];
        if (p.p_type != PT_LOAD || !(p.p_flags & PF_X)) continue;
        uintptr_t start = info->dlpi_addr + p.p_vaddr;
        driverText[ranges++] = {start, start + p.p_memsz};
    }
    return 1;
}

void release(void *p) noexcept {
    if (!p) return;
    if (sealed() && arena.owns(p)) arena.release(p);
    else std::free(p);
}
void *allocate(size_t n, size_t alignment = 16) {
    const auto current = mode.load(std::memory_order_acquire);
    if (current == Mode::strict) denied("operator new", n);
    if (current == Mode::pooled) {
        if (alignment <= (1u << 30)) {
            if (auto *p = arena.acquire(n, alignment)) return p;
        }
        denied("host pool exhausted", n);
    }
    void *p = nullptr;
    if (alignment <= 16) p = std::malloc(n ? n : 1);
    else if (posix_memalign(&p, alignment, n ? n : 1)) p = nullptr;
    if (!p) throw std::bad_alloc();
    return p;
}
}
namespace fastq4::memory {
size_t pooledSize(void *p) noexcept {
    return sealed() ? arena.usable(p) : 0;
}
void sealStrict() {
    if (sealed()) denied("duplicate seal", 0);
    Dl_info driver{};
    if (dladdr(reinterpret_cast<void *>(&cuInit), &driver) && driver.dli_fbase)
        dl_iterate_phdr(findDriver, driver.dli_fbase);
    mode.store(Mode::strict, std::memory_order_release);
}
bool driverCaller(const void *address) noexcept {
    auto pc = uintptr_t(address);
    for (size_t i = 0; i < ranges; ++i) {
        if (pc >= driverText[i].start && pc < driverText[i].end) {
            driverCount.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}
size_t driverRequests() noexcept { return driverCount.load(std::memory_order_relaxed); }
bool strict() noexcept { return mode.load(std::memory_order_acquire) == Mode::strict; }
void seal(size_t bytes) {
    if (sealed()) denied("duplicate seal", bytes);
    if (bytes < 1u << 20 || bytes > (size_t(1) << 38))
        throw std::logic_error("invalid or duplicate memory seal");
    auto p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    if (!arena.bind(p, bytes)) { munmap(p, bytes); throw std::bad_alloc(); }
    mode.store(Mode::pooled, std::memory_order_release);
}
bool sealed() noexcept { return mode.load(std::memory_order_acquire) != Mode::loading; }
Stats stats() noexcept {
    return {arena.size(), arena.current(), arena.high(), arena.committed(), arena.count(), blocked.load()};
}
[[noreturn]] void denied(const char *name, size_t bytes) noexcept {
    blocked.fetch_add(1);
    char line[192];
    // Allocation failure must never call stdio, acquire a pool mutex, or
    // run destructors. The decimal conversion needs at most 20 bytes.
    char *out = line;
    auto append = [&](const char *s) {
        while (*s && out < line + sizeof(line) - 32) *out++ = *s++;
    };
    append("fastq4 FATAL allocation after seal: ");
    append(name);
    *out++ = ' ';
    *out++ = '(';
    char *digits = out;
    do { *out++ = char('0' + bytes % 10); } while ((bytes /= 10));
    std::reverse(digits, out);
    for (char c : " bytes)\n") if (c) *out++ = c;
    for (char *cur = line; cur < out;) {
        ssize_t n = write(STDERR_FILENO, cur, out - cur);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        cur += n;
    }
    _exit(86);
}
}

// Export the complete C++ allocation family for executable/DSO ownership
// transfers. Objects created before the seal can be destroyed after it.
void *operator new(size_t n) { return allocate(n); }
void *operator new[](size_t n) { return allocate(n); }
void *operator new(size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void *operator new[](size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void operator delete(void *p) noexcept { release(p); }
void operator delete[](void *p) noexcept { release(p); }
void operator delete(void *p, size_t) noexcept { release(p); }
void operator delete[](void *p, size_t) noexcept { release(p); }
void operator delete(void *p, std::align_val_t) noexcept { release(p); }
void operator delete[](void *p, std::align_val_t) noexcept { release(p); }
void operator delete(void *p, size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void *p, size_t, std::align_val_t) noexcept { release(p); }
#define FASTQ4_NOTHROW(OP) \
    void *operator OP(size_t n, const std::nothrow_t &) noexcept { \
        try { return allocate(n); } catch (...) { return nullptr; } } \
    void *operator OP(size_t n, std::align_val_t a, const std::nothrow_t &) noexcept { \
        try { return allocate(n, size_t(a)); } catch (...) { return nullptr; } }
FASTQ4_NOTHROW(new)
FASTQ4_NOTHROW(new[])
#undef FASTQ4_NOTHROW

// GNU ld --wrap checks every direct C/CUDA allocation in the linked project.
// Calls inside the driver and external DSOs do not use these references.
#define FASTQ4_GUARD(TYPE, FUNC, ARGS, FORWARD, N) \
    extern "C" TYPE __real_##FUNC ARGS; \
    extern "C" TYPE __wrap_##FUNC ARGS { \
        if (fastq4::memory::sealed()) fastq4::memory::denied(#FUNC, (N)); \
        return __real_##FUNC FORWARD; \
    }
FASTQ4_GUARD(void *, malloc, (size_t n), (n), n)
FASTQ4_GUARD(void *, calloc, (size_t k, size_t n), (k,n), k*n)
FASTQ4_GUARD(void *, realloc, (void *p, size_t n), (p,n), n)
FASTQ4_GUARD(void *, aligned_alloc, (size_t a, size_t n), (a,n), n)
FASTQ4_GUARD(int, posix_memalign, (void **p, size_t a, size_t n), (p,a,n), n)
FASTQ4_GUARD(void *, mmap64, (void *p, size_t n, int r, int f, int d, off64_t o), (p,n,r,f,d,o), n)
FASTQ4_GUARD(void *, reallocarray, (void *p, size_t k, size_t n), (p,k,n), n)
FASTQ4_GUARD(void *, memalign, (size_t a, size_t n), (a,n), n)
FASTQ4_GUARD(void *, valloc, (size_t n), (n), n)
FASTQ4_GUARD(void *, pvalloc, (size_t n), (n), n)
FASTQ4_GUARD(void *, mmap, (void *p, size_t n, int r, int f, int d, off_t o), (p,n,r,f,d,o), n)
#include "cuda_alloc.inc"
#undef FASTQ4_GUARD

#endif

namespace fastq4::memory {
namespace {
flrt::memory::PinnedArena pinned;
}
void pin(size_t bytes) {
    void *ptr = nullptr;
    if (sealed()) denied("pinned reserve", bytes);
    if (pinned.bound() || bytes < 4096 || bytes % 256 ||
        cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
        throw std::runtime_error("cannot reserve pinned transfer memory");
    if (!pinned.bind(ptr, bytes)) {
        cudaFreeHost(ptr);
        throw std::runtime_error("invalid pinned arena alignment");
    }
}
bool staged(const void *ptr) noexcept { return pinned.owns(ptr); }
void *stage(size_t bytes) {
    if (strict()) denied("pinned workspace", bytes);
    if (auto *p = pinned.acquire(bytes)) return p;
    denied("pinned pool exhausted", bytes);
}
void unstage(void *ptr) noexcept { pinned.release(ptr); }
}
