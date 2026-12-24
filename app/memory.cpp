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
using fastq4::memory::detail::Header;
// Spread small allocations across independent lists. A thread remembers
// only a preference, never ownership. Lists remain reachable after it exits.
constexpr unsigned smallMax = 11; // 2 KiB including header and alignment
constexpr unsigned shardCount = 32;
unsigned preferredShard() noexcept {
    static std::atomic<unsigned> next{0};
    static thread_local const unsigned shard =
        next.fetch_add(1, std::memory_order_relaxed) % shardCount;
    return shard;
}
struct alignas(64) Bin {
    std::mutex lock;
    std::atomic<Header *> head{nullptr};

    Header *pop() noexcept {
        // Skip empty peers without locking. Only dereference under the lock.
        if (!head.load(std::memory_order_relaxed)) return nullptr;
        std::lock_guard<std::mutex> guard(lock);
        Header *p = head.load(std::memory_order_relaxed);
        if (p) head.store(p->next, std::memory_order_relaxed);
        return p;
    }
    void push(Header *p) noexcept {
        std::lock_guard<std::mutex> guard(lock);
        p->next = head.load(std::memory_order_relaxed);
        head.store(p, std::memory_order_relaxed);
    }
};
enum class Mode { loading, pooled, strict };
struct Storage {
    std::atomic<Mode> mode{Mode::loading};
    std::byte *base = nullptr;
    size_t capacity = 0;
    std::atomic<size_t> used{0}, high{0}, cursor{0}, count{0}, blocked{0};
    Bin bins[40];
    Bin small[smallMax + 1][shardCount];

    Header *take(unsigned index) noexcept {
        if (index > smallMax) return bins[index].pop();
        const unsigned start = preferredShard();
        // Reuse blocks freed by any thread before growing the fixed pool.
        for (unsigned i = 0; i < shardCount; ++i) {
            if (auto *p = small[index][(start + i) % shardCount].pop()) return p;
        }
        return nullptr;
    }
    void put(unsigned index, Header *p) noexcept {
        if (index > smallMax) bins[index].push(p);
        else small[index][preferredShard()].push(p);
    }
};
Storage storage;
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

// Only touch the small header next to the user's aligned pointer. The original
// block boundary is recovered on return, even for over-aligned new.
void *borrow(size_t n, size_t alignment) noexcept {
    if (!n) n = 1;
    if (alignment < 16) alignment = 16;
    if (n > storage.capacity || alignment > (1u << 30) || (alignment & (alignment - 1)))
        denied("host request", n);
    const unsigned index = detail::binIndex(n + (alignment - 16));
    if (index >= 40) denied("host size", n);
    size_t size = detail::binBytes(index);
    Header *raw = storage.take(index);
    if (!raw) {
        size_t offset = storage.cursor.fetch_add(size, std::memory_order_relaxed);
        if (size > storage.capacity || offset > storage.capacity - size)
            denied("host pool exhausted", n);
        raw = reinterpret_cast<Header *>(storage.base + offset);
    }
    auto addr = (reinterpret_cast<uintptr_t>(raw + 1) + alignment - 1) & ~(alignment - 1);
    auto h = reinterpret_cast<Header *>(addr) - 1;
    h->index = index;
    h->extra = reinterpret_cast<uintptr_t>(h) - reinterpret_cast<uintptr_t>(raw);
    size_t now = storage.used.fetch_add(size, std::memory_order_relaxed) + size;
    size_t peak = storage.high.load(std::memory_order_relaxed);
    while (now > peak && !storage.high.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {}
    storage.count.fetch_add(1, std::memory_order_relaxed);
    return reinterpret_cast<void *>(addr);
}
inline bool owned(void *p) noexcept {
    return sealed() && uintptr_t(p) - uintptr_t(storage.base) < storage.capacity;
}
void release(void *p) noexcept {
    if (!p) return;
    if (!owned(p)) { std::free(p); return; }
    auto h = static_cast<Header *>(p) - 1;
    auto index = h->index;
    auto *raw = reinterpret_cast<Header *>(uintptr_t(h) - h->extra);
    storage.used.fetch_sub(detail::binBytes(index), std::memory_order_relaxed);
    storage.put(index, raw);
}
void *allocate(size_t n, size_t alignment = 16) {
    auto mode = storage.mode.load(std::memory_order_acquire);
    if (mode == Mode::strict) denied("operator new", n);
    if (mode == Mode::pooled) return borrow(n, alignment);
    void *p = nullptr;
    if (alignment <= 16) p = std::malloc(n ? n : 1);
    else if (posix_memalign(&p, alignment, n ? n : 1)) p = nullptr;
    if (!p) throw std::bad_alloc();
    return p;
}
}
namespace fastq4::memory {
size_t pooledSize(void *p) noexcept {
    if (!owned(p)) return 0;
    const auto *h = static_cast<Header *>(p) - 1;
    return detail::binBytes(h->index) - h->extra - sizeof(Header);
}
void sealStrict() {
    if (sealed()) denied("duplicate seal", 0);
    Dl_info driver{};
    if (dladdr(reinterpret_cast<void *>(&cuInit), &driver) && driver.dli_fbase)
        dl_iterate_phdr(findDriver, driver.dli_fbase);
    storage.mode.store(Mode::strict, std::memory_order_release);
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
bool strict() noexcept { return storage.mode.load(std::memory_order_acquire) == Mode::strict; }
void seal(size_t bytes) {
    if (sealed()) denied("duplicate seal", bytes);
    if (bytes < 1u << 20 || bytes > (size_t(1) << 38))
        throw std::logic_error("invalid or duplicate memory seal");
    auto p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    storage.base = static_cast<std::byte *>(p);
    storage.capacity = bytes;
    storage.mode.store(Mode::pooled, std::memory_order_release);
}
bool sealed() noexcept { return storage.mode.load(std::memory_order_acquire) != Mode::loading; }
Stats stats() noexcept {
    return {storage.capacity, storage.used.load(), storage.high.load(), storage.cursor.load(),
            storage.count.load(), storage.blocked.load()};
}
[[noreturn]] void denied(const char *name, size_t bytes) noexcept {
    storage.blocked.fetch_add(1);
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
struct Chunk {
    size_t bytes;
    Chunk *next;
};
std::mutex pinnedLock;
Chunk *available = nullptr;
uintptr_t pinnedStart = 0;
size_t pinnedBytes = 0;
}
void pin(size_t bytes) {
    void *ptr = nullptr;
    if (sealed()) denied("pinned reserve", bytes);
    if (available || bytes < 4096 || bytes % 256 ||
        cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
        throw std::runtime_error("cannot reserve pinned transfer memory");
    pinnedStart = uintptr_t(ptr);
    pinnedBytes = bytes;
    available = new (ptr) Chunk{bytes, nullptr};
}
bool staged(const void *ptr) noexcept {
    return uintptr_t(ptr) - pinnedStart < pinnedBytes;
}
void *stage(size_t bytes) {
    if (strict()) denied("pinned workspace", bytes);
    std::lock_guard<std::mutex> guard(pinnedLock);
    if (bytes > (size_t(1) << 40)) denied("pinned size", bytes);
    size_t need = (bytes + 511) & ~size_t(255);
    for (auto **p = &available; *p; p = &(*p)->next) {
        Chunk *current = *p;
        if (current->bytes < need) continue;
        auto *raw = reinterpret_cast<unsigned char *>(current);
        if (current->bytes == need) *p = current->next;
        else *p = new (raw + need) Chunk{current->bytes - need, current->next};
        current->bytes = need;
        return raw + 256;
    }
    denied("pinned pool exhausted", bytes);
}
void unstage(void *ptr) noexcept {
    if (!ptr) return;
    auto *chunk = reinterpret_cast<Chunk *>(static_cast<unsigned char *>(ptr) - 256);
    std::lock_guard<std::mutex> guard(pinnedLock);
    Chunk *prev = nullptr;
    auto **p = &available;
    while (*p && uintptr_t(*p) < uintptr_t(chunk)) {
        prev = *p;
        p = &prev->next;
    }
    chunk->next = *p;
    *p = chunk;
    if (chunk->next && uintptr_t(chunk) + chunk->bytes == uintptr_t(chunk->next)) {
        chunk->bytes += chunk->next->bytes;
        chunk->next = chunk->next->next;
    }
    if (prev && uintptr_t(prev) + prev->bytes == uintptr_t(chunk)) {
        prev->bytes += chunk->bytes;
        prev->next = chunk->next;
    }
}
}
