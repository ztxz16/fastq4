#include "reader.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace fastq4::io {
namespace {
constexpr size_t window = 4 << 20;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct File {
    int fd = -1;
    uint64_t size = 0;
    ~File() { if (fd >= 0) close(fd); }
};
struct Block {
    int fd;
    uint64_t offset, end;
    size_t begin, limit;
};
struct Slot {
    cudaStream_t stream = nullptr;
    char *buffer = nullptr;
    void init() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMallocHost(&buffer, window));
    }
    ~Slot() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (buffer) cudaFreeHost(buffer);
    }
    void upload(const Block &b, const std::vector<Slice> &parts) {
        // A full CPU window is already at its final address. No staging or CUDA call.
        const auto &first = parts[b.begin];
        bool direct = !first.device && b.limit == b.begin + 1;
        if (!direct) {
            if (!stream) init();
            else check(cudaStreamSynchronize(stream));
        }
        auto target = direct ? static_cast<char *>(first.destination) : buffer;
        for (uint64_t pos = b.offset; pos < b.end;) {
            auto size = pread(b.fd, target + (pos - b.offset), b.end - pos, pos);
            if (size < 0 && errno == EINTR) continue;
            if (size <= 0) throw std::runtime_error("short read: " + parts[b.begin].path);
            pos += size;
        }
        if (direct) return;
        for (auto i = b.begin; i < b.limit; ++i) {
            const auto &p = parts[i];
            auto src = buffer + (p.offset - b.offset);
            if (p.device)
                check(cudaMemcpyAsync(p.destination, src, p.size, cudaMemcpyHostToDevice, stream));
            else
                std::memcpy(p.destination, src, p.size);
        }
    }
};
}
void read(std::vector<Slice> &parts, int workers, int device) {
    if (parts.empty()) return;
    const size_t original = parts.size();
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto p = parts[i];
        if (!p.destination || !p.size || p.offset + p.size < p.offset)
            throw std::invalid_argument("invalid slice: " + p.path);
        // Advise only fully contained, aligned regions, once per original
        // CPU table, before the first parallel read faults in the pages.
        constexpr uintptr_t page = 2u << 20;
        // Keep the system THP policy for multi-GiB tables. Forcing huge
        // pages on those can synchronously compact most of host RAM while
        // other loader threads are reading weights.
        if (i < original && !p.device && p.size >= 2 * page && p.size <= (size_t(1) << 30)) {
            auto base = reinterpret_cast<uintptr_t>(p.destination);
            auto start = (base + page - 1) & ~(page - 1);
            auto end = (base + p.size) & ~(page - 1);
            if (end > start) madvise(reinterpret_cast<void *>(start), end - start, MADV_HUGEPAGE);
        }
        if (p.size > window) {
            parts[i].size = window;
            parts.push_back({p.path, p.offset + window, p.size - window,
                             static_cast<char *>(p.destination) + window, p.device});
        }
    }
    std::sort(parts.begin(), parts.end(), [](const Slice &a, const Slice &b) {
        return a.path != b.path ? a.path < b.path : a.offset < b.offset;
    });
    std::map<std::string, File> files;
    std::vector<Block> blocks;
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto &p = parts[i];
        auto &f = files[p.path];
        if (f.fd < 0) {
            f.fd = open(p.path.c_str(), O_RDONLY | O_CLOEXEC);
            struct stat st{};
            if (f.fd < 0 || fstat(f.fd, &st) || st.st_size < 0)
                throw std::runtime_error("cannot open: " + p.path);
            f.size = st.st_size;
        }
        auto end = p.offset + p.size;
        if (end > f.size) throw std::runtime_error("slice exceeds EOF: " + p.path);
        if (!blocks.empty()) {
            Block &b = blocks.back();
            if (f.fd == b.fd && (p.device || parts[b.begin].device) && p.offset <= b.end + 4096 && end - b.offset <= window) {
                b.end = std::max(b.end, end);
                ++b.limit;
                continue;
            }
        }
        blocks.push_back({f.fd, p.offset, end, i, i + 1});
    }
    const bool gpu = std::any_of(parts.begin(), parts.end(), [](const Slice &p) { return p.device; });
    std::atomic<size_t> cursor{0};
    std::mutex errorMutex;
    std::exception_ptr error;
    auto run = [&] {
        try {
            if (gpu) check(cudaSetDevice(device));
            Slot slots[2];
            unsigned cycle = 0;
            for (;;) {
                auto index = cursor.fetch_add(1);
                if (index >= blocks.size()) break;
                slots[cycle++ & 1].upload(blocks[index], parts);
            }
            for (auto &slot : slots) if (slot.stream) check(cudaStreamSynchronize(slot.stream));
        } catch (...) {
            cursor.store(blocks.size());
            std::lock_guard<std::mutex> lock(errorMutex);
            if (!error) error = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int i = 1; i < std::min<int>(workers, blocks.size()); ++i)
            pool.emplace_back(run);
    } catch (...) {
        cursor.store(blocks.size());
        for (auto &t : pool) t.join();
        throw;
    }
    run();
    for (auto &t : pool) t.join();
    if (error) std::rethrow_exception(error);
}
}
