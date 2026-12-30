#include "reader.h"
#include "file.h"
#include <fastllm_runtime/placement.h>
#include <algorithm>
#include <map>
#include <stdexcept>

namespace fastq4::io {
namespace {
constexpr size_t window = 4 << 20;
struct File {
    int fd = -1;
    uint64_t size = 0;
    ~File() { if (fd >= 0) closeRead(fd); }
};
struct Block {
    int fd;
    uint64_t offset;
    size_t bytes, begin, limit;
    int device;
};
}
void read(std::vector<Slice> &parts, int workers, int device) {
    if (parts.empty()) return;
    if (workers < 1) throw std::invalid_argument("positive reader count required");
    const size_t original = parts.size();
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto p = parts[i];
        if (!p.destination || !p.size || p.offset + p.size < p.offset)
            throw std::invalid_argument("invalid slice: " + p.path);
#ifndef _WIN32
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
#endif
        if (p.size > window) {
            parts[i].size = window;
            parts.push_back({p.path, p.offset + window, p.size - window,
                             static_cast<char *>(p.destination) + window, p.device, p.convert});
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
            f.fd = openRead(p.path);
            const auto length = f.fd < 0 ? -1 : fileBytes(f.fd);
            if (length < 0)
                throw std::runtime_error("cannot open: " + p.path);
            f.size = length;
        }
        auto end = p.offset + p.size;
        if (end > f.size) throw std::runtime_error("slice exceeds EOF: " + p.path);
        if (p.device && device < 0) throw std::invalid_argument("GPU slice without a device");
        // Coalesce GPU reads without introducing a staging copy for CPU weights.
        if (p.device && !blocks.empty()) {
            Block &b = blocks.back();
            if (f.fd == b.fd && b.device == device && p.offset <= b.offset + b.bytes + 4096 &&
                end - b.offset <= window) {
                b.bytes = std::max(b.bytes, size_t(end - b.offset));
                ++b.limit;
                continue;
            }
        }
        blocks.push_back({f.fd, p.offset, size_t(p.size), i, i + 1, p.device ? device : -1});
    }
    flrt::io::loadByDevice(blocks, workers, [](const Block &b) { return b.device; },
        [&](const Block &b, flrt::io::UploadWindows *windows) {
            const auto &first = parts[b.begin];
            if (!windows) {
                if (!readExact(b.fd, first.destination, b.bytes, b.offset))
                    throw std::runtime_error("short read: " + first.path);
                if (first.convert) first.convert(first.destination, first.size);
                return;
            }
            const auto slot = windows->acquire(b.bytes);
            if (!readExact(b.fd, slot.data, b.bytes, b.offset))
                throw std::runtime_error("short read: " + first.path);
            for (auto i = b.begin; i < b.limit; ++i) {
                const auto &p = parts[i];
                auto src = slot.data + (p.offset - b.offset);
                if (p.convert) p.convert(src, p.size);
                flrt::io::UploadWindows::check(cudaMemcpyAsync(p.destination, src, p.size,
                                                   cudaMemcpyHostToDevice, slot.stream));
            }
        });
}
}
