#include "devices/numas/host_memory.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <dirent.h>
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/syscall.h>
#endif

namespace q4core {
size_t HostPageSize() {
    static const size_t page = []() -> size_t {
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return info.dwPageSize;
#else
        return size_t(getpagesize());
#endif
    }();
    return page;
}

void *AllocateHostPages(size_t bytes) {
    if (!bytes) return nullptr;
#ifdef _WIN32
    return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

void FreeHostPages(void *p, size_t bytes) {
    if (!p) return;
#ifdef _WIN32
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, bytes);
#endif
}

#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_mbind) && defined(SYS_set_mempolicy)
namespace {
// Linux NUMA policies use arrays of native unsigned long. A kernel requiring
// a larger mask rejects the query and we retain ordinary host placement.
constexpr int maxNodes = hostNodeMaskBits;
struct NodeMask {
    static constexpr int bits = 8 * sizeof(unsigned long);
    unsigned long mask[maxNodes / bits]{};
    void add(int id) { mask[id / bits] |= 1ul << (id % bits); }
    bool contains(int id) const { return mask[id / bits] & (1ul << (id % bits)); }
    bool apply(void *ptr, size_t bytes, int mode = MPOL_BIND, unsigned flags = 0) const {
        return syscall(SYS_mbind, ptr, bytes, mode, mask, maxNodes, flags) == 0;
    }
    bool setThread() const {
        return syscall(SYS_set_mempolicy, MPOL_BIND, mask, maxNodes) == 0;
    }
};

std::vector<HostMoeNode> DiscoverHostNodes() {
    cpu_set_t cpus;
    NodeMask allowed, policy;
    int mode = MPOL_DEFAULT;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) != 0 || CPU_COUNT(&cpus) < 2 ||
        syscall(SYS_get_mempolicy, nullptr, allowed.mask, maxNodes, nullptr, MPOL_F_MEMS_ALLOWED) != 0 ||
        syscall(SYS_get_mempolicy, &mode, policy.mask, maxNodes, nullptr, 0) != 0 ||
        (mode & MPOL_F_RELATIVE_NODES)) return {};
    std::vector<HostMoeNode> nodes;
    for (int id = 0; id < maxNodes; ++id) {
        if (!allowed.contains(id) ||
            ((mode & ~MPOL_F_STATIC_NODES) == MPOL_BIND && !policy.contains(id))) continue;
        nodes.push_back({id, {}});
    }
    if (nodes.size() < 2) return {};
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &cpus)) continue;
        int id = HostCpuNode(cpu);
        for (auto &node : nodes)
            if (node.id == id) node.cpus.push_back(cpu);
    }
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(),
        [](const HostMoeNode &n) { return n.cpus.empty(); }), nodes.end());
    if (nodes.size() < 2) return {};
    // Containers may allow topology queries but deny mbind. Probe a private,
    // untouched page before publishing any shard count or changing affinity.
    void *probe = AllocateHostPages(HostPageSize());
    if (!probe) return {};
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [probe](const HostMoeNode &n) {
        NodeMask mask;
        mask.add(n.id);
        return !mask.apply(probe, HostPageSize());
    }), nodes.end());
    FreeHostPages(probe, HostPageSize());
    return nodes;
}
NodeMask Shards(int first, int count) {
    NodeMask nodes;
    for (int i = 0; i < count; ++i) nodes.add(HostMoeNodes().at(first + i).id);
    return nodes;
}
}

const std::vector<HostMoeNode> &HostMoeNodes() {
    // Snapshot the caller's allowance before workers pin themselves.
    static const auto nodes = DiscoverHostNodes();
    return nodes;
}
int HostCpuNode(int cpu) {
    char path[96];
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", cpu);
    DIR *dir = opendir(path);
    if (!dir) return -1;
    int id = -1;
    while (auto *entry = readdir(dir)) {
        char tail;
        if (std::sscanf(entry->d_name, "node%d%c", &id, &tail) == 1) break;
        id = -1;
    }
    closedir(dir);
    return id;
}
void BindHostWorker(int cpu, int node) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
        std::perror("fastq4: host worker affinity");
    NodeMask mask;
    mask.add(node);
    mask.setThread(); // Optional. Expert mappings already have their own policy.
}
bool PrepareHostShards(void *p, size_t bytes) {
    return madvise(p, bytes, MADV_NOHUGEPAGE) == 0;
}
bool BindHostShard(void *p, size_t bytes, int shard) {
    return Shards(shard, 1).apply(p, bytes);
}
bool FinishHostShards(void *p, size_t bytes, int count) {
    // Merge VMAs without moving any already populated page.
    return Shards(0, count).apply(p, bytes);
}
bool PlaceHostExchange(void *p, size_t bytes, int count, int shard) {
    if (!p || count < 2) return false;
    // Only move complete payload pages, never allocator headers or neighbours.
    const size_t page = HostPageSize();
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uintptr_t begin = (addr + page - 1) / page * page;
    const uintptr_t end = (addr + bytes) / page * page;
    if (begin >= end) return false;
    p = reinterpret_cast<void *>(begin);
    const unsigned flags = MPOL_MF_MOVE | MPOL_MF_STRICT;
    return (shard >= 0 && Shards(shard % count, 1).apply(p, end - begin, MPOL_BIND, flags)) ||
           Shards(0, count).apply(p, end - begin, MPOL_INTERLEAVE, flags);
}
HostPackingPolicy::HostPackingPolicy() {
    static_assert(sizeof(saved) * 8 == maxNodes);
    if (syscall(SYS_get_mempolicy, &mode, saved, maxNodes, nullptr, 0) != 0 ||
        (mode != MPOL_DEFAULT && mode != MPOL_BIND && mode != MPOL_PREFERRED && mode != MPOL_LOCAL))
        mode = -1;
}
bool HostPackingPolicy::bind(int shard) {
    if (mode < 0 || !Shards(shard, 1).setThread()) return false;
    changed = true;
    return true;
}
bool HostPackingPolicy::restore() {
    if (!changed) return true;
    const bool empty = mode == MPOL_DEFAULT || mode == MPOL_LOCAL;
    if (syscall(SYS_set_mempolicy, mode, empty ? nullptr : saved, empty ? 0 : maxNodes) != 0)
        return false;
    changed = false;
    return true;
}
#else
const std::vector<HostMoeNode> &HostMoeNodes() {
    static const std::vector<HostMoeNode> nodes;
    return nodes;
}
int HostCpuNode(int) { return -1; }
void BindHostWorker(int, int) {}
bool PrepareHostShards(void *, size_t) { return false; }
bool BindHostShard(void *, size_t, int) { return false; }
bool FinishHostShards(void *, size_t, int) { return false; }
bool PlaceHostExchange(void *, size_t, int, int) { return false; }
HostPackingPolicy::HostPackingPolicy() = default;
bool HostPackingPolicy::bind(int) { return false; }
bool HostPackingPolicy::restore() { return true; }
#endif
HostPackingPolicy::~HostPackingPolicy() {
    if (!restore()) std::perror("fastq4: cannot restore MoE loader thread memory policy");
}
} // namespace q4core
