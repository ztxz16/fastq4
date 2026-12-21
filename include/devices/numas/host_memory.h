#pragma once
#include <cstddef>
#include <vector>

namespace q4core {
inline constexpr int hostNodeMaskBits = 1024;
struct HostMoeNode {
    int id;
    std::vector<int> cpus;
};

// The row packers require equal, tile-aligned shards. Never create an empty
// worker group or split the power-of-two expert widths into e.g. three parts.
inline int HostShardCount(int nodes, int threads) {
    int count = 1;
    while (count <= nodes / 2 && count <= threads / 2) count *= 2;
    return count;
}

const std::vector<HostMoeNode> &HostMoeNodes();
inline int HostMoeShards(int threads) {
    return threads < 2 ? 1 : HostShardCount(int(HostMoeNodes().size()), threads);
}

int HostCpuNode(int cpu);
void BindHostWorker(int cpu, int node);

// Each mapping owns whole pages so CUDA registrations cannot overlap.
// The mapping owner passes the original allocation size on release.
size_t HostPageSize();
void *AllocateHostPages(size_t bytes);
void FreeHostPages(void *address, size_t bytes);
bool PrepareHostShards(void *address, size_t bytes);
bool BindHostShard(void *address, size_t bytes, int shard);
bool FinishHostShards(void *address, size_t bytes, int count);
bool PlaceHostExchange(void *address, size_t bytes, int count, int shard);

// Save the loader's memory policy during first-touch packing. Systems that
// cannot set a thread policy can still bind the individual page ranges.
class HostPackingPolicy {
    static constexpr size_t words = hostNodeMaskBits / (8 * sizeof(unsigned long));
    unsigned long saved[words]{};
    int mode = -1;
    bool changed = false;
public:
    HostPackingPolicy();
    HostPackingPolicy(const HostPackingPolicy &) = delete;
    HostPackingPolicy &operator=(const HostPackingPolicy &) = delete;
    bool bind(int shard);
    bool restore();
    ~HostPackingPolicy();
};
} // namespace q4core
