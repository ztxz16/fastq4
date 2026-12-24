#pragma once
#include <fastllm_runtime/host.h>

namespace q4core {
inline int HostMoeShards(int threads) {
    return threads < 2 ? 1 : flrt::host::topology().shards(threads);
}
inline int HostCpuNode(int cpu) { return flrt::host::topology().nodeForCpu(cpu); }
inline size_t HostPageSize() { return flrt::host::pageSize(); }
inline void *AllocateHostPages(size_t bytes) { return flrt::host::allocate(bytes); }
inline void FreeHostPages(void *p, size_t bytes) { flrt::host::release(p, bytes); }
bool PrepareHostShards(void *address, size_t bytes);
bool BindHostShard(void *address, size_t bytes, int shard);
bool FinishHostShards(void *address, size_t bytes, int count);
bool PlaceHostExchange(void *address, size_t bytes, int count, int shard);

class HostPackingPolicy {
    flrt::host::ScopedPolicy policy;
public:
    bool bind(int shard);
    bool restore() { return policy.restore(); }
};
} // namespace q4core
