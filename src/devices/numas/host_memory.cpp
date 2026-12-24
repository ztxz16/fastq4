#include "devices/numas/host_memory.h"
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace q4core {
static flrt::host::NodeSet Shards(int first, int count) {
    flrt::host::NodeSet mask;
    const auto &nodes = flrt::host::topology().nodes;
    for (int i = 0; i < count; ++i) mask.add(nodes.at(first + i));
    return mask;
}
bool HostPackingPolicy::bind(int shard) {
    return policy.bind(Shards(shard, 1));
}
bool PrepareHostShards(void *p, size_t bytes) {
#ifdef MADV_NOHUGEPAGE
    return madvise(p, bytes, MADV_NOHUGEPAGE) == 0;
#else
    return false; // separate node-local allocations
#endif
}
bool BindHostShard(void *p, size_t bytes, int shard) {
    return Shards(shard, 1).bind(p, bytes);
}
bool FinishHostShards(void *p, size_t bytes, int count) {
    return Shards(0, count).bind(p, bytes);
}
bool PlaceHostExchange(void *p, size_t bytes, int count, int shard) {
    if (!p || count < 2) return false;
    const size_t page = HostPageSize();
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if (!page || addr > UINTPTR_MAX - page || addr > UINTPTR_MAX - bytes) return false;
    const uintptr_t begin = (addr + page - 1) / page * page;
    const uintptr_t end = (addr + bytes) / page * page;
    if (begin >= end) return false;
    p = reinterpret_cast<void *>(begin);
    return (shard >= 0 && Shards(shard % count, 1).bind(p, end - begin, true)) ||
           Shards(0, count).bind(p, end - begin, true, true);
}
} // namespace q4core
