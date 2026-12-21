#pragma once
#include "devices/numas/host_memory.h"
#include <utility>

namespace q4core {
    struct AliveThreadPool;
    struct NumaConfig {
        int numaCnt = 1;
        int threads = -1;
        std::vector <std::vector <std::pair <int, int> > > numaToCpuDict; // { numaId -> {(threadId, cpuId)} }
        std::vector <int> threadIdToNumaDict; // {threadId -> numaId}

        NumaConfig() = default;
        // A null pool selects a single shard without changing worker affinity.
        NumaConfig(int threads, AliveThreadPool *pool);
    };
}
