#include "core/runtime.h"
#include "devices/cpu/alivethreadpool.h"
#include "numas.h"

namespace q4core {
    struct BindCPUOp : MultiThreadBaseOp {
        int cpuId, node;
        BindCPUOp(int cpuId, int node) : cpuId(cpuId), node(node) {}
        void Run() override { flrt::host::pinWorker(cpuId, node); }
    };

    NumaConfig::NumaConfig(int threads, AliveThreadPool *pool) {
        numaCnt = pool ? HostMoeShards(threads) : 1;
        this->threads = threads;
        if (numaCnt == 1) {
            threadIdToNumaDict.assign(threads, 0);
            numaToCpuDict.resize(1);
            for (int i = 0; i < threads; ++i) numaToCpuDict[0].emplace_back(i, -1);
            return;
        }
        const auto &t = flrt::host::topology();
        numaToCpuDict.resize(numaCnt);
        threadIdToNumaDict.resize(this->threads);
        std::vector<BindCPUOp> ops;
        ops.reserve(this->threads);
        for (int i = 0; i < numaCnt; ++i) {
            const auto &cpus = t.cpus[i];
            const int workers = threads / numaCnt + (i < threads % numaCnt);
            for (int j = 0; j < workers; ++j) {
                const int worker = int(ops.size());
                const int cpu = cpus[j % cpus.size()];
                threadIdToNumaDict[worker] = i;
                numaToCpuDict[i].emplace_back(worker, cpu);
                ops.emplace_back(cpu, t.nodes[i]);
            }
        }
        for (int i = 0; i < this->threads; ++i) pool->PushOp(i, &ops[i]);
        for (int i = 0; i < this->threads; ++i) pool->Wait(i);
    }
}
