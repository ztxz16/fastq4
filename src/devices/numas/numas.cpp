#include "core/runtime.h"
#include "devices/cpu/alivethreadpool.h"
#include "numas.h"
#include <fstream>
#include <map>

namespace q4core {
    static bool ReadSysfsInt(const std::string &path, int &value) {
        std::ifstream input(path);
        input >> value;
        return !input.fail();
    }

    static std::vector<int> SpreadCpusAcrossLastLevelCaches(
            const std::vector<int> &cpuIds) {
        struct CoreGroup {
            std::vector<int> cpuIds;
        };
        struct CacheGroup {
            std::vector<CoreGroup> cores;
            std::map<int, int> coreToIndex;
        };

        std::vector<CacheGroup> caches;
        std::map<int, int> cacheToIndex;
        for (int cpuId : cpuIds) {
            const std::string cpuPath =
                "/sys/devices/system/cpu/cpu" + std::to_string(cpuId);
            int cacheId = -1;
            int coreId = -1;
            if (!ReadSysfsInt(cpuPath + "/cache/index3/id", cacheId) ||
                !ReadSysfsInt(cpuPath + "/topology/core_id", coreId)) {
                return cpuIds;
            }

            auto cacheIt = cacheToIndex.find(cacheId);
            if (cacheIt == cacheToIndex.end()) {
                int cacheIndex = (int)caches.size();
                cacheToIndex[cacheId] = cacheIndex;
                caches.emplace_back();
                cacheIt = cacheToIndex.find(cacheId);
            }
            CacheGroup &cache = caches[cacheIt->second];
            auto coreIt = cache.coreToIndex.find(coreId);
            if (coreIt == cache.coreToIndex.end()) {
                int coreIndex = (int)cache.cores.size();
                cache.coreToIndex[coreId] = coreIndex;
                cache.cores.emplace_back();
                coreIt = cache.coreToIndex.find(coreId);
            }
            cache.cores[coreIt->second].cpuIds.push_back(cpuId);
        }

        if (caches.size() <= 1) {
            return cpuIds;
        }

        size_t maxCores = 0;
        size_t maxThreadsPerCore = 0;
        for (const CacheGroup &cache : caches) {
            maxCores = std::max(maxCores, cache.cores.size());
            for (const CoreGroup &core : cache.cores) {
                maxThreadsPerCore =
                    std::max(maxThreadsPerCore, core.cpuIds.size());
            }
        }

        std::vector<int> spreadCpuIds;
        spreadCpuIds.reserve(cpuIds.size());
        // Select one physical core from every LLC before taking the next core
        // from an already-used LLC.  SMT siblings are considered only after
        // every physical core has been selected.
        for (size_t sibling = 0; sibling < maxThreadsPerCore; sibling++) {
            for (size_t core = 0; core < maxCores; core++) {
                for (const CacheGroup &cache : caches) {
                    if (core < cache.cores.size() &&
                        sibling < cache.cores[core].cpuIds.size()) {
                        spreadCpuIds.push_back(
                            cache.cores[core].cpuIds[sibling]);
                    }
                }
            }
        }
        return spreadCpuIds.size() == cpuIds.size() ? spreadCpuIds : cpuIds;
    }

    struct BindCPUOp : MultiThreadBaseOp {
        int cpuId, node;
        BindCPUOp(int cpuId, int node) : cpuId(cpuId), node(node) {}
        void Run() override { BindHostWorker(cpuId, node); }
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
        const auto &nodes = HostMoeNodes();
        numaToCpuDict.resize(numaCnt);
        threadIdToNumaDict.resize(this->threads);
        std::vector<BindCPUOp> ops;
        ops.reserve(this->threads);
        for (int i = 0; i < numaCnt; ++i) {
            const auto cpus = SpreadCpusAcrossLastLevelCaches(nodes[i].cpus);
            const int workers = threads / numaCnt + (i < threads % numaCnt);
            for (int j = 0; j < workers; ++j) {
                const int worker = int(ops.size());
                const int cpu = cpus[j % cpus.size()];
                threadIdToNumaDict[worker] = i;
                numaToCpuDict[i].emplace_back(worker, cpu);
                ops.emplace_back(cpu, nodes[i].id);
            }
        }
        for (int i = 0; i < this->threads; ++i) pool->PushOp(i, &ops[i]);
        for (int i = 0; i < this->threads; ++i) pool->Wait(i);
    }
}
