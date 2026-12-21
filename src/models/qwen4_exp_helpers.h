#pragma once
#include "qwen4_exp.h"
#include "devices/disk/diskdevice.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "qwen4_exp_execution.h"
#include "models/qwen4_paged_cache.h"
#include "executor.h"
#include "utils/recurrent_prefix_cache.h"
#include "cuda_common.cuh"

namespace q4core {
    inline int Qwen4NextCacheCapacity(int currentCapacity,
                               int requiredCapacity,
                               int quantum, int maxGrowth) {
        Q4Check(currentCapacity >= 0 &&
                        requiredCapacity >= 0 && quantum > 0 &&
                        maxGrowth >= quantum,
                        "Qwen4-Exp cache growth received invalid limits.\n");
        if (requiredCapacity <= currentCapacity) {
            return currentCapacity;
        }

        const int64_t base = std::max<int64_t>(
            currentCapacity, requiredCapacity);
        const int64_t growth = std::min<int64_t>(
            maxGrowth, std::max<int64_t>(quantum, base / 2));
        const int64_t limit = std::numeric_limits<int>::max();
        const int64_t target = std::min(limit, base + growth);
        int64_t rounded = target;
        if (target <= limit - (quantum - 1)) {
            rounded = ((target + quantum - 1) / quantum) * quantum;
        }
        rounded = std::min(rounded, limit);
        return std::max(requiredCapacity, (int)rounded);
    }

    inline bool Qwen4HostOnlyDeviceMap(
            const std::map<std::string, int> &deviceMap) {
        bool hasHost = false;
        for (const auto &item : deviceMap) {
            if (item.second <= 0) continue;
            if (item.first != "cpu" && item.first != "numa" &&
                item.first.rfind("numa:", 0) != 0) return false;
            hasHost = true;
        }
        return hasHost;
    }

    inline long long Qwen4PrefixSnapshotByteLimit(size_t ranks) {
        return (RecurrentPrefixLimit("FASTQ4_PREFIX_CACHE_SNAPSHOT_MAX_MB", 4096) *
                (1LL << 20)) / static_cast<long long>(ranks);
    }

    inline const std::string kMtpPackedGateName = kQwen4MtpExpertPrefix + "gate_up_proj";
    inline const std::string kMtpPackedDownName = kQwen4MtpExpertPrefix + "down_proj";

    inline int Qwen4DictInt(const std::map<std::string, std::string> &dicts,
                     const std::string &key, int defaultValue) {
        auto it = dicts.find(key);
        if (it == dicts.end() || it->second.empty() || it->second == "None") {
            return defaultValue;
        }
        return std::atoi(it->second.c_str());
    }

    inline void Qwen4ResetCacheTensor(Data &cache, bool linear) {
        const DataType dataType = cache.dataType;
        const long long cacheUid = cache.cacheUid;
        if (cache.multiDeviceData) {
            for (auto &item : cache.multiDeviceDatas) {
                delete item.second;
            }
            cache.multiDeviceDatas.clear();
            cache.multiDeviceData = false;
        }
        Qwen4ReleasePagedReference(cache);
        cache.FreeSpace();
        cache = Data(dataType);
        cache.cacheUid = cacheUid;
        cache.isKVCache = true;
        cache.isLinearAttention = linear;
    }
    // The scheduler may prefetch a full chunk before the prefix cache
    // splits off the final token. Consume the exact leading rows of the
    // existing read instead of submitting a second (nearly identical) one.
    inline bool CoversPleRows(const DiskEmbeddingRowReader::Ticket &ticket, const std::vector<int32_t> &rows) {
        return ticket.values.valid() && ticket.rows.size() >= rows.size() &&
               std::equal(rows.begin(), rows.end(), ticket.rows.begin());
    }

    inline bool Qwen4PackedPromptRows(const Data &x) {
        return !x.multiDeviceData && x.dims.size() == 3 && x.dims[0] == 1 &&
               x.strides.size() == 3 && x.strides[1] == size_t(x.dims[2]) && x.strides[2] == 1;
    }

    inline bool Qwen4CompactTpPrefill(int sequence) {
        return sequence >= qwen4::HyperPrefillTileRows && qwen4ThreadTpExecution && qwen4::PreferCompactTpMemory();
    }

    inline void Qwen4SplitCpu(const Data &input, int axis, int start, int end, Data &output) {
        GetExecutor()->RunOnDevice("cpu", Op::Split,
            {{"input", const_cast<Data*>(&input)}, {"output", &output}},
            {}, {{"axis", axis}, {"start", start}, {"end", end}});
    }

    struct Qwen4KvPoolBudget {
        int64_t hotTokens, mapBytes;
        Qwen4KvPoolBudget(int64_t tokens, int64_t slots, int lookahead, int residentTokens) {
            constexpr int page = Qwen4KvMem::pageTokens;
            const int64_t logical = (tokens + slots * (lookahead + page - 1)) / page;
            const int64_t hot = std::min(logical, slots * residentTokens / page);
            hotTokens = hot * page;
            mapBytes = (3 * logical + 2 * hot + 4 * slots) * sizeof(int) + 2 * slots * sizeof(uint64_t);
        }
    };

    inline constexpr int kInplaceKvMemRecords = 3;
} // namespace q4core
