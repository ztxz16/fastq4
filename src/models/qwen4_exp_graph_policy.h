#pragma once
#include "core/environment.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_qsa.h"
#include "devices/cuda/moe-exchange.h"

namespace q4core {
inline bool Qwen4HasExchangeExperts(const std::vector<std::vector<Data *>> &weights) {
    return !weights.empty() && weights.front().size() > 2 && IsMoeExchangeWeight(weights.front()[2]);
}

// Capture and live dispatch must select the same layout and retention limits.
struct Qwen4ExpModel::GraphPolicy {
    static bool HybridGraphEnabled() {
        const char *value = ::q4core::Environment("FASTQ4_QWEN38_HYBRID_GRAPH");
        return !value || std::strcmp(value, "1") == 0;
    }
    static bool LocalHybridGraphEnabled(const Qwen4ExpModel &m) {
        return m.executionMode == ExecutionMode::Hybrid && !m.threadTpState && m.threadTpRank < 0 &&
            !m.hybridOwnedPp && m.dataType == FLOAT16 && !m.kvMemConfig.enabled &&
            GetBackendOptions().cudaGraph && !GetKVCacheInCPU() && m.deviceMap.size() == 1 &&
            Qwen4CudaOnlyDeviceMap(m.deviceMap) && HybridGraphEnabled();
    }
    // Single-row Exchange keeps its adaptive CPU/GPU split. Only the dense
    // graph and request descriptors are shared with device-only decoding.
    static bool StagedDecode(const Qwen4ExpModel &m) {
        return LocalHybridGraphEnabled(m) && !m.dflash && m.attentionDpRank < 0 &&
            m.linearConvKernel == 4 && m.head_k_dim == 128 && m.head_v_dim == 128 &&
            m.HasDeviceEmbedding() &&
            m.stagedNVFP4Layers.size() == size_t(m.block_cnt) && Qwen4HasExchangeExperts(m.weights) &&
            std::all_of(m.stagedNVFP4Layers.begin(), m.stagedNVFP4Layers.end(), [](bool v) { return v; });
    }

    static bool ShortQsa(const Qwen4ExpModel &m, size_t batch, int rows) {
        return rows > 0 && rows <= 8 && batch <= size_t(65535 / rows) &&
            m.dataType == FLOAT16 && !m.kvMemConfig.enabled &&
            !(m.servingCache && m.servingCache->preCapturingIndexedQsa) &&
            qwen4::SupportsShortQsa(m.num_key_value_heads, m.head_dim, m.indexerHeadDim, m.indexerCompressRatio);
    }

    static size_t IndirectCapacity(int capacity) {
        return std::max<size_t>(64, size_t(std::max(1, capacity)) * 2);
    }
};
} // namespace q4core
