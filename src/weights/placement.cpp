#include "placement.h"
#include "fastllm.h"
#include "moe_cache_config.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace fastq4 {
void Placement::observe(const std::string &name, uint64_t n, bool packed) {
    if (name.find("ngram_embedding.") != std::string::npos ||
        name.find("ple_embedding.weight") != std::string::npos ||
        name == "per_layer_token_embd.weight") {
        table += n;
    } else if (name.find(".mlp.experts.") != std::string::npos ||
               name.find("_exps.weight") != std::string::npos) {
        experts += n;
        nvfp4 |= packed;
    } else {
        fixed += n;
    }
}
void Placement::apply() {
    if (!automatic) return;
    constexpr uint64_t MiB=1ull<<20;
    size_t available, total;
    if (cudaMemGetInfo(&available,&total)!=cudaSuccess)
        throw std::runtime_error("cannot query available CUDA memory");
    uint64_t limit = ceiling ? std::min<uint64_t>(available,ceiling) : available;
    // Conservative Qwen4-35B estimates. Keep untied input/output tables,
    // graph workspaces, recurrent state and paged attention separate.
    uint64_t attention = uint64_t(tokens) * 24 * 1024 + batch * 72 * MiB;
    uint64_t workspace = 1700 * MiB + uint64_t(chunk) * 270 * 1024;
    if (patches) workspace += 512 * MiB + uint64_t(patches)*128*1024;
    if (batch >= 8) workspace += (batch > 16 ? 2560 : 1280)*MiB;
    if (onDeviceTable) fixed += table;
    uint64_t reserved = fixed + attention + workspace;
    if (!experts || !fixed) throw std::invalid_argument("unrecognized checkpoint layout, specify --moe");
    uint64_t budget = limit > reserved ? limit - reserved : 0;
    hybrid = budget < experts + experts/16;
    uint64_t cache = 0;
    if (hybrid) {
        if (limit < fixed + 1024*MiB)
            throw std::invalid_argument("GPU budget too low even with host experts, reduce context or use a smaller checkpoint");
        fastllm::SetMoeDeviceMap({{"cpu",1}});
        fastllm::SetCudaSlabMB(64);
        if (budget >= 256*MiB) {
            cache = std::min(budget*7/8, experts);
            fastllm::SetMoeCudaCacheBytes(cache);
            // Preserve an explicit memory target when the runtime grows
            // the NVFP4 cache using the free KV tail during warmup.
            if (nvfp4) fastllm::SetMoeCudaCacheReserve(0, available-limit+512*MiB);
        }
    }
    std::fprintf(stderr,
        "fastq4 auto device=%s free=%.0f target=%.0f fixed=%.0f table=%.0f experts=%.0f kv=%.0f workspace=%.0f cache=%.0f MiB\n",
        hybrid ? "hybrid" : "gpu", double(available)/MiB, double(limit)/MiB, double(fixed)/MiB,
        double(table)/MiB, double(experts)/MiB, double(attention)/MiB, double(workspace)/MiB, double(cache)/MiB);
}
}
