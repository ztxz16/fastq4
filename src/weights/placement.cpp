#include <fastllm_runtime/host.h>
#include "core/runtime.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "placement.h"
#include "../peer_access.h"
#include "../../app/replay_policy.h"
#include "core/operators.h"
#include "cuda_common.cuh"
#include "moe_cache_config.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <thread>
#include <cstdio>
#include <stdexcept>

namespace fastq4 {
namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct Device {
    int old;
    explicit Device(int dev) { check(cudaGetDevice(&old)); check(cudaSetDevice(dev)); }
    ~Device() { cudaSetDevice(old); }
};
}
Placement::~Placement() {
    if (backing.empty()) return;
    int original = 0;
    cudaGetDevice(&original);
    if (peer >= 0) cudaSetDevice(peer);
    for (auto &s : backing) {
        if (peer >= 0) cudaFree(s.owner);
        else if (s.registered) {
            cudaHostUnregister(s.owner);
            flrt::host::release(s.owner, s.bytes);
        }
        else cudaFreeHost(s.owner);
    }
    cudaSetDevice(original);
}
// Fault in disjoint, huge-page-aligned regions concurrently before CUDA
// pins the pages. Fall back to ordinary mapped allocation on unsupported hosts.
static bool mapSlab(Placement::Slab &s) {
#ifndef __linux__
    if (flrt::host::topology().nodes.size() < 2) return false;
#endif
    auto *p = flrt::host::allocate(s.bytes);
    if (!p) return false;
    flrt::host::distribute(p, s.bytes);
#ifdef MADV_HUGEPAGE
    if (madvise(p, s.bytes, MADV_HUGEPAGE) == 0) {
        constexpr size_t tile = 2u << 20;
        constexpr int count = 8;
        auto touch = [&](int worker) {
            for (size_t i = tile * worker; i < s.bytes; i += count * tile)
                static_cast<volatile char *>(p)[i] = 0;
        };
        std::vector<std::thread> workers;
        try {
            for (int i = 1; i < count; ++i) workers.emplace_back(touch, i);
        } catch (...) {
            for (auto &t : workers) t.join();
            flrt::host::release(p, s.bytes);
            return false;
        }
        touch(0);
        for (auto &t : workers) t.join();
    }
#endif
    const auto rc = cudaHostRegister(p, s.bytes, cudaHostRegisterMapped);
    if (rc == cudaSuccess) {
        s.owner = p;
        s.registered = true;
        return true;
    }
    flrt::host::release(p, s.bytes);
    if (rc != cudaErrorMemoryAllocation && rc != cudaErrorNotSupported &&
        rc != cudaErrorInvalidValue) check(rc);
    cudaGetLastError();
    return false;
}
void *Placement::place(uint64_t bytes, void *&deviceAddress) {
    deviceAddress = nullptr;
    if (!options.strict || !hybrid || !bytes) return nullptr;
    bytes = (bytes + 255) & ~uint64_t(255);
    if (bytes <= localBudget) { localBudget -= bytes; return nullptr; }
    if (backing.empty() || backing.back().bytes - backing.back().used < bytes) {
        const uint64_t slabBytes = (peer < 0 && routeCache ? 512ull : 128ull) << 20;
        backing.push_back({nullptr, nullptr, std::max(slabBytes, bytes), 0});
        auto &s = backing.back();
        if (peer >= 0) {
            Device guard(peer);
            check(cudaMalloc(&s.owner,s.bytes));
            s.device = s.owner;
        } else {
            if (!mapSlab(s)) check(cudaHostAlloc(&s.owner,s.bytes,cudaHostAllocMapped));
            check(cudaHostGetDevicePointer(&s.device,s.owner,0));
        }
    }
    auto &slab = backing.back();
    auto offset = slab.used;
    slab.used += bytes;
    mapped += bytes;
    deviceAddress = static_cast<unsigned char *>(slab.device) + offset;
    return peer >= 0 ? nullptr : static_cast<unsigned char *>(slab.owner) + offset;
}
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
    if (!automatic && !allowMappedEmbedding) return;
    const auto &cfg = options;
    if (peer >= 0) {
        int count = 0;
        check(cudaGetDeviceCount(&count));
        if (!peer || peer >= count)
            throw std::invalid_argument("expert peer must be a visible GPU other than device 0");
    }
    constexpr uint64_t MiB=1ull<<20;
    size_t available, total;
    if (cudaMemGetInfo(&available,&total)!=cudaSuccess)
        throw std::runtime_error("cannot query available CUDA memory");
    uint64_t limit = ceiling ? std::min<uint64_t>(available,ceiling) : available;
    if (cfg.strict) {
        limit = std::min(limit, uint64_t(double(total) * gpuRatio));
        keepFree = available - limit;
    }
    // Conservative Qwen4-35B estimates. Keep untied input/output tables,
    // graph workspaces, recurrent state and paged attention separate.
    uint64_t attention = uint64_t(tokens) * 24 * 1024 + batch * 72 * MiB;
    uint64_t workspace = 1700 * MiB + uint64_t(chunk) * 270 * 1024;
    if (cfg.patches) workspace += 512 * MiB + uint64_t(cfg.patches)*128*1024;
    workspace += batchWorkspaceMiB(batch)*MiB;
    if (cfg.strict) {
        if (packedExperts) workspace += stackedWorkspaceMiB(chunk)*MiB;
        const int drafts = draftPath.empty() ? cfg.mtp : (cfg.block ? cfg.block - 1 : 7);
        const int context = tokens / batch;
        workspace += extraGraphMiB(context,packedExperts ? 4096 : chunk,batch)*MiB;
        if (cfg.prefix) workspace += 66 * MiB * batch;
        workspace += draftWorkspaceMiB(batch,context,drafts,draftPath.empty())*MiB;
        if (!draftPath.empty()) workspace += 1024*MiB + uint64_t(tokens)*5120;
    }
    if (onDeviceTable) fixed += table;
    const uint64_t reserved = fixed + attention + workspace;
    const uint64_t budget = limit > reserved ? limit - reserved : 0;
    const bool needsCache = budget < experts + experts/16;
    // Keep the embedding on device when there is room. Manual expert
    // placement never spills experts or changes the requested device map.
    if (allowMappedEmbedding && experts && fixed &&
        (budget < experts || (automatic && needsCache && cfg.mtp))) {
        q4core::SetCudaEmbedding(false);
        if (!automatic && chunk > q4core::qwen4::HyperPrefillTileRows) q4core::SetCudaSlabMB(64);
    }
    if (!automatic) return;
    if (!experts || !fixed) throw std::invalid_argument("unrecognized checkpoint layout, specify --moe");
    hybrid = needsCache;
    uint64_t cache = 0;
    if (hybrid && cfg.strict) {
        if (!direct || (nvfp4 && Q4CudaRuntimeArch() != 120))
            throw std::invalid_argument("strict overflow needs direct safetensors weights and a supported GPU layout");
        if (limit <= reserved)
            throw std::invalid_argument("insufficient strict GPU budget for backbone and KV, reduce context, batch or chunk");
        localBudget = budget*16/17;
        if (peer >= 0 && !enablePeer(peer)) {
            std::fprintf(stderr, "[fastq4] No access to expert peer %d, using mapped host experts.\n", peer);
            peer = -1;
        }
        if (packedPrefill && peer < 0 && nvfp4 && batch == 1 && !cfg.mtp) {
            // Keep an immutable, packed source for arbitrary replacements.
            // Input embedding accesses are sparse even during verification.
            routeCache = true;
            localBudget = 0;
            q4core::SetCudaEmbedding(false);
            q4core::SetCudaSlabMB(32);
        }
        if (peer >= 0) {
            size_t freePeer, totalPeer;
            {
                Device other(peer);
                check(cudaMemGetInfo(&freePeer,&totalPeer));
            }
            if (freePeer < experts+experts/16-localBudget+256*MiB)
                throw std::runtime_error("insufficient memory on expert peer");
        }
    } else if (hybrid) {
        if (limit < fixed + 1024*MiB)
            throw std::invalid_argument("GPU budget too low even with host experts, reduce context or use a smaller checkpoint");
        q4core::SetMoeDeviceMap({{"cpu",1}});
        q4core::SetCudaSlabMB(64);
        if (budget >= 256*MiB) {
            cache = std::min(budget*7/8, experts);
            q4core::SetMoeCudaCacheBytes(cache);
            // Preserve an explicit memory target when the runtime grows
            // the NVFP4 cache using the free KV tail during warmup.
            if (nvfp4) q4core::SetMoeCudaCacheReserve(0, available-limit+512*MiB);
        }
    }
    std::fprintf(stderr,
        "fastq4 auto device=%s free=%.0f target=%.0f fixed=%.0f table=%.0f experts=%.0f kv=%.0f workspace=%.0f cache=%.0f MiB\n",
        hybrid ? (cfg.strict ? (peer >= 0 ? "peer" : "mapped-host") : "hybrid") : "gpu", double(available)/MiB, double(limit)/MiB, double(fixed)/MiB,
        double(table)/MiB, double(experts)/MiB, double(attention)/MiB, double(workspace)/MiB, double(cache)/MiB);
}
}
