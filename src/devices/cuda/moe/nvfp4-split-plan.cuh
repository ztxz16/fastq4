#pragma once
#include "devices/cuda/nvfp4-split-policy.h"
#include "devices/cuda/cuda-expert-cache.cuh"
#include "devices/moe_decode_scheduler.h"
#include <fastllm_runtime/moe/exchange_gemm.cuh>

// A single device cache serializes the
// captured layers. Replays share one CPU mailbox and one GPU scratch area.
namespace {
constexpr int kSplitMaxTopK = q4core::MoeDecodeScheduler::maxExperts;
struct NVFP4SplitRules {
    int cpuByMiss[kSplitMaxTopK + 1][kSplitMaxTopK + 1];
    int probeCpu, admitCold;
};

struct NVFP4SplitBox {
    alignas(64) unsigned published;
    alignas(64) unsigned ready;
    int table, count;
    int ids[kSplitMaxTopK], routes[kSplitMaxTopK], homes[kSplitMaxTopK];
    alignas(64) NVFP4SplitRules rules;
};

// The scratch rows immediately following this header are accessed as float4.
struct alignas(16) NVFP4SplitStep {
    unsigned long long start;
    int32_t gpuIds[kSplitMaxTopK];
    unsigned cpuMask;
    int misses, admitCold;
};

using NVFP4Reuse = q4core::NVFP4Reuse;
struct NVFP4Admission {
    static constexpr bool selective = true;
    const NVFP4Reuse *history;
    int layers;
    NVFP4SplitStep *plan;

    __device__ unsigned long long Rank(int key, unsigned long long age, unsigned long long tick) const {
        if (key < 0) return 0;
        const auto value = NVFP4Reuse::Score(history[key].Recent(NVFP4Reuse::Sweep(tick, layers)));
        return (static_cast<unsigned long long>(value) << 56) | (age & ((1ull << 56) - 1));
    }
    __device__ bool Keep(int key, int victim, unsigned long long tick) const {
        if (victim < 0) return true;
        const auto now = NVFP4Reuse::Sweep(tick, layers);
        const auto prior = history[victim].Recent(now);
        // When even a single CPU miss is slower than refilling the GPU,
        // don't repeatedly stage the same key while untouched slots exist.
        if (!prior && plan && plan->admitCold) return true;
        return NVFP4Reuse::Admit(history[key].Recent(now), prior);
    }
    __device__ void Bypass() const {}
};

__device__ __forceinline__ unsigned long long NVFP4SplitClock() {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

// The first warp resolves all routes together. When every GPU route already
// has a slot we can commit its age here, without running a second lookup.
// Invalid/duplicate requests and real refills use the ordinary block LRU.
template<class T, int Threads>
__global__ void PlanNVFP4Split(NVFP4SplitBox *box, NVFP4SplitStep *step,
        NVFP4SplitRules *rules, const T *input, float *hostInput,
        const int32_t *ids, const float *scores, q4core::cuda::ExpertCacheView cache,
        int table, int experts, int topk, int hidden, NVFP4Reuse *history,
        int layers, const int32_t *homes, const flrt::moe::MappedNVFP4Expert *partial,
        int *candidates, int32_t *routeSlots,
        int32_t *missExperts, int32_t *missSlots, int32_t *missCount) {
    static_assert(kSplitMaxTopK <= 32, "routing mask fits in one warp");
    cache.RefreshSpan();
    __shared__ int count, needLRU, routes[kSplitMaxTopK], hostSlots[kSplitMaxTopK];
    __shared__ NVFP4Reuse::Mask recent[kSplitMaxTopK];
    __shared__ unsigned cpuMask;
    const int r = threadIdx.x, base = table * experts;
    int e = -1, slot = -1;
    unsigned long long tick = 0;
    if (r < 32) {
        if (!r) step->start = NVFP4SplitClock();
        tick = *cache.step + 1;
        const bool active = r < topk;
        const uint32_t epoch = history ? NVFP4Reuse::Sweep(tick, layers) : 0;
        if (active) {
            e = ids[r];
            routes[r] = e;
        }
        const bool ok = active && e >= 0 && e < experts;
        if (ok) {
            const int key = base + e;
            slot = cache.keyToSlot[key];
            // Resolve host locations in parallel with the two-way cache
            // lookup. A split should not serialize a PCIe publication on
            // one additional device-memory read per CPU expert.
            if (homes) hostSlots[r] = homes[key];
            if (slot < cache.slotBegin || slot >= cache.slotBegin + cache.slotCount ||
                cache.slotKeys[slot] != key) slot = -1;
            recent[r] = history ? history[key].Recent(epoch) : 0;
        }
        __syncwarp();
        bool bad = active && !ok;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        // All 32 lanes participate. Inactive lanes carry -1, never a valid id.
        const unsigned same = __match_any_sync(0xffffffffu, e);
        bad |= ok && same != (1u << r);
#else
        if (ok) for (int j = 0; j < r; ++j) bad |= routes[j] == e;
#endif
        const bool valid = !__any_sync(0xffffffffu, bad);
        unsigned cold = __ballot_sync(0xffffffffu, ok && slot < 0);
        const int misses = __popc(cold);
        // Unmapped physical homes are CPU-readable only. They must not enter
        // the direct-copy LRU or the asynchronous promotion list.
        // A duplicate or masked lane disables only the optional split. Each
        // valid unregistered miss still needs its own output row on the CPU.
        const bool hostOnly = partial && ok && slot < 0 && hostSlots[r] >= 0 && !partial[hostSlots[r]].gate;
        unsigned required = __ballot_sync(0xffffffffu, hostOnly);
        const int reusable = __popc(__ballot_sync(0xffffffffu,
            valid && ok && slot < 0 && recent[r] != 0));
        if (valid && ok && history) history[base + e] = {epoch, recent[r] | 1u};
        if (!r) {
            step->misses = misses;
            int n = 0;
            if (valid && misses) {
                n = min(misses, rules->cpuByMiss[misses][history ? reusable : misses]);
                n = q4core::NVFP4SplitPolicy::ApplyProbe(rules->probeCpu, misses, n);
            }
            n = max(n, __popc(required));
            count = n;
            unsigned selected = 0;
            if (n) {
                box->ready = 0;
                box->table = table;
                box->count = n;
                for (int i = 0; i < n; ++i) {
                    int pick = __ffs(required ? required : cold) - 1;
                    // If all misses go to the CPU, only the final output indices
                    // matter. For a partial batch keep the original tie-break.
                    if (!required && n != misses) for (int j = pick + 1; j < topk; ++j) {
                        if (!(cold & (1u << j))) continue;
                        const auto a = NVFP4Reuse::Score(recent[j]), b = NVFP4Reuse::Score(recent[pick]);
                        if (a < b || (a == b && scores[j] < scores[pick])) pick = j;
                    }
                    required &= ~(1u << pick);
                    cold &= ~(1u << pick);
                    selected |= 1u << pick;
                    box->routes[i] = pick;
                    box->ids[i] = routes[pick];
                    if (homes) box->homes[i] = hostSlots[pick];
                }
            }
            step->cpuMask = cpuMask = selected;
            needLRU = !valid || misses != n;
            if constexpr (Threads != 0) {
                if (needLRU) step->admitCold = rules->admitCold;
                if (!needLRU) {
                    *cache.step = tick;
                    *missCount = 0;
                    if (cache.hitCount) *cache.hitCount += topk - misses;
                }
            }
        }
        __syncwarp();
        if (active) {
            // Publish in router order. Several hot CPU routes from one layer
            // can compete for the same bounded graph-tail transfer budget.
            if (candidates)
                candidates[table * topk + r] = (cpuMask & (1u << r)) && !hostOnly && recent[r] ? base + e : -1;
            if (Threads && !needLRU) {
                routeSlots[r] = slot;
                if (slot >= 0) cache.lastUsed[slot] = tick;
            } else {
                step->gpuIds[r] = (cpuMask & (1u << r)) ? -1 : e;
            }
        }
    }
    __syncthreads();
    if (count) {
        for (int j = r; j < hidden; j += blockDim.x)
            hostInput[j] = flrt::moe::ActivationTraits<T>::ToFloat(input[j]);
        __threadfence_system();
        __syncthreads();
        if (!r) atomicExch_system(&box->published, 1u);
    }
    if constexpr (Threads != 0) {
        if (needLRU) {
            const NVFP4Admission admission{history, layers, step};
            q4core::cuda::expert_cache_detail::LruEnsureBlock<Threads, Threads == 128 ? 16 : 0,
                kSplitMaxTopK, NVFP4Admission, Threads == 128 ? 0 : 512>(cache, step->gpuIds, base, experts,
                topk, routeSlots, missExperts, missSlots, missCount, admission);
        }
    }
}
} // namespace
