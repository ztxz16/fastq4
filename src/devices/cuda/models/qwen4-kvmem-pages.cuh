#pragma once

// Shared by ordinary KVMem launches and replay via device-side QSA descriptors.
namespace {
    struct Qwen4PageTables {
        int *pageSlots, *slotPages, *needed, *misses, *available, *counts;
        unsigned long long *metrics;

        __host__ __device__ static size_t Words(int pages, int slots) {
            return (3 * size_t(pages) + 2 * size_t(slots) + 4) & ~size_t(1);
        }
        __host__ __device__ Qwen4PageTables(int *base, int pages, int slots)
            : pageSlots(base), slotPages(base + pages), needed(slotPages + slots),
              misses(needed + pages), available(misses + pages), counts(available + slots),
              metrics(reinterpret_cast<unsigned long long *>(base + Words(pages, slots))) {}
    };

    __device__ __forceinline__ void MarkPages(const int *indices, int count, int *needed, int *counts,
                                  int length, const int *decodeMeta, int appended) {
        if (blockIdx.x == 0 && threadIdx.x < 3) counts[threadIdx.x] = 0;
        if (decodeMeta) length = decodeMeta[0] + appended;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += blockDim.x * gridDim.x) {
            const int token = indices[i];
            // QSA expands most selected blocks to four adjacent tokens. One
            // mark suffices, including when an invalid entry precedes a run.
            if (token >= 0 && token < length &&
                (!i || indices[i - 1] >= length || (unsigned(indices[i - 1]) >> 2) != (unsigned(token) >> 2)))
                atomicExch(needed + token / 4, -1);
        }
    }

    template<bool reverse = false>
    __device__ __forceinline__ void Qwen4KvMemEnqueue(bool take, int item, int *queue, int *count) {
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        if (!mask) return;
        const int lane = threadIdx.x % 32, leader = __ffs(mask) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(count, __popc(mask));
        base = __shfl_sync(0xffffffffu, base, leader);
        const int offset = base + __popc(mask & ((1u << lane) - 1));
        if (take) queue[reverse ? -offset : offset] = item;
    }

    // Two ends of each slot array grow toward one another. Each mapped page
    // is eligible for at most one queue; current hits are never victims.
    template<bool planned>
    __device__ __forceinline__ void FindPages(int *needed, const int *pageSlots, int *misses, int *available,
                                  int *counts, int pages, int slots, const unsigned *plan = nullptr,
                                  int planPages = 0, int group = 0, int *nearby = nullptr) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int slot = i < pages ? pageSlots[i] : -1;
        const int age = i < pages ? needed[i] : 0;
        const unsigned uses = planned && i < planPages ? plan[i] >> group : 0;
        const bool requested = planned ? (uses & 1u) != 0 : age < 0;
        const bool victim = !requested && slot >= 0;
        if (age || requested) needed[i] = requested ? 8 : age - 1;
        Qwen4KvMemEnqueue(requested && slot < 0, i, misses, counts);
        if constexpr (planned) {
            // Evict in order of decreasing distance to the next use.
            const int distance = uses ? __ffs(uses) - 1 : 32;
            Qwen4KvMemEnqueue(victim && distance > 16, slot, available, counts + 1);
            Qwen4KvMemEnqueue<true>(victim && distance > 6 && distance <= 16, slot, available + slots - 1, counts + 2);
            Qwen4KvMemEnqueue(victim && distance > 2 && distance <= 6, slot, nearby, counts + 3);
            Qwen4KvMemEnqueue<true>(victim && distance <= 2, slot, nearby + slots - 1, counts + 4);
        } else {
            Qwen4KvMemEnqueue(victim && age == 0, slot, available, counts + 1);
            Qwen4KvMemEnqueue<true>(victim && age > 0, slot, available + slots - 1, counts + 2);
        }
    }

    template<bool planned>
    __device__ __forceinline__ void RefillPagesImpl(const uint4 *hostKey, const uint4 *hostValue,
                                    uint4 *deviceKey, uint4 *deviceValue,
                                    int *pageSlots, int *slotPages,
                                    const int *misses, const int *available,
                                    const int *counts, unsigned long long *metrics, int vectors, int slots,
                                    const int *nearby = nullptr) {
        const int cold = counts[1] + counts[2];
        const int loaded = min(counts[0], cold + (planned ? counts[3] + counts[4] : 0));
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            // All slots start mapped to the resident prefix and remain mapped,
            // so every refill both replaces an old page and restores a new one.
            metrics[0] += loaded;
            metrics[1] += loaded;
        }
        for (int i = blockIdx.x; i < loaded; i += gridDim.x) {
            const bool useNearSlot = planned && i >= cold;
            const int index = useNearSlot ? i - cold : i, front = counts[useNearSlot ? 3 : 1];
            const int page = misses[i];
            const int slot = (useNearSlot ? nearby : available)[index < front ? index : slots - 1 - (index - front)];
            for (int j = threadIdx.x; j < vectors; j += blockDim.x) {
                deviceKey[size_t(slot) * vectors + j] = hostKey[size_t(page) * vectors + j];
                deviceValue[size_t(slot) * vectors + j] = hostValue[size_t(page) * vectors + j];
            }
            if (threadIdx.x == 0) {
                const int old = slotPages[slot];
                if (old >= 0) pageSlots[old] = -1;
                slotPages[slot] = page;
                pageSlots[page] = slot;
            }
        }
    }
}
