#pragma once

// Eager runs and the prefill suffix can request any CPU home. Stage only
// unregistered misses, retaining the physical home until the evictee has
// been copied back. The adaptive decode graph routes these to CPU instead.
struct ExchangeRequests {
    int count, homes[kMaxTopK];
    unsigned writeback;
};

__global__ void ResolveExchangeRequests(ExchangeRequests *req, ExchangeView view,
        const MappedNVFP4Expert *table, int base, const int *experts,
        const int *slots, const int *count, int first) {
    int i = threadIdx.x;
    const int n = min(kMaxTopK, max(0, *count - first));
    int home = i < n ? view.homes[base + experts[i]] : -1;
    if (home >= 0 && table[home].gate) home = -1;
    if (i < n) req->homes[i] = home;
    const unsigned mask = __ballot_sync(0xffffffff, home >= 0 && slots[i] < view.exclusive);
    if (!i) {
        req->count = n;
        req->writeback = mask;
    }
}

struct ExchangeStage {
    OffloadGroup &group;
    q4core::cuda::MappedHostBuffer buffer;
    explicit ExchangeStage(OffloadGroup &g) : group(g) {}
    static constexpr size_t offset = (sizeof(ExchangeRequests) + 127) & ~size_t(127);
    bool Init() {
        const size_t bytes = offset + kMaxTopK * group.layout.recordStride;
        return buffer.Allocate(bytes) == cudaSuccess && buffer.Device();
    }

    template<bool Restore>
    static void CUDART_CB Transfer(void *context) {
        auto &s = *static_cast<ExchangeStage *>(context);
        auto *p = static_cast<uint8_t *>(s.buffer.Host());
        auto &batch = *reinterpret_cast<const ExchangeRequests *>(p);
        const auto &l = s.group.layout;
        for (int i = 0; i < batch.count; ++i) {
            const int home = batch.homes[i];
            if (home < 0 || (Restore && !(batch.writeback & (1u << i)))) continue;
            auto *slot = p + offset + i * l.recordStride;
            for (int j = 0; j < 2; ++j) {
                auto *a = s.group.exchange->payloads[2 * size_t(home) + j].get();
                auto *b = slot + (j ? l.downOffset : 0);
                std::memcpy(Restore ? a : b, Restore ? b : a, j ? l.downBytes : l.gateBytes);
            }
        }
    }

    bool Copy(MappedNVFP4Expert *table, uint8_t *dst, int base, const int *experts,
              const int *slots, const int *count, const uint64_t *offsets, int capacity,
              cudaStream_t stream, bool temporary) {
        const auto &l = group.layout;
        const auto view = group.exchange->view;
        auto *req = static_cast<ExchangeRequests *>(buffer.Device());
        auto *scratch = static_cast<uint8_t *>(buffer.Device()) + offset;
        for (int first = 0; first < capacity; first += kMaxTopK) {
            ResolveExchangeRequests<<<1, 32, 0, stream>>>(req, view, table, base,
                experts + first, slots + first, count, first);
            if (cudaGetLastError() != cudaSuccess ||
                cudaLaunchHostFunc(stream, Transfer<false>, this) != cudaSuccess) return false;
            auto copy = [&](auto swap) {
                CopyMappedNVFP4Experts<true, decltype(swap)::value, true>
                    <<<kMappedBlocks, kMappedThreads, 0, stream>>>(table, dst,
                        experts + first, slots + first, &req->count, offsets, l.recordStride,
                        l.downOffset, l.scalesOffset, unsigned(l.gateBytes / 16),
                        unsigned(l.downBytes / 16), view, base, nullptr, 3, scratch);
            };
            if (temporary) copy(std::false_type{});
            else copy(std::true_type{});
            if (cudaGetLastError() != cudaSuccess ||
                (!temporary && cudaLaunchHostFunc(stream, Transfer<true>, this) != cudaSuccess)) return false;
        }
        return true;
    }
};
