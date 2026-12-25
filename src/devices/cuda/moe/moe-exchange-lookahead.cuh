#pragma once

// One outstanding layer per exchange. CUDA orders callbacks and DMA.
// Windows uses optional thread-pool helpers. The same job also runs inline.
struct ExchangeLookahead {
    static constexpr int tag = -2; // private, never published in the lookup table
    struct Entry {
        int expert, home, slot;
        const uint8_t *gate, *down;
    };
    std::vector<Entry> entries;
    int table = -1;
    int staged = 0;
    uint8_t *host = nullptr;
    size_t stride = 0, gate = 0, down = 0;
    int capacity = 0, end = 0;
#ifdef _WIN32
    int threads = 1;
    std::atomic<int> cursor{0};
    PTP_WORK worker = nullptr;
    ~ExchangeLookahead() { if (worker) CloseThreadpoolWork(worker); }

#else
    int cursor = 0;
#endif

    void Prepare(int perCopy) {
        capacity = perCopy;
        end = 0;
#ifdef _WIN32
        threads = std::min(4, q4core::GetThreads());
        if (!worker && threads > 1) worker = CreateThreadpoolWork(Worker, this, nullptr);
#endif
    }

    // Entries are packed in reverse slot order within each bank.
    uint8_t *Bank(int begin) const {
        return host + size_t((begin / capacity) & 1) * capacity * stride;
    }

    // The aligned staging bank is read next by DMA, not by this CPU.
    static void Copy(uint8_t *dst, const uint8_t *src, size_t bytes) {
#ifdef _M_X64
        if (!(reinterpret_cast<uintptr_t>(dst) & 15u) && !(bytes & 63u)) {
            for (size_t i = 0; i < bytes; i += 64)
                for (int j = 0; j < 64; j += 16)
                    _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i + j),
                        _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i + j)));
            return;
        }
#endif
        std::memcpy(dst, src, bytes);
    }

#ifdef _WIN32
    static void CALLBACK Worker(PTP_CALLBACK_INSTANCE, void *arg, PTP_WORK) {
        static_cast<ExchangeLookahead *>(arg)->Fill();
    }
#endif
    void Fill() {
        auto *base = Bank(end - 1);
        for (int i = cursor++; i < end; i = cursor++) {
            auto *dst = base + size_t(end - 1 - i) * stride;
            Copy(dst, entries[i].gate, gate);
            Copy(dst + gate, entries[i].down, down);
            std::memset(dst + gate + down, 0, stride - gate - down);
        }
#ifdef _M_X64
        _mm_sfence();
#endif
    }

    // CUDA orders invocations with DMA and the next metadata read. Workers
    // only touch disjoint CPU memory and never call back into CUDA.
    static void CUDART_CB Gather(void *arg) {
        auto &a = *static_cast<ExchangeLookahead *>(arg);
        const int begin = a.end;
        a.cursor = begin;
        a.end = std::min(a.staged, begin + a.capacity);
#ifdef _WIN32
        const int helpers = a.worker ? std::min(a.threads - 1, (a.end - begin) / 4) : 0;
        for (int i = 0; i < helpers; ++i) SubmitThreadpoolWork(a.worker);
#endif
        a.Fill();
#ifdef _WIN32
        if (helpers > 0) WaitForThreadpoolWorkCallbacks(a.worker, FALSE);
#endif
    }

    // A demand swap may invalidate either the private slot tag or the CPU home.
    // Only publish a hit in this layer's scratch metadata, never in the cache.
    bool Consume(int layer, int *homes, const int *tags, int firstSlot, int slots,
                 int reusedSlots, const int *suffix, int topk) const {
        if (layer != table) return false;
        bool protect = false;
        for (const auto &v : entries) {
            const int i = v.slot - firstSlot;
            if (i < 0 || i >= slots || tags[i] != tag || homes[v.expert] != v.home) continue;
            // The suffix must still be live after both ping-pong banks have been reused.
            if (i < reusedSlots && std::find(suffix, suffix + topk, v.expert) != suffix + topk) continue;
            homes[v.expert] = ~v.slot;
            protect |= i < reusedSlots;
        }
        return protect;
    }

    template<class Payloads>
    void Plan(int layer, int firstSlot, int slots, int experts, const int *homes,
              const std::vector<uint8_t> &pinned, const Payloads &payloads,
              const OffloadLayout &layout, uint8_t *banks, size_t bankBytes) {
        table = layer;
        int slot = firstSlot + slots;
        auto select = [&](bool pageable) {
            for (int e = 0; e < experts && slot > firstSlot; ++e) {
                const int home = homes[e];
                if (home < 0 || pageable != (!pinned.empty() && !pinned[home])) continue;
                entries.push_back({e, home, --slot, payloads[2 * size_t(home)].get(),
                                   payloads[2 * size_t(home) + 1].get()});
            }
        };
        // Reserve the high slots for pageable homes to maximize overlap with DMA.
        if (banks) {
            host = banks;
            stride = layout.recordStride;
            gate = layout.gateBytes;
            down = layout.downBytes;
            Prepare(int(bankBytes / stride));
            select(true);
        }
        staged = int(entries.size());
        select(false);
    }
};
