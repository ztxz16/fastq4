#pragma once
#include "qwen4_exp.h"
#include "cuda_common.cuh"

namespace q4core {
    // SetMaxPages allocates a trie even for a request that never caches prefixes.
    struct Qwen4PagePool final : PagedCacheManager {
        ~Qwen4PagePool() {
            if (trieRoot) EvictTrieSubtree(trieRoot);
        }
    };

    struct Qwen4ExpModel::DecodeServingSlot {
        uint64_t id = 0;
        std::vector<std::pair<Data, Data>> cache;
        std::vector<int> devices;
        bool failed = false;
        void *asyncReadyEvent = nullptr;
        int asyncReadyDevice = -1;
        bool asyncReadyPending = false;
        std::shared_ptr<Qwen4RuntimeTensorTransfer> asyncTransfer;
        ~DecodeServingSlot() {
            if (asyncReadyEvent) {
                const int prev = Q4CudaGetDevice();
                if (asyncReadyDevice >= 0) Q4CudaSetDevice(asyncReadyDevice);
                Q4CudaEventSynchronize(asyncReadyEvent);
                Q4CudaEventDestroy(asyncReadyEvent);
                if (prev >= 0) Q4CudaSetDevice(prev);
            }
        }
    };
} // namespace q4core
