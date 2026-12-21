#include "core/runtime.h"
#include "devices/cpu/alivethreadpool.h"

namespace q4core {
    static std::mutex poolMutex;
    static int threads = 4;
    static AliveThreadPool *pool = nullptr;

    void SetThreads(int t) {
        std::lock_guard<std::mutex> lock(poolMutex);
        t = std::max(1, t);
        if (pool != nullptr) {
            pool->ResizeThreads(t);
        }
        // Defer pool creation until the first CPU operation.
        threads = t;
    }

    int GetThreads() {
        return threads;
    }

    AliveThreadPool *GetAlivePool() {
        std::lock_guard<std::mutex> lock(poolMutex);
        if (pool == nullptr) {
            pool = new AliveThreadPool(threads);
        }
        return pool;
    }
}
