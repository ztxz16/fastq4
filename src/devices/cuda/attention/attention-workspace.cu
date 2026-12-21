#include "core/environment.h"
#include "devices/cuda/cuda-graph-workspace.h"
#include "attention-workspace.cuh"

static size_t ParseSizeFromEnv(const char* env_name, size_t default_size) {
    const char* val = ::q4core::Environment(env_name);
    if (!val || val[0] == '\0') return default_size;
    char* end = nullptr;
    double num = std::strtod(val, &end);
    if (end == val) return default_size;
    size_t result = default_size;
    if (*end == 'G' || *end == 'g') result = (size_t)(num * 1024 * 1024 * 1024);
    else if (*end == 'M' || *end == 'm') result = (size_t)(num * 1024 * 1024);
    else if (*end == 'K' || *end == 'k') result = (size_t)(num * 1024);
    else if (*end == '\0') result = (size_t)num;
    else return default_size;
    printf("[Info] %s = %s (%.2f MB)\n", env_name, val, result / (1024.0 * 1024.0));
    return result;
}

Q4CudaTempDeviceBuffer::~Q4CudaTempDeviceBuffer() {
    if (data == nullptr) {
        return;
    }
    int oldDevice = -1;
    cudaGetDevice(&oldDevice);
    cudaSetDevice(device);
    Q4CudaDirectFree(data);
    if (oldDevice >= 0) {
        cudaSetDevice(oldDevice);
    }
}

void FlashInferWorkSpaceManager::EnsureIntCapacity(size_t required) {
    if (required <= int_workspace_size) return;
    size_t capacity = ((required + (1 << 20) - 1) >> 20) << 20;
    checkCudaErrors("FlashInfer integer workspace resize sync", cudaDeviceSynchronize());
    void *device = Q4CudaDirectMalloc(capacity);
    void *host = nullptr;
    checkCudaErrors("FlashInfer integer host workspace resize", cudaMallocHost(&host, capacity));
    Q4CudaDirectFree(d_int_workspace);
    checkCudaErrors("FlashInfer integer host workspace release", cudaFreeHost(h_page_locked_int_workspace));
    d_int_workspace = device;
    h_page_locked_int_workspace = host;
    int_workspace_size = capacity;
}

FlashInferWorkSpaceManager::FlashInferWorkSpaceManager()
    : float_workspace_size(ParseSizeFromEnv("FT_FLOAT_WORKSPACE_SIZE", 256 * 1024 * 1024)) {
    d_int_workspace = Q4CudaDirectMalloc(int_workspace_size);
    cudaError_t err = cudaMallocHost(&h_page_locked_int_workspace, int_workspace_size);
    if (err != cudaSuccess || h_page_locked_int_workspace == nullptr) {
        printf("FlashInferWorkSpaceManager: Failed to allocate h_page_locked_int_workspace: %s\n", cudaGetErrorString(err));
        exit(0);
    }
}

FlashInferWorkSpaceManager::~FlashInferWorkSpaceManager() {
    Q4CudaFree(d_float_workspace);
    Q4CudaDirectFree(d_int_workspace);
    cudaFreeHost(h_page_locked_int_workspace);
}

// Registry operations must not allocate on CUDA: an allocation can wait for
// a collective whose other device still needs to look up its workspace.
struct FlashInferWorkSpaceEntry {
    std::mutex mutex;
    std::unique_ptr<FlashInferWorkSpaceManager> workspace;
    std::unique_ptr<Q4CudaTempDeviceBuffer> gguf;
};
static std::map<int, std::unique_ptr<FlashInferWorkSpaceEntry>> s_q4FlashInferWorkSpaceMap;
static std::mutex s_q4FlashInferWorkSpaceMapLock;

static FlashInferWorkSpaceEntry *FindFlashInferWorkSpace(int id, bool create) {
    std::lock_guard<std::mutex> guard(s_q4FlashInferWorkSpaceMapLock);
    auto it = s_q4FlashInferWorkSpaceMap.find(id);
    if (it != s_q4FlashInferWorkSpaceMap.end()) return it->second.get();
    if (!create) return nullptr;
    auto entry = std::make_unique<FlashInferWorkSpaceEntry>();
    auto *result = entry.get();
    s_q4FlashInferWorkSpaceMap.emplace(id, std::move(entry));
    return result;
}

FlashInferWorkSpaceManager& getQ4FlashInferWorkSpace(bool allocateFloat) {
    int id = -1;
    checkCudaErrors("Error: CUDA error when find device!", cudaGetDevice(&id));
    auto *entry = FindFlashInferWorkSpace(id, true);
    std::lock_guard<std::mutex> guard(entry->mutex);
    auto &workspace = entry->workspace;
    if (workspace == nullptr) {
        workspace = std::make_unique<FlashInferWorkSpaceManager>();
    }
    if (allocateFloat && workspace->d_float_workspace == nullptr) {
        workspace->d_float_workspace = Q4CudaMalloc(workspace->float_workspace_size);
    }
    return *workspace;
}

void FastQ4PreparePagedWorkspace(bool ggufGraphs) {
    getQ4FlashInferWorkSpace(false);
    if (!ggufGraphs) return;
    // The compatibility worker serializes target and draft on each rank.
    // Replay bypasses the eager GGUF arena lease, so dedicate a fixed
    // address to these graphs before sizing the KV pool.
    const int device = Q4CudaGetDevice();
    auto *entry = FindFlashInferWorkSpace(device, false);
    std::lock_guard<std::mutex> guard(entry->mutex);
    if (entry->gguf || entry->workspace->d_float_workspace) return;
    auto buffer = std::make_unique<Q4CudaTempDeviceBuffer>(device);
    buffer->size = 32ull << 20;
    buffer->data = Q4CudaDirectMalloc(buffer->size);
    entry->gguf = std::move(buffer);
}

void *FastQ4GgufGraphWorkspace(size_t &capacity) {
    auto *entry = FindFlashInferWorkSpace(Q4CudaGetDevice(), false);
    if (!entry) return nullptr;
    std::lock_guard<std::mutex> guard(entry->mutex);
    if (!entry->gguf) return nullptr;
    capacity = entry->gguf->size;
    return entry->gguf->data;
}

static void *TryGetFlashInferFloatWorkspace(int id, size_t *outSize) {
    if (outSize != nullptr) *outSize = 0;
    auto *entry = FindFlashInferWorkSpace(id, false);
    if (entry == nullptr) return nullptr;
    std::lock_guard<std::mutex> guard(entry->mutex);
    auto *workspace = entry->workspace.get();
    void *data = workspace ? workspace->d_float_workspace : nullptr;
    if (outSize != nullptr && data != nullptr) *outSize = workspace->float_workspace_size;
    return data;
}

void *Q4CudaTryGetFlashInferFloatWorkspace(size_t *outSize) {
    int id = -1;
    checkCudaErrors("Error: CUDA error when find device!", cudaGetDevice(&id));
    return TryGetFlashInferFloatWorkspace(id, outSize);
}

void *Q4CudaGetFlashInferFloatWorkspace(size_t *outSize) {
    FlashInferWorkSpaceManager &workspace = getQ4FlashInferWorkSpace();
    if (outSize != nullptr) {
        *outSize = workspace.float_workspace_size;
    }
    return workspace.d_float_workspace;
}

static std::map<int, std::unique_ptr<Q4CudaTempDeviceBuffer>> s_q4CudaTempBuffers;
// s_q4CudaTempBuffersMapLock 仅保护 map 结构本身（查找/插入），
// 持锁期间绝不调用任何 CUDA API，避免跨设备线程互相阻塞。
static std::mutex s_q4CudaTempBuffersMapLock;
// 每个设备一把锁：缓冲区的 malloc/free（会触发本设备同步）只在对应设备锁内进行，
// 不会阻塞其它设备线程。这是张量并行下避免死锁的关键：
// 否则一个 rank 在持有全局锁时执行 cudaFree（隐式同步本设备），
// 而本设备 stream 上挂着需要其它 rank 共同完成的 NCCL 集合通信，
// 其它 rank 又卡在等待这把全局锁，从而形成跨 rank 死锁。
static std::map<int, std::unique_ptr<std::mutex>> s_q4CudaTempBufferDeviceLocks;

static Q4CudaTempDeviceBuffer *Q4GetCudaTempBufferHolder(int id, std::mutex **outDeviceLock) {
    std::lock_guard<std::mutex> guard(s_q4CudaTempBuffersMapLock);
    auto &holder = s_q4CudaTempBuffers[id];
    if (holder == nullptr) {
        holder = std::make_unique<Q4CudaTempDeviceBuffer>(id);
    }
    auto &deviceLock = s_q4CudaTempBufferDeviceLocks[id];
    if (deviceLock == nullptr) {
        deviceLock = std::make_unique<std::mutex>();
    }
    if (outDeviceLock != nullptr) {
        *outDeviceLock = deviceLock.get();
    }
    return holder.get();
}

static size_t Q4CudaTempAlignBytes(size_t size) {
    const size_t align = 256;
    return ((size + align - 1) / align) * align;
}

void *Q4BorrowCudaTempBuffer(size_t needBytes, size_t *outBytes, bool *outOwn) {
    if (outOwn != nullptr) {
        *outOwn = false;
    }
    if (needBytes == 0) {
        needBytes = 1;
    }

    int id = -1;
    cudaError_t state = cudaGetDevice(&id);
    checkCudaErrors("Error: CUDA error when find device!", state);

    size_t workspaceBytes = 0;
    void *workspace = TryGetFlashInferFloatWorkspace(id, &workspaceBytes);
    if (workspace != nullptr && workspaceBytes >= needBytes) {
        if (outBytes != nullptr) {
            *outBytes = workspaceBytes;
        }
        Q4CudaGraphRecordSharedResource(workspace);
        return workspace;
    }

    // A later eager call may grow and free the shared buffer. Captured
    // kernels must keep the same address until their executable is released.
    // Exercise that allocation during graph preparation so the recorder can
    // reserve it on the owning rank before the first collective capture.
    if (outOwn && (Q4CudaGraphPreparationActive() ||
                   (Q4CudaGraphIsCapturingFast() && Q4CudaGraphMemoryPoolActive()))) {
        void *ptr = Q4CudaMalloc(needBytes);
        *outOwn = ptr != nullptr;
        if (outBytes) *outBytes = ptr ? needBytes : 0;
        return ptr;
    }

    std::mutex *deviceLock = nullptr;
    Q4CudaTempDeviceBuffer *holderPtr = Q4GetCudaTempBufferHolder(id, &deviceLock);
    std::lock_guard<std::mutex> guard(*deviceLock);
    Q4CudaTempDeviceBuffer &holder = *holderPtr;

    size_t allocBytes = Q4CudaTempAlignBytes(needBytes);
    if (holder.size < allocBytes) {
        if (holder.data != nullptr) {
            Q4CudaDirectFree(holder.data);
            holder.data = nullptr;
            holder.size = 0;
        }
        holder.data = Q4CudaDirectMalloc(allocBytes);
        if (holder.data == nullptr) {
            holder.size = 0;
            if (outBytes != nullptr) {
                *outBytes = 0;
            }
            return nullptr;
        }
        holder.size = allocBytes;
    }

    if (outBytes != nullptr) {
        *outBytes = holder.size;
    }
    Q4CudaGraphRecordSharedResource(holder.data);
    return holder.data;
}

void Q4ReleaseCudaTempBuffer(void *ptr, bool own) {
    if (own && ptr != nullptr) {
        Q4CudaFree(ptr);
    }
}

void *Q4BorrowDequantScratch(size_t needBytes, size_t *outBytes, bool *outOwn) {
    return Q4BorrowCudaTempBuffer(needBytes, outBytes, outOwn);
}

void Q4ReleaseDequantScratch(void *ptr, bool own) {
    Q4ReleaseCudaTempBuffer(ptr, own);
}
