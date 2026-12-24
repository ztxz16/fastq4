#ifdef _WIN32
#include "devices/multicuda/collectives.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <tuple>
#include <type_traits>

// FastQ4 still selects custom P2P kernels before this transport. Each rank
// only operates on its own CUDA stream. Exchange bounded tiles through host
// memory when a peer kernel cannot handle the topology, size or data type.
namespace q4win {
constexpr int MaxRanks = 8;
constexpr size_t TileBytes = 1 << 20;
enum Kind { Broadcast, Gather, GatherV, AllReduce, Reduce, Scatter, Maximum };
using Counts = std::array<size_t, MaxRanks>;
using Signature = std::tuple<Kind, ncclDataType_t, int, Counts>;

struct Tile {
    unsigned char *ptr = nullptr;
    bool pinned = false;
    ~Tile() {
        if (pinned) cudaFreeHost(ptr);
        else delete[] ptr;
    }
    void init() {
        if (ptr) return;
        auto status = cudaHostAlloc(&ptr, TileBytes, cudaHostAllocPortable | cudaHostAllocMapped);
        if (status == cudaSuccess) pinned = true;
        else {
            cudaGetLastError();
            ptr = nullptr;
            ptr = new unsigned char[TileBytes];
        }
    }
};

struct Group {
    int size = 0;
    unsigned members = 0;
    Tile inputs[MaxRanks];
    std::mutex mutex;
    std::condition_variable cv;
    ncclResult_t error = ncclSuccess;
    Signature signature{};
    uint64_t generation = 0;
    unsigned arrived = 0;

    ncclResult_t failLocked(ncclResult_t code) {
        if (error == ncclSuccess) error = code;
        cv.notify_all();
        return error;
    }
    ncclResult_t fail(ncclResult_t code) {
        std::lock_guard<std::mutex> lock(mutex);
        return failLocked(code);
    }
    // First rendezvous publishes the input tile. The second holds its
    // storage until every reader's stream has finished, including in-place
    // calls. An error poisons this communicator and wakes every participant.
    ncclResult_t wait(int rank, const Signature &key) {
        std::unique_lock<std::mutex> lock(mutex);
        if (error != ncclSuccess) return error;
        if (!arrived) signature = key;
        if (signature != key || (arrived & (1u << rank))) return failLocked(ncclInvalidArgument);
        arrived |= 1u << rank;
        if (arrived == (1u << size) - 1) {
            arrived = 0;
            ++generation;
            cv.notify_all();
        } else {
            auto current = generation;
            if (!cv.wait_for(lock, std::chrono::seconds(60),
                             [&] { return error != ncclSuccess || generation != current; }))
                return failLocked(ncclTimeout);
            // A faster rank can already have failed the *next* operation.
            // Once this generation completed, all of its waiters succeeded.
            if (generation == current) return error;
        }
        return ncclSuccess;
    }
};

struct Rank {
    ncclUniqueId group;
    int id, device;
    std::mutex active;
    std::unique_ptr<unsigned char[]> scratch;
    void *mappings[MaxRanks] = {}; // Host tiles live as long as their group.
    Rank(ncclUniqueId g, int rank, int device) : group(std::move(g)), id(rank), device(device) {}
};

static ncclResult_t join(ncclComm_t *comm, int size, const ncclUniqueId &group, int rank, int device) {
    if (!group || !comm || size < 1 || size > MaxRanks || rank < 0 || rank >= size)
        return ncclInvalidArgument;
    std::lock_guard<std::mutex> lock(group->mutex);
    if ((group->size && group->size != size) || (group->members & (1u << rank)))
        return group->failLocked(ncclInvalidArgument);
    if (!group->size) group->size = size;
    *comm = std::make_shared<Rank>(group, rank, device);
    group->members |= 1u << rank;
    return ncclSuccess;
}

static size_t width(ncclDataType_t type) {
    switch (type) {
        case ncclInt8: case ncclUint8: return 1;
        case ncclHalf: case ncclBfloat16: return 2;
        case ncclFloat: case ncclInt32: return 4;
        case ncclUint64: return 8;
        default: return 0;
    }
}

template<class T> struct Inputs { const T *p[MaxRanks]; int size; };
template<class T>
__host__ __device__ T combine(const Inputs<T> &in, int i) {
    // FP16/BF16 inputs accumulate in FP32 with just one final rounding.
    if constexpr (std::is_same_v<T, uint64_t>) {
        uint64_t value = in.p[0][i];
        for (int r = 1; r < in.size; ++r) if (in.p[r][i] > value) value = in.p[r][i];
        return value;
    } else {
        using Sum = std::conditional_t<std::is_integral_v<T>, uint32_t, float>;
        Sum value = static_cast<Sum>(in.p[0][i]);
        for (int r = 1; r < in.size; ++r) value += static_cast<Sum>(in.p[r][i]);
        return static_cast<T>(value);
    }
}
template<class T>
__global__ void sum(Inputs<T> in, T *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = combine(in, i);
}

template<class T>
static cudaError_t reduceTile(Rank &rank, const void *local, void *out, int count, cudaStream_t stream) {
    auto &group = *rank.group;
    Inputs<T> inputs{};
    inputs.size = group.size;
    bool mapped = true;
    for (int i = 0; i < group.size; ++i) {
        auto &tile = group.inputs[i];
        auto &ptr = rank.mappings[i];
        if (i == rank.id) inputs.p[i] = static_cast<const T *>(local);
        else if (ptr || (tile.pinned && cudaHostGetDevicePointer(&ptr, tile.ptr, 0) == cudaSuccess))
            inputs.p[i] = static_cast<const T *>(ptr);
        else {
            ptr = nullptr;
            if (tile.pinned) cudaGetLastError();
            mapped = false;
            break;
        }
    }
    if (mapped) {
        sum<<<(count + 255) / 256, 256, 0, stream>>>(inputs, static_cast<T *>(out), count);
        return cudaGetLastError();
    }
    // If host mapping is unavailable use the exact same reduction on CPU.
    if (!rank.scratch) rank.scratch.reset(new unsigned char[TileBytes]);
    auto *data = reinterpret_cast<T *>(rank.scratch.get());
    for (int i = 0; i < group.size; ++i)
        inputs.p[i] = reinterpret_cast<const T *>(group.inputs[i].ptr);
    for (int i = 0; i < count; ++i) data[i] = combine(inputs, i);
    return cudaMemcpyAsync(out, data, count * sizeof(T), cudaMemcpyHostToDevice, stream);
}

static cudaError_t reduce(ncclDataType_t type, Rank &rank, const void *local, void *out, int n, cudaStream_t stream) {
    switch (type) {
        case ncclHalf: return reduceTile<__half>(rank, local, out, n, stream);
        case ncclBfloat16: return reduceTile<__nv_bfloat16>(rank, local, out, n, stream);
        case ncclFloat: return reduceTile<float>(rank, local, out, n, stream);
        case ncclInt8: case ncclUint8: return reduceTile<uint8_t>(rank, local, out, n, stream);
        case ncclInt32: return reduceTile<uint32_t>(rank, local, out, n, stream);
        case ncclUint64: return reduceTile<uint64_t>(rank, local, out, n, stream);
        default: return cudaErrorInvalidValue;
    }
}

static ncclResult_t run(Kind kind, const void *send, void *recv, size_t count,
                        ncclDataType_t type, int root, const ncclComm_t &comm, cudaStream_t stream,
                        const std::vector<int> *variable = nullptr) {
    if (!comm) return ncclInvalidArgument;
    auto &rank = *comm;
    auto &group = *rank.group;
    std::unique_lock<std::mutex> active(rank.active, std::try_to_lock);
    const int n = group.size;
    const size_t unit = width(type);
    if (!active || !unit || root < 0 || root >= n || !send || !recv ||
        (variable && variable->size() != size_t(n)) ||
        (type == ncclUint64 && kind != Maximum))
        return group.fail(ncclInvalidArgument);
    int device = -1;
    cudaStreamCaptureStatus capture;
    if (cudaGetDevice(&device) != cudaSuccess || device != rank.device ||
        cudaStreamIsCapturing(stream, &capture) != cudaSuccess)
        return group.fail(ncclCudaError);
    if (capture != cudaStreamCaptureStatusNone) return group.fail(ncclUnsupported);

    Counts counts{}, offsets{};
    size_t total = 0, longest = 0;
    for (int i = 0; i < n; ++i) {
        if (variable && (*variable)[i] < 0) return group.fail(ncclInvalidArgument);
        counts[i] = variable ? size_t((*variable)[i]) : count;
        offsets[i] = total;
        if (counts[i] > SIZE_MAX / unit - total) return group.fail(ncclInvalidArgument);
        total += counts[i];
        longest = std::max(longest, counts[i]);
    }
    if (!total) return group.fail(ncclInvalidArgument);
    const Signature signature{kind, type, root, counts};
    auto *src = static_cast<const unsigned char *>(send);
    auto *dst = static_cast<unsigned char *>(recv);
    if (variable) src += offsets[rank.id] * unit;
    auto &tile = group.inputs[rank.id];
    const bool gather = kind == Gather || kind == GatherV;
    const bool publish = kind != Broadcast || rank.id == root;
    try {
        if (publish) tile.init();
        for (int part = 0; part < (kind == Scatter ? n : 1); ++part) {
            const int owner = kind == Scatter ? part : root;
            for (size_t start = 0; start < longest; start += TileBytes / unit) {
                auto length = [&](int i) {
                    return counts[i] > start ? std::min(counts[i] - start, TileBytes / unit) : size_t(0);
                };
                const size_t items = length(rank.id);
                const auto *local = items ? src + (offsets[part] + start) * unit : nullptr;
                if (publish && items) {
                    if (cudaMemcpyAsync(tile.ptr, local, items * unit, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) return group.fail(ncclCudaError);
                }
                auto ready = group.wait(rank.id, signature);
                if (ready != ncclSuccess) return ready;
                cudaError_t rc = cudaSuccess;
                if (gather) {
                    for (int i = 0; i < n && rc == cudaSuccess; ++i) {
                        if (length(i)) rc = cudaMemcpyAsync(dst + (offsets[i] + start) * unit,
                            group.inputs[i].ptr, length(i) * unit, cudaMemcpyHostToDevice, stream);
                    }
                } else if (kind == Broadcast) {
                    rc = cudaMemcpyAsync(dst + start * unit, group.inputs[root].ptr,
                                         items * unit, cudaMemcpyHostToDevice, stream);
                } else if (kind == AllReduce || kind == Maximum || owner == rank.id) {
                    rc = reduce(type, rank, local, dst + start * unit, int(items), stream);
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess || rc != cudaSuccess)
                    return group.fail(ncclCudaError);
                auto done = group.wait(rank.id, signature);
                if (done != ncclSuccess) return done;
            }
        }
    } catch (...) {
        return group.fail(ncclAborted);
    }
    return ncclSuccess;
}
} // namespace q4win

const char *ncclGetErrorString(ncclResult_t status) {
    switch (status) {
        case ncclSuccess: return "success";
        case ncclInvalidArgument: return "invalid or mismatched Windows TP collective";
        case ncclTimeout: return "Windows TP rank wait timed out";
        case ncclUnsupported: return "Windows TP transport requires eager CUDA streams";
        case ncclCudaError: return "Windows TP CUDA transfer or reduction failed";
        default: return "Windows TP group aborted";
    }
}
ncclResult_t ncclGetUniqueId(ncclUniqueId *id) {
    if (!id) return ncclInvalidArgument;
    *id = std::make_shared<q4win::Group>();
    return ncclSuccess;
}
ncclResult_t ncclCommInitRank(ncclComm_t *comm, int size, const ncclUniqueId &id, int rank) {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return ncclCudaError;
    return q4win::join(comm, size, id, rank, device);
}
ncclResult_t ncclCommInitAll(ncclComm_t *comms, int n, const int *devices) {
    if (!comms || !devices || n <= 0 || n > q4win::MaxRanks) return ncclInvalidArgument;
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess) return ncclCudaError;
    auto group = std::make_shared<q4win::Group>();
    for (int i = 0; i < n; ++i) {
        if (devices[i] < 0 || devices[i] >= visible ||
            std::find(devices, devices + i, devices[i]) != devices + i) return ncclInvalidArgument;
        auto rc = q4win::join(&comms[i], n, group, i, devices[i]);
        if (rc != ncclSuccess) return rc;
    }
    return ncclSuccess;
}
ncclResult_t ncclCommAbort(const ncclComm_t &c) {
    if (!c) return ncclInvalidArgument;
    c->group->fail(ncclAborted);
    return ncclSuccess;
}
ncclResult_t ncclCommGetAsyncError(const ncclComm_t &c, ncclResult_t *status) {
    if (!c || !status) return ncclInvalidArgument;
    std::lock_guard<std::mutex> lock(c->group->mutex);
    *status = c->group->error;
    return ncclSuccess;
}
ncclResult_t ncclBroadcast(const void *x, void *y, size_t n, ncclDataType_t t, int root,
                           const ncclComm_t &c, cudaStream_t s) {
    return q4win::run(q4win::Broadcast, x, y, n, t, root, c, s);
}
ncclResult_t ncclAllGather(const void *x, void *y, size_t n, ncclDataType_t t,
                           const ncclComm_t &c, cudaStream_t s) {
    return q4win::run(q4win::Gather, x, y, n, t, 0, c, s);
}
ncclResult_t Q4WinAllGatherV(void *data, const std::vector<int> &counts, ncclDataType_t t,
                             const ncclComm_t &c, cudaStream_t s) {
    return q4win::run(q4win::GatherV, data, data, 0, t, 0, c, s, &counts);
}
ncclResult_t ncclAllReduce(const void *x, void *y, size_t n, ncclDataType_t t, ncclRedOp_t op,
                           const ncclComm_t &c, cudaStream_t s) {
    if (op != ncclSum && (op != ncclMax || t != ncclUint64))
        return c ? c->group->fail(ncclInvalidArgument) : ncclInvalidArgument;
    return q4win::run(op == ncclMax ? q4win::Maximum : q4win::AllReduce, x, y, n, t, 0, c, s);
}
ncclResult_t ncclReduce(const void *x, void *y, size_t n, ncclDataType_t t, ncclRedOp_t op,
                        int root, const ncclComm_t &c, cudaStream_t s) {
    if (op != ncclSum) return c ? c->group->fail(ncclInvalidArgument) : ncclInvalidArgument;
    return q4win::run(q4win::Reduce, x, y, n, t, root, c, s);
}
ncclResult_t ncclReduceScatter(const void *x, void *y, size_t n, ncclDataType_t t, ncclRedOp_t op,
                               const ncclComm_t &c, cudaStream_t s) {
    if (op != ncclSum) return c ? c->group->fail(ncclInvalidArgument) : ncclInvalidArgument;
    return q4win::run(q4win::Scatter, x, y, n, t, 0, c, s);
}
#endif
