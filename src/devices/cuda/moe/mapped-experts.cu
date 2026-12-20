#include "mapped-experts.h"
#include "models/qwen4_prefill_capture.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

std::vector<void *> FastQ4SerialScratch(const void *, size_t, std::vector<void *> &);
namespace fastq4 {
namespace {
constexpr int Experts = 256, Top = 8;
// S884 E4M3 stores codes, one scale per 16 values and one float per 32 rows.
constexpr int Gate = 1024 * 2048 / 16 * 9 + 1024 / 32 * 4;
constexpr int Down = 2048 * 512 / 16 * 9 + 2048 / 32 * 4;
constexpr int Stride = (Gate + Down + 255) / 256 * 256;
static_assert(Gate % 16 == 0 && Down % 16 == 0);
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
thread_local MappedExperts *loading = nullptr;
}

struct MappedExperts::Layer {
    uint8_t *source[2 * Experts];
    uint8_t *prompt[2 * Experts];
    uint8_t **live;
    uint8_t *loan[Experts], *saved[Experts];
    unsigned safe[Experts];
    int extra[Experts], extraCount, fill;
    uint8_t *scratch, *resident[Experts];
    int capacity, slot[Experts], heat[Experts], recent[Experts], index[Experts];
    int jobs, expert[Experts], coldCount, cold[Experts];
};

namespace {
using Layer = MappedExperts::Layer;
// Stream one layer ahead. Read each mapped byte once, using a smaller
// grid than the compute stream so that the two kernels can overlap.
constexpr int Stripes = 32, Threads = 128, Step = Stripes * Threads;
constexpr int GateVecs = Gate / sizeof(uint4), DownVecs = Down / sizeof(uint4);
__global__ void prefetch(Layer *l) {
    for (int j = blockIdx.x; j < l->coldCount * Stripes; j += gridDim.x) {
        int e = l->cold[j / Stripes];
        auto *dest = reinterpret_cast<uint4 *>(l->scratch + size_t(j / Stripes) * Stride);
        auto *prior = l->saved[e];
        auto *g = reinterpret_cast<const uint4 *>(prior ? prior : l->source[e]);
        auto *d = reinterpret_cast<const uint4 *>(prior ? prior + Gate : l->source[e + Experts]);
        const int i = (j % Stripes) * Threads + threadIdx.x;
#pragma unroll
        for (int a = 0; a < GateVecs / Step; ++a) dest[i + a*Step] = g[i + a*Step];
#pragma unroll
        for (int a = 0; a < DownVecs / Step; ++a) dest[GateVecs + i + a*Step] = d[i + a*Step];
        const int gi = (GateVecs / Step) * Step + i;
        const int di = (DownVecs / Step) * Step + i;
        if (gi < GateVecs) dest[gi] = g[gi];
        if (di < DownVecs) dest[GateVecs + di] = d[di];
    }
}
// One CTA owns an entire layer. Reuse addresses for retained experts, then
// assign the vacated slots to the hottest misses. Transient addresses are
// visible only to the prefill kernels, never to a later decode graph.
template<bool Ahead>
__global__ void route(Layer *l, const int *ids, int n) {
    __shared__ int freq[Experts], score[Experts], freeList[Experts];
    __shared__ int freeCount, needed;
    int e = threadIdx.x;
    freq[e] = 0;
    if (!e) freeCount = needed = 0;
    __syncthreads();
    for (int i = e; i < n; i += Experts)
        atomicAdd(&freq[ids[i]], 1 + 4*(i >= n-8192) + 24*(i >= n-2048) + 72*(i >= n-384));
    __syncthreads();
    int old = l->slot[e];
    int capacity = l->capacity;
    int heat = (l->heat[e] >> 5) + freq[e];
    l->heat[e] = heat;
    score[e] = 8 * heat + (old >= 0 ? heat + 1 : 0);
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < Experts; ++j)
        rank += score[j] > score[e] || (score[j] == score[e] && j < e);
    bool hot = rank < capacity;
    if (old >= 0 && !hot) freeList[atomicAdd(&freeCount, 1)] = old;
    __syncthreads();
    int slot = hot ? (old >= 0 ? old : freeList[atomicAdd(&needed, 1)]) : -1;
    l->slot[e] = slot;
    int previous = l->index[e];
    if (!e) l->jobs = l->coldCount = 0;
    __syncthreads();
    if (!hot) {
        int i = atomicAdd(&l->coldCount, 1);
        l->cold[i] = e;
        l->index[e] = i;
    }
    auto *dst = hot ? l->resident[slot] : l->scratch + size_t(l->index[e]) * Stride;
    l->live[e] = hot ? dst : l->source[e];
    l->live[e + Experts] = hot ? dst + Gate : l->source[e + Experts];
    if (Ahead) dst = old >= 0 ? l->resident[old] : l->scratch + size_t(previous) * Stride;
    l->prompt[e] = dst;
    l->prompt[e + Experts] = dst + Gate;
    if (Ahead ? hot && old < 0 : (freq[e] || hot) && !(hot && old >= 0))
        l->expert[atomicAdd(&l->jobs, 1)] = e;
}
__global__ void promote(Layer *l) {
    if (blockIdx.y >= l->jobs) return;
    int e = l->expert[blockIdx.y];
    auto *dst = reinterpret_cast<uint4 *>(l->live[e]);
    auto *src = reinterpret_cast<const uint4 *>(l->prompt[e]);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (Gate + Down)/16; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}
template<int Part = 0>
__global__ void stage(Layer *l) {
    for (int j = blockIdx.y; j < l->jobs; j += gridDim.y) {
        int e = l->expert[j];
        auto *dst = reinterpret_cast<uint4 *>(l->prompt[e]);
        const int start = blockIdx.x * blockDim.x + threadIdx.x;
        if constexpr (Part != 2) {
            auto *g = reinterpret_cast<const uint4 *>(l->source[e]);
            for (int i=start; i<Gate/16; i+=gridDim.x*blockDim.x) dst[i] = g[i];
        }
        if constexpr (Part != 1) {
            auto *d = reinterpret_cast<const uint4 *>(l->source[e + Experts]);
            for (int i=start; i<Down/16; i+=gridDim.x*blockDim.x) dst[Gate/16+i] = d[i];
        }
    }
}
// Decode borrows buffers which the very first prefill node may overwrite.
// Revoke every loan before either stream can reuse its storage.
__global__ void revoke(Layer *l, unsigned window) {
    int e = threadIdx.x;
    int slot = l->extra[e];
    // A smaller graph may never touch a larger graph's pinned buffer.
    // Retain its bytes for this prefetch only, never keep the old live view.
    l->saved[e] = slot >= 0 && (l->safe[slot] & window) ? l->loan[slot] : nullptr;
    if (slot >= 0) {
        l->live[e] = l->source[e];
        l->live[e + Experts] = l->source[e + Experts];
        l->extra[e] = -1;
    }
    l->recent[e] = 0;
    if (!e) l->fill = 0;
}
// In decode both the permanent pool and the borrowed scratch are a single
// working set. A miss can replace a stale prompt expert in either region.
// Moving into a permanent slot transfers the incoming expert's cold index
// to the evicted expert, preserving the next prefetch's one-to-one mapping.
__global__ void choose(Layer *l, const int *ids, int n) {
    __shared__ int freq[Experts], score[Experts], victims[Experts], admit[Experts];
    __shared__ int outCount, inCount;
    const int e = threadIdx.x;
    freq[e] = 0;
    if (e == 0) inCount = outCount = 0;
    __syncthreads();
    if (e < n) atomicAdd(&freq[ids[e]], 1);
    __syncthreads();
    const int old = l->slot[e], extra = l->extra[e];
    const bool cached = old >= 0 || extra >= 0;
    const int recent = (l->recent[e] * 31 >> 5) + freq[e] * 32;
    l->recent[e] = recent;
    const int misses = __syncthreads_count(!cached && freq[e]);
    if (!misses) {
        if (!e) l->jobs = 0;
        return;
    }
    const int limit = l->capacity + l->extraCount;
    const bool full = l->fill + misses > l->extraCount;
    bool retain = cached || freq[e];
    if (full) {
        const int heat = min(96, l->heat[e] / 16);
        score[e] = retain ? (1 + recent + heat + (freq[e] ? 65536 : 0)) * Experts - e : 0;
        __syncthreads();
        if (retain && (!freq[e] || n > limit)) {
            int rank = 0;
#pragma unroll 16
            for (int j = 0; j < Experts; ++j) rank += score[j] > score[e];
            retain = rank < limit;
        }
        __syncthreads();
        if (cached && !retain) {
            victims[atomicAdd(&outCount, 1)] = e;
            l->slot[e] = l->extra[e] = -1;
            l->live[e] = l->source[e];
            l->live[e + Experts] = l->source[e + Experts];
            score[e] = old >= 0 ? old : l->capacity + extra;
        }
    }
    if (!cached && retain) admit[atomicAdd(&inCount, 1)] = e;
    __syncthreads();
    if (e < inCount) {
        const int a = admit[e];
        const int victim = e < outCount ? victims[e] : -1;
        const int slot = victim >= 0 ? score[victim] : l->capacity + l->fill + e - outCount;
        uint8_t *dst;
        if (slot < l->capacity) {
            dst = l->resident[slot];
            l->slot[a] = slot;
            const int index = l->index[a];
            l->cold[index] = victim;
            l->index[victim] = index;
        } else {
            dst = l->loan[slot - l->capacity];
            l->extra[a] = slot - l->capacity;
        }
        l->prompt[a] = l->live[a] = dst;
        l->prompt[a + Experts] = l->live[a + Experts] = dst + Gate;
        l->expert[e] = a;
    }
    __syncthreads();
    if (!e) {
        l->jobs = inCount;
        l->fill += inCount - outCount;
    }
}
}

namespace {
struct Link { const void *gate; Layer *layer; };
struct Pipe {
    std::vector<Link> aliases;
    std::vector<std::vector<void *>> windows;
    const void *group = nullptr;
    cudaStream_t stream{};
    cudaEvent_t ready[2]{}, start{};
    int phase = -1;
    Layer *present = nullptr, *future = nullptr;
    int lookup(const void *p) const {
        for (size_t i = 0; i < aliases.size(); ++i) if (aliases[i].gate == p) return int(i);
        return -1;
    }
    void submit(Layer *l, int stage) {
        check(cudaEventRecord(start, cudaStreamPerThread));
        check(cudaStreamWaitEvent(stream, start, 0));
        prefetch<<<36,Threads,0,stream>>>(l);
        check(cudaEventRecord(ready[stage], stream));
    }
    void begin(const void *gate, const void *next) {
        int cur = lookup(gate);
        if (cur < 0) return;
        present = aliases[cur].layer;
        if (phase == -1) {
            phase = 0;
            submit(present, phase);
        } else if (present != future) throw std::runtime_error("expert pipeline order");
        // Adjacent layers normally use opposite staging buffers. If the
        // registration order differs, drain the pipe before reusing one.
        int following = next ? lookup(next) : -1;
        future = following >= 0 && ((cur ^ following) & 1) ? aliases[following].layer : nullptr;
        if (future) submit(future, 1 - phase);
    }
    void wait() {
        if (present) check(cudaStreamWaitEvent(cudaStreamPerThread, ready[phase], 0));
    }
    void end() {
        wait();
        present = nullptr;
        phase = future ? 1 - phase : -1;
    }
};
thread_local Pipe *pipe = nullptr;
}
bool MappedExperts::active() { return loading != nullptr; }
void recordExpertWindow(const std::vector<void *> &pins) {
    if (pipe) pipe->windows.push_back(pins);
}
void resetExpertWorkspace(unsigned window) {
    if (!pipe) return;
    pipe->phase = -1;
    pipe->present = pipe->future = nullptr;
    const unsigned mask = window < 32 ? 1u << window : 0;
    for (const auto &a : pipe->aliases)
        revoke<<<1, Experts, 0, cudaStreamPerThread>>>(a.layer, mask);
}
void shareExpertWorkspace(const void *group) { if (pipe) pipe->group = group; }
void beginExpertPipeline(const void *gate, const void *next) {
    if (pipe) pipe->begin(gate, next);
}
void endExpertPipeline() { if (pipe) pipe->end(); }
struct MappedExperts::Storage {
    Pipe p;
    std::vector<Layer *> layers;
    uint8_t *scratch = nullptr, *pool = nullptr;
    uint64_t keepFree = 0;
    uint8_t *work = nullptr;
    size_t workBytes = 0;
    ~Storage() {
        if (pipe == &p) pipe = nullptr;
        if (p.stream) cudaStreamDestroy(p.stream);
        for (auto ev : p.ready) if (ev) cudaEventDestroy(ev);
        if (p.start) cudaEventDestroy(p.start);
        for (auto *p : layers) cudaFree(p);
        cudaFree(work);
        cudaFree(pool);
        cudaFree(scratch);
    }
};

MappedExperts::MappedExperts(uint64_t keepFree) : storage(new Storage) {
    if (loading) throw std::runtime_error("nested expert cache preparation");
    storage->keepFree = keepFree;
    check(cudaMalloc(&storage->scratch, size_t(Experts) * Stride * 2));
    auto &p = storage->p;
    check(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
    for (auto &ev : p.ready) check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&p.start, cudaEventDisableTiming));
    pipe = &p;
    loading = this;
}
MappedExperts::~MappedExperts() {
    if (loading == this) loading = nullptr;
}

// Eager preparation visits the widest window first. All projections use
// the same stream and retire before the next layer touches this workspace.
void *MappedExperts::workspace(size_t bytes) {
    if (!loading || !fastllm::FastQ4FixedPrefillCapture()) return nullptr;
    auto &s = *loading->storage;
    if (!s.work) {
        cudaStreamCaptureStatus status;
        check(cudaStreamIsCapturing(cudaStreamPerThread, &status));
        if (status != cudaStreamCaptureStatusNone) return nullptr;
        check(cudaMalloc(&s.work, bytes));
        s.workBytes = bytes;
    }
    return s.workBytes >= bytes ? s.work : nullptr;
}

MappedExperts::Layer *MappedExperts::bind(uint8_t **live, uint8_t **source) {
    if (!loading) return nullptr;
    auto &s = *loading->storage;
    Layer data{};
    data.live = live;
    data.scratch = s.scratch + (s.layers.size() % 2) * size_t(Experts) * Stride;
    data.coldCount = Experts;
    for (int i = 0; i < Experts; ++i) data.index[i] = data.cold[i] = i;
    std::copy_n(source, 2 * Experts, data.source);
    std::fill_n(data.slot, Experts, -1);
    std::fill_n(data.extra, Experts, -1);
    s.layers.emplace_back(nullptr);
    auto &layer = s.layers.back();
    check(cudaMalloc(&layer, sizeof(Layer)));
    check(cudaMemcpy(layer, &data, sizeof(Layer), cudaMemcpyHostToDevice));
    s.p.aliases.push_back({source[0], layer});
    return layer;
}

uint8_t **MappedExperts::prefill(Layer *layer, const int *ids, int rows) {
    if (pipe && pipe->present == layer) {
        pipe->wait();
        route<true><<<1, Experts, 0, cudaStreamPerThread>>>(layer, ids, rows * Top);
    } else {
        route<false><<<1, Experts, 0, cudaStreamPerThread>>>(layer, ids, rows * Top);
        stage<<<dim3(32, Experts), 256, 0, cudaStreamPerThread>>>(layer);
    }
    return reinterpret_cast<uint8_t **>(reinterpret_cast<uint8_t *>(layer) + offsetof(Layer, prompt));
}

void finishExpertPrompt(MappedExperts::Layer *layer) {
    if (pipe && pipe->present == layer)
        promote<<<dim3(32, Experts), 256, 0, cudaStreamPerThread>>>(layer);
}

void MappedExperts::decode(Layer *layer, const int *ids, int rows) {
    if (rows > 32 || fastllm::FastQ4FixedPrefillCapture()) return;
    choose<<<1, Experts, 0, cudaStreamPerThread>>>(layer, ids, rows * Top);
    stage<<<dim3(128, 4), 128, 0, cudaStreamPerThread>>>(layer);
}
bool MappedExperts::prepareGate(Layer *layer, const int *ids, int rows) {
    if (!pipe || rows > 8 || fastllm::FastQ4FixedPrefillCapture()) return false;
    choose<<<1, Experts, 0, cudaStreamPerThread>>>(layer, ids, rows * Top);
    stage<1><<<dim3(96, 4), 128, 0, cudaStreamPerThread>>>(layer);
    check(cudaEventRecord(pipe->start, cudaStreamPerThread));
    check(cudaStreamWaitEvent(pipe->stream, pipe->start, 0));
    stage<2><<<dim3(64, 2), 128, 0, pipe->stream>>>(layer);
    check(cudaEventRecord(pipe->ready[0], pipe->stream));
    return true;
}
void MappedExperts::waitDown() {
    check(cudaStreamWaitEvent(cudaStreamPerThread, pipe->ready[0], 0));
}

void MappedExperts::finish() {
    loading = nullptr;
    pipe = nullptr;
    auto &s = *storage;
    if (s.layers.empty()) throw std::runtime_error("missing mapped NVFP4 expert tables");
    check(cudaDeviceSynchronize());
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    size_t reserve = s.keepFree + (288ull << 20);
    size_t slots = free > reserve ? (free - reserve) / Stride : 0;
    const size_t layers = s.layers.size();
    slots = std::min(slots, Experts * (layers > 2 ? layers - 2 : layers));
    while (slots) {
        auto rc = cudaMalloc(&s.pool, slots * Stride);
        if (rc == cudaSuccess) break;
        if (rc != cudaErrorMemoryAllocation) check(rc);
        cudaGetLastError();
        slots -= std::min(slots, s.layers.size());
    }
    // Each pipeline buffer only needs the complement of its layer's
    // permanent working set. Use the unused suffixes as permanent slots.
    int permanent = layers > 2 ? std::min(size_t(Experts), slots / (layers-2)) : slots / layers;
    int cold = Experts - permanent;
    std::vector<void *> bases;
    auto loan = FastQ4SerialScratch(s.p.group, Stride, bases);
    std::vector<unsigned> safe(loan.size());
    for (size_t w = 0; w < s.p.windows.size() && w < 32; ++w) {
        const auto &pins = s.p.windows[w];
        for (size_t i = 0; i < bases.size(); ++i)
            if (std::find(pins.begin(), pins.end(), bases[i]) == pins.end()) safe[i] |= 1u << w;
    }
    for (size_t i = 0; i < s.workBytes / Stride; ++i) loan.push_back(s.work + i * Stride);
    for (int i = 0; i < 2 * cold; ++i)
        loan.push_back(s.scratch + size_t(i) * Stride);
    size_t offset = 0, borrowed = 0, arena = 0;
    size_t avail = std::min(loan.size(), cold * layers);
    for (auto *layer : s.layers) {
        Layer data;
        check(cudaMemcpy(&data, layer, sizeof(data), cudaMemcpyDeviceToHost));
        data.capacity = data.jobs = permanent;
        data.scratch = s.scratch + (arena % 2) * cold * Stride;
        data.extraCount = int((avail + layers - 1 - arena) / layers);
        ++arena;
        data.fill = 0;
        for (int i = 0; i < data.extraCount; ++i) {
            data.safe[i] = borrowed < safe.size() ? safe[borrowed] : 0;
            data.loan[i] = static_cast<uint8_t *>(loan[borrowed++]);
        }
        data.coldCount = cold;
        for (int e = 0; e < Experts; ++e) {
            data.saved[e] = nullptr;
            data.extra[e] = data.slot[e] = -1;
            data.recent[e] = data.heat[e] = 0;
            if (e < permanent) {
                data.expert[e] = data.slot[e] = e;
                auto *dst = offset < slots ? s.pool + offset * Stride :
                    s.scratch + (2 * cold + offset - slots) * Stride;
                data.resident[e] = data.prompt[e] = dst;
                data.prompt[e + Experts] = dst + Gate;
                ++offset;
            } else {
                data.index[e] = e - permanent;
                data.cold[e - permanent] = e;
                data.prompt[e] = data.source[e];
                data.prompt[e + Experts] = data.source[e + Experts];
            }
        }
        check(cudaMemcpy(layer, &data, sizeof(data), cudaMemcpyHostToDevice));
        stage<<<dim3(32, Experts), 256, 0, cudaStreamPerThread>>>(layer);
        check(cudaMemcpyAsync(data.live, layer->prompt, sizeof(data.prompt), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    check(cudaStreamSynchronize(cudaStreamPerThread));
    fprintf(stderr, "fastq4 mapped expert cache layers=%zu slots=%zu borrowed=%zu free=%zu pool=%zu MiB\n",
            layers, offset, borrowed, free >> 20, (slots * Stride) >> 20);
}
}
