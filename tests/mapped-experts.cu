#include "mapped-experts.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace fastq4;
using Word = uint32_t;
constexpr int experts = 256, layers = 4;
constexpr int gate = (1024 * 2048 / 16 * 9 + 1024 / 32 * 4) / 4;
constexpr int down = (2048 * 512 / 16 * 9 + 2048 / 32 * 4) / 4;
constexpr int words = gate + down;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
        std::abort();
    }
}
__host__ __device__ Word value(int layer, int expert, int index) {
    return (Word(index) * 2654435761u) ^ Word(1234567 * (layer * experts + expert));
}
// Check every byte, including both scale tails. The prompt table is valid
// only before promotion. Reading it from the host after replay is too late.
__global__ void compare(uint8_t **table, int layer, int *bad) {
    int e = blockIdx.y;
    auto *g = reinterpret_cast<const Word *>(table[e]);
    auto *d = reinterpret_cast<const Word *>(table[experts + e]);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        Word got = i < gate ? g[i] : d[i - gate];
        if (got != value(layer, e, i)) {
            atomicExch(bad, 1);
            break;
        }
    }
}
struct Table {
    uint8_t *source[2 * experts], **live;
    MappedExperts::Layer *layer;
};
void exercise(size_t keep, Word *host, int *ids, int *bad) {
    MappedExperts cache(keep);
    const auto stream = cudaStreamPerThread;
    Table table[layers]{};
    for (int l = 0; l < layers; ++l) {
        auto &t = table[l];
        for (int e = 0; e < experts; ++e) {
            auto *ptr = host + size_t(l * experts + e) * words;
            t.source[e] = reinterpret_cast<uint8_t *>(ptr);
            t.source[e + experts] = reinterpret_cast<uint8_t *>(ptr + gate);
        }
        check(cudaMalloc(&t.live, sizeof(t.source)));
        check(cudaMemcpy(t.live, t.source, sizeof(t.source), cudaMemcpyHostToDevice));
        t.layer = MappedExperts::bind(t.live, t.source);
    }
    // Capture before the final budget is known, just as the inference engine does.
    cudaGraphExec_t graphs[4]{};
    for (int pass = 0; pass < 4; ++pass) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        if (pass < 2) resetExpertWorkspace();
        for (int l = 0; l < layers; ++l) {
            auto &t = table[l];
            if (pass < 2) {
                if (pass == 0)
                    beginExpertPipeline(t.source[0], l+1 < layers ? table[l+1].source[0] : nullptr);
                auto **addresses = MappedExperts::prefill(t.layer, ids, pass == 0 ? 1024 : 128);
                compare<<<dim3(32, experts), 256, 0, stream>>>(addresses, l, bad);
                finishExpertPrompt(t.layer);
                if (pass == 0) endExpertPipeline();
            } else if (pass == 2) {
                if (!MappedExperts::prepareGate(t.layer, ids, 8)) std::abort();
                MappedExperts::waitDown();
            } else MappedExperts::decode(t.layer, ids, 1);
            compare<<<dim3(32, experts), 256, 0, stream>>>(t.live, l, bad);
        }
        cudaGraph_t raw;
        check(cudaStreamEndCapture(stream, &raw));
        check(cudaGraphInstantiate(&graphs[pass], raw, 0));
        check(cudaGraphDestroy(raw));
    }
    cache.finish();
    std::vector<int> routes(8192);
    int step = 0;
    for (int op : {3, 0, 2, 2, 3, 1, 2, 0, 2, 2, 2, 0, 1, 3}) {
        ++step;
        // All IDs occur in the short prompt, with a moving hot set.
        for (int i = 0; i < int(routes.size()); ++i)
            routes[i] = ((i < experts ? i : i % 139) * 43 + step * 67) % experts;
        check(cudaMemcpyAsync(ids, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(graphs[op], stream));
        check(cudaStreamSynchronize(stream));
        int mismatch;
        check(cudaMemcpy(&mismatch, bad, sizeof(int), cudaMemcpyDeviceToHost));
        if (mismatch) {
            std::fprintf(stderr, "Expert data mismatch after operation %d, step %d\n", op, step);
            std::abort();
        }
    }
    for (auto g : graphs) check(cudaGraphExecDestroy(g));
    for (auto &t : table) check(cudaFree(t.live));
}
}
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    if (free < (size_t(4) << 30)) return 77;
    Word *host = nullptr, *mapped = nullptr;
    if (cudaHostAlloc(&host, size_t(layers) * experts * words * sizeof(Word), cudaHostAllocMapped) != cudaSuccess)
        return 77;
    check(cudaHostGetDevicePointer(&mapped, host, 0));
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < experts; ++e)
            for (int i = 0; i < words; ++i)
                host[size_t(l * experts + e) * words + i] = value(l, e, i);
    int *ids, *bad;
    check(cudaMalloc(&ids, 8192 * sizeof(int)));
    check(cudaMalloc(&bad, sizeof(int)));
    check(cudaMemset(bad, 0, sizeof(int)));
    for (int mb : {1080, 1850, 2700}) {
        check(cudaMemGetInfo(&free, &total));
        exercise(free - (size_t(mb) << 20), mapped, ids, bad);
    }
    check(cudaFreeHost(host));
    check(cudaFree(ids));
    check(cudaFree(bad));
    std::puts("Mapped expert replay passed.");
}
