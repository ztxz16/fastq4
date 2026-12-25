#include "../src/devices/cuda/moe/nvfp4-split-plan.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int experts = 6, topk = 4, slots = 16;
struct State {
    NVFP4SplitBox box{};
    NVFP4SplitStep step{};
    NVFP4Reuse history[experts]{};
    flrt::moe::MappedNVFP4Expert mapped[experts]{};
    // Physical homes are permuted, as they would be after demand swaps.
    int homes[experts] = {2, 0, 4, 1, -1, 3};
    int keys[experts] = {-1, -1, -1, -1, 0, -1};
    int owners[slots]{}, ids[topk]{}, routes[topk]{}, candidates[topk]{};
    int missing[topk]{}, victims[topk]{}, count = 0;
    unsigned long long ages[slots]{}, tick = 0;
    float input = 42.f, hostInput = 0.f, scores[topk]{};
};

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
    std::exit(1);
}

template<int Threads>
bool exercise(State *p, cudaStream_t stream) {
    const q4core::cuda::ExpertCacheView cache{p->keys, p->owners, p->ages, &p->tick,
        nullptr, nullptr, slots, nullptr, 0, slots};
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    PlanNVFP4Split<float, Threads><<<1, Threads ? Threads : 256, 0, stream>>>(
        &p->box, &p->step, &p->box.rules, &p->input, &p->hostInput, p->ids, p->scores,
        cache, 0, experts, topk, 1, Threads ? p->history : nullptr, 1, p->homes,
        p->mapped, p->candidates, p->routes, p->missing, p->victims, &p->count);
    check(cudaGetLastError());
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));

    // Disable optional CPU work. Experts 0 and 2 have no mapped gate.
    // Every occurrence must still go to a separate CPU output row.
    struct Case { int ids[topk]; unsigned mask; int uploads; };
    const Case cases[] = {
        {{0, 0, 1, 4}, 3, 1},        // duplicated CPU miss
        {{1, 2, 1, 4}, 2, 1},        // duplicated mapped miss, one upload
        {{-1, 0, 2, 4}, 6, 0},       // masked lane, two required CPU misses
        {{2, 1, experts, 0}, 9, 1},  // out-of-range lane
        {{0, 0, 2, 2}, 15, 0},       // all CPU
        {{0, 1, 3, 4}, 1, 2},        // ordinary valid routes
        {{4, 1, 1, -1}, 0, 1},       // all GPU
    };
    bool ok = true;
    for (const auto &c : cases) {
        State s;
        std::fill_n(s.owners, slots, -1);
        s.owners[0] = 4;
        std::copy_n(c.ids, topk, s.ids);
        for (int i : {0, 1, 3}) s.mapped[i].gate = reinterpret_cast<const uint4 *>(p);
        for (auto &h : s.history) h.mask = 1;
        check(cudaMemcpyAsync(p, &s, sizeof(s), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaMemcpyAsync(&s, p, sizeof(s), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        bool pass = s.step.cpuMask == c.mask && s.box.published == unsigned(c.mask != 0);
        int cpu = 0;
        for (int i = 0; i < topk; ++i) {
            const int e = c.ids[i];
            const bool required = (c.mask & (1u << i)) != 0;
            if (required) {
                pass &= s.box.routes[cpu] == i && s.box.ids[cpu] == e &&
                        s.box.homes[cpu] == s.homes[e] && s.hostInput == s.input;
                ++cpu;
            }
            pass &= s.candidates[i] == -1;
            if constexpr (Threads) {
                const int slot = s.routes[i];
                if (required || e < 0 || e >= experts) pass &= slot == -1;
                else pass &= slot >= 0 && slot < slots && s.owners[slot] == e;
            } else {
                pass &= s.step.gpuIds[i] == (required ? -1 : e);
            }
        }
        pass &= s.box.count == cpu;
        if constexpr (Threads) {
            pass &= s.count == c.uploads && s.keys[0] == -1 && s.keys[2] == -1;
            for (int i = 0; i < s.count && i < topk; ++i)
                pass &= s.missing[i] == 1 || s.missing[i] == 3;
        }
        if (!pass) std::fprintf(stderr, "threads=%d ids=[%d,%d,%d,%d] CPU mask=%u expected=%u misses=%d\n",
            Threads, c.ids[0], c.ids[1], c.ids[2], c.ids[3], s.step.cpuMask, c.mask, s.count);
        ok &= pass;
    }
    check(cudaGraphExecDestroy(exec));
    return ok;
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    State *p;
    cudaStream_t stream;
    check(cudaMalloc(&p, sizeof(State)));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = exercise<0>(p, stream);
    ok &= exercise<128>(p, stream);
    ok &= exercise<256>(p, stream);
    check(cudaStreamDestroy(stream));
    check(cudaFree(p));
    return ok ? 0 : 1;
}
