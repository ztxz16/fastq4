#include "core/runtime.h"
#include "devices/numas/numas.h"
#include "utils/host_nvfp4.h"
#include <cuda_runtime_api.h>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace q4core;

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::abort();
    }
}

int main() {
    // Input rows of ones and twos. Each E2M1 code is 1, block scale 1,
    // global scale 1/64. The two projections average their input rows.
    constexpr int width = 64, rows = 2;
    constexpr size_t stride = sizeof(float) + width / 16 * 9;
    constexpr size_t bytes = 3 * width * stride;
    constexpr size_t values = rows * width;
    constexpr size_t transfer = values * sizeof(float);
    auto *weights = static_cast<uint8_t*>(AllocateHostPages(bytes));
    auto *input = static_cast<float*>(AllocateHostPages(transfer));
    auto *output = static_cast<float*>(AllocateHostPages(transfer));
    assert(weights && input && output);
    assert(uintptr_t(weights) % HostPageSize() == 0);
    assert(uintptr_t(input) % HostPageSize() == 0 && uintptr_t(output) % HostPageSize() == 0);
    for (int i = 0; i < 3 * width; ++i) {
        uint8_t *p = weights + i * stride;
        float scale = 1.f / width;
        std::memcpy(p, &scale, sizeof(scale));
        p += sizeof(scale);
        for (int j = 0; j < width / 16; ++j, p += 9) {
            std::memset(p, 0x22, 8);
            p[8] = 0x38;
        }
    }
    int devices = 0;
    const bool gpu = cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
    void *device = nullptr;
    float source[values];
    for (size_t j = 0; j < values; ++j) source[j] = float(1 + j / width);
    if (gpu) {
        check(cudaHostRegister(input, transfer, cudaHostRegisterDefault));
        check(cudaHostRegister(output, transfer, cudaHostRegisterDefault));
        check(cudaMalloc(&device, transfer));
        check(cudaMemcpy(device, source, transfer, cudaMemcpyHostToDevice));
        check(cudaMemcpy(input, device, transfer, cudaMemcpyDeviceToHost));
    } else {
        std::memcpy(input, source, transfer);
    }
    const int order[] = {0, 1};
    const float scores[] = {1.f, 1.f};
    for (int workers : {1, 3, 4}) {
        SetThreads(workers);
        NumaConfig config(workers, GetAlivePool());
        const int count = config.numaCnt;
        assert(count == HostMoeShards(workers));
        std::vector<std::vector<int>> ids(count);
        for (int n = 0; n < count; ++n) {
            for (auto [id, cpu] : config.numaToCpuDict[n]) {
                assert(count == 1 ? cpu == -1 : HostCpuNode(cpu) == HostMoeNodes()[n].id);
                ids[n].push_back(id);
            }
            assert(!ids[n].empty());
        }
#ifdef _WIN32
        assert(count == 1);
#endif
        std::vector<const uint8_t*> gate(count), down(count);
        for (int i = 0; i < count; ++i) {
            gate[i] = weights + i * 2 * width / count * stride;
            down[i] = weights + (2 * width + i * width / count) * stride;
        }
        HostNVFP4PackedPrefillTask task{gate.data(), down.data(), count, order, rows, 0};
        HostNVFP4PackedPrefillGrouped({task}, rows, input, scores, output, rows, 1, width, width, ids);
        if (gpu) {
            check(cudaMemcpy(device, output, transfer, cudaMemcpyHostToDevice));
            std::memset(output, 0, transfer);
            check(cudaMemcpy(output, device, transfer, cudaMemcpyDeviceToHost));
        }
        for (size_t j = 0; j < values; ++j) {
            const float x = source[j];
            assert(std::fabs(output[j] - x * x / (1.f + std::exp(-x))) < 0.01f);
        }
        std::printf("NVFP4 host workers=%d shards=%d cuda=%d result=%.6f,%.6f\n",
                    workers, count, int(gpu), output[0], output[width]);
    }
    if (gpu) {
        check(cudaFree(device));
        check(cudaHostUnregister(input));
        check(cudaHostUnregister(output));
    }
    FreeHostPages(input, transfer);
    FreeHostPages(output, transfer);
    FreeHostPages(weights, bytes);
}
