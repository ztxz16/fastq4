#include "qwen4-route.cuh"
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Meta = fastllm::qwen4::Sm70MoeRouteMeta;
using Job = fastllm::qwen4::Fp8DownJob;
using Gate = cudaError_t (*)(uint8_t **, void *, void *, size_t, cudaStream_t);
constexpr int packedBytes = 1024 * 2048 / 16 * 9 + 128;
constexpr int repeats = 128;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct DeviceBuffer {
    uint8_t *ptr = nullptr;
    void upload(const void *src, size_t bytes) {
        check(cudaMalloc(&ptr, bytes));
        check(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(ptr); }
};
struct Case {
    Meta meta{};
    DeviceBuffer packed, table, inputs, output;
    std::vector<uint16_t> expected;
    int rows;
    explicit Case(const char *file) {
        std::ifstream in(file, std::ios::binary);
        auto read = [&](void *dst, size_t count) {
            if (!in.read(static_cast<char *>(dst), count))
                throw std::runtime_error(std::string("missing or short trace: ") + file);
        };
        read(&meta, sizeof(meta));
        auto require = [](bool ok) { if (!ok) throw std::runtime_error("invalid gate trace"); };
        require(meta.numUnique >= 8 && meta.numUnique <= 64 && meta.uniqueOffsets[0] == 0);
        const int routes = meta.uniqueOffsets[meta.numUnique];
        require(routes >= 8 && routes <= 64 && routes % 8 == 0);
        rows = routes / 8;
        bool seen[256]{};
        for (int i = 0; i < meta.numUnique; ++i) {
            const int id = meta.uniqueExperts[i], a = meta.uniqueOffsets[i], b = meta.uniqueOffsets[i+1];
            require(id >= 0 && id < 256 && !seen[id] && a < b && b <= routes && b-a <= rows);
            seen[id] = true;
        }
        for (int i = 0; i < routes; ++i)
            require(meta.routeTokens[i] >= 0 && meta.routeTokens[i] < rows);
        expected.resize(512 * routes);
        read(expected.data(), expected.size() * 2);
        std::vector<uint8_t> weights(meta.numUnique * packedBytes);
        read(weights.data(), weights.size());
        require(in.peek() == EOF);
        packed.upload(weights.data(), weights.size());
        uint8_t *addresses[256]{};
        for (int i = 0; i < meta.numUnique; ++i)
            addresses[meta.uniqueExperts[i]] = packed.ptr + i * packedBytes;
        table.upload(addresses, sizeof(addresses));
        meta.downCount = 0;
        std::memset(meta.routerPartials, 0, sizeof(meta.routerPartials));
        check(cudaMalloc(&inputs.ptr, repeats * sizeof(Meta)));
        check(cudaMalloc(&output.ptr, expected.size() * 2));
    }
    void verify() {
        std::vector<uint16_t> actual(expected.size());
        check(cudaMemcpy(actual.data(), output.ptr, expected.size()*2, cudaMemcpyDeviceToHost));
        const auto count = std::mismatch(actual.begin(), actual.end(), expected.begin()).first - actual.begin();
        if (size_t(count) != actual.size())
            throw std::runtime_error("FP16 mismatch at element " + std::to_string(count));
        Meta result;
        check(cudaMemcpy(&result, inputs.ptr, sizeof(result), cudaMemcpyDeviceToHost));
        if (result.downCount != meta.numUnique) throw std::runtime_error("incorrect job count");
        bool seen[256]{};
        for (int i=0; i<result.downCount; ++i) {
            Job job;
            std::memcpy(&job, reinterpret_cast<const char *>(&result.routerPartials) + i*sizeof(Job), sizeof(job));
            const int u = std::find(meta.uniqueExperts, meta.uniqueExperts + meta.numUnique, job.expert) - meta.uniqueExperts;
            if (u == meta.numUnique || seen[job.expert] ||
                job.count != meta.uniqueOffsets[u+1] - meta.uniqueOffsets[u])
                throw std::runtime_error("incorrect down projection job");
            seen[job.expert] = true;
            for (int j=0; j<job.count; ++j)
                if (job.slots[j] != meta.uniqueOffsets[u]+j) throw std::runtime_error("incorrect route index");
        }
    }
    void run(Gate launch) {
        auto stream = cudaStreamPerThread;
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        // Independent counters for all launches. Keep counter reset, data
        // upload and validation out of the event interval.
        std::vector<Meta> copies(repeats, meta);
        std::array<float, 9> samples{};
        check(cudaMemset(output.ptr, 0xff, expected.size()*2));
        for (int trial = -1; trial < int(samples.size()); ++trial) {
            check(cudaMemcpy(inputs.ptr, copies.data(), sizeof(Meta)*repeats, cudaMemcpyHostToDevice));
            check(cudaEventRecord(start, stream));
            for (int i=0; i<repeats; ++i)
                check(launch(reinterpret_cast<uint8_t **>(table.ptr), inputs.ptr+i*sizeof(Meta),
                             output.ptr, sizeof(Meta), stream));
            check(cudaEventRecord(stop, stream));
            check(cudaEventSynchronize(stop));
            if (trial == -1) verify();
            else check(cudaEventElapsedTime(&samples[trial], start, stop));
        }
        verify();
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        std::sort(samples.begin(), samples.end());
        std::printf("rows=%d experts=%d fp16=exact jobs=ok median_us=%.3f\n",
                    rows, meta.numUnique, samples[samples.size()/2]*1000/repeats);
    }
};
void test(const char *path, const std::vector<std::unique_ptr<Case>> &cases) {
    auto closeModule = [](void *handle) { dlclose(handle); };
    std::unique_ptr<void, decltype(closeModule)> lib(dlopen(path, RTLD_NOW | RTLD_LOCAL), closeModule);
    if (!lib) throw std::runtime_error(dlerror());
    auto gate = reinterpret_cast<Gate>(dlsym(lib.get(), "fastq4GateV1"));
    if (!gate) throw std::runtime_error("missing fastq4GateV1");
    for (auto &c : cases) c->run(gate);
    check(cudaDeviceSynchronize());
    std::fflush(stdout);
}
}
int main(int argc, char **argv) try {
    if (argc < 3) throw std::runtime_error("usage: gate_bench MODULE.so|--watch TRACE...");
    std::vector<std::unique_ptr<Case>> cases;
    for (int i=2; i<argc; ++i) cases.emplace_back(new Case(argv[i]));
    if (std::strcmp(argv[1], "--watch")) test(argv[1], cases);
    else {
        std::puts("Ready. Enter the path of a trusted gate module per line. EOF exits.");
        std::fflush(stdout);
        char path[4096];
        while (std::fgets(path, sizeof(path), stdin)) {
            path[std::strcspn(path, "\r\n")] = 0;
            if (*path) test(path, cases);
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "gate_bench: %s\n", e.what());
    return 1;
}
