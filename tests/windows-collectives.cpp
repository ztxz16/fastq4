#include "devices/multicuda/collectives.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)

namespace {
struct Buffers {
    cudaStream_t stream = nullptr;
    void *input = nullptr, *output = nullptr;
    ~Buffers() {
        cudaFree(input);
        cudaFree(output);
        if (stream) cudaStreamDestroy(stream);
    }
    template<class T> void upload(const std::vector<T> &data) {
        CHECK(cudaMemcpyAsync(input, data.data(), data.size() * sizeof(T),
                              cudaMemcpyHostToDevice, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    }
    template<class T> void compare(void *ptr, const std::vector<T> &expected) {
        std::vector<T> got(expected.size());
        CHECK(cudaMemcpyAsync(got.data(), ptr, got.size() * sizeof(T),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(got == expected);
    }
};

void exercise(const ncclComm_t &comm, int r, int ranks, Buffers &b) {
    auto s = b.stream;
    const int sum = ranks * (ranks + 1) / 2;
    // Odd-sized FP32 sum straddles the transport's 1 MiB tile boundary.
    const int n = (1 << 18) + 7;
    std::vector<float> data(n, float(r + 1)), result(n, float(sum));
    data.back() *= 2;
    result.back() *= 2;
    b.upload(data);
    CHECK(ncclAllReduce(b.input, b.input, n, ncclFloat, ncclSum, comm, s) == ncclSuccess);
    b.compare(b.input, result);

    for (auto t : {ncclHalf, ncclBfloat16}) {
        uint16_t x = t == ncclHalf ? __half_as_ushort(__float2half(float(r + 1)))
                                   : __bfloat16_as_ushort(__float2bfloat16(float(r + 1)));
        uint16_t y = t == ncclHalf ? __half_as_ushort(__float2half(float(sum)))
                                   : __bfloat16_as_ushort(__float2bfloat16(float(sum)));
        b.upload(std::vector<uint16_t>(513, x));
        CHECK(ncclAllReduce(b.input, b.output, 513, t, ncclSum, comm, s) == ncclSuccess);
        b.compare(b.output, std::vector<uint16_t>(513, y));
    }

    b.upload(std::vector<int>{r, 100 + r});
    CHECK(ncclBroadcast(b.input, b.output, 2, ncclInt32, ranks-1, comm, s) == ncclSuccess);
    b.compare(b.output, std::vector<int>{ranks-1, 99+ranks});
    std::vector<int> joined;
    for (int i=0; i<ranks; ++i) joined.insert(joined.end(), {i, 100+i});
    CHECK(ncclAllGather(b.input, b.output, 2, ncclInt32, comm, s) == ncclSuccess);
    b.compare(b.output, joined);

    std::vector<int> counts, partial, full;
    for (int i=0; i<ranks; ++i) {
        counts.push_back(i == 1 ? 0 : 3+i);
        partial.insert(partial.end(), counts.back(), i == r ? i+1 : -1);
        full.insert(full.end(), counts.back(), i+1);
    }
    b.upload(partial);
    CHECK(Q4WinAllGatherV(b.input, counts, ncclInt32, comm, s) == ncclSuccess);
    b.compare(b.input, full);

    std::vector<float> row;
    for (int i=0; i<ranks; ++i) row.insert(row.end(), 7, float(i+r+1));
    b.upload(row);
    CHECK(ncclReduceScatter(b.input, b.output, 7, ncclFloat, ncclSum, comm, s) == ncclSuccess);
    b.compare(b.output, std::vector<float>(7, float(sum + r*ranks)));
    CHECK(ncclReduce(b.input, b.output, 7, ncclFloat, ncclSum, 1, comm, s) == ncclSuccess);
    if (r==1) b.compare(b.output, std::vector<float>(7, float(sum)));
    for (int pass=0; pass<12; ++pass) {
        const uint64_t base = (uint64_t(1) << 63) + uint64_t(pass)*37;
        b.upload(std::vector<uint64_t>{base + r});
        CHECK(ncclAllReduce(b.input, b.input, 1, ncclUint64, ncclMax, comm, s) == ncclSuccess);
        // Submit immediately after the last valid collective. Its slowest
        // rank must still observe success even if peers have detected the
        // mismatch in the next generation before it has resumed.
        if (pass == 11) {
            CHECK(ncclAllReduce(b.input, b.output, r ? 1 : 2, ncclInt32, ncclSum, comm, s) == ncclInvalidArgument);
        }
        b.compare(b.input, std::vector<uint64_t>{base + ranks - 1});
    }
}

void checkErrors() {
    ncclComm_t comms[2];
    const int duplicate[] = {0, 0};
    CHECK(ncclCommInitAll(comms, 2, duplicate) == ncclInvalidArgument);
    ncclUniqueId group;
    CHECK(ncclGetUniqueId(&group) == ncclSuccess);
    for (int i=0; i<2; ++i) CHECK(ncclCommInitRank(&comms[i], 2, group, i) == ncclSuccess);
    Buffers b;
    CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaMalloc(&b.input, sizeof(float)) == cudaSuccess);
    CHECK(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    auto rc = ncclAllReduce(b.input, b.input, 1, ncclFloat, ncclSum, comms[0], b.stream);
    cudaGraph_t graph = nullptr;
    CHECK(cudaStreamEndCapture(b.stream, &graph) == cudaSuccess);
    if (graph) CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    CHECK(rc == ncclUnsupported);
    CHECK(ncclCommGetAsyncError(comms[1], &rc) == ncclSuccess && rc == ncclUnsupported);
    CHECK(ncclGetUniqueId(&group) == ncclSuccess);
    for (int i=0; i<2; ++i) CHECK(ncclCommInitRank(&comms[i], 2, group, i) == ncclSuccess);
    CHECK(ncclCommAbort(comms[0]) == ncclSuccess);
    CHECK(ncclCommGetAsyncError(comms[1], &rc) == ncclSuccess && rc == ncclAborted);
}

void run(int ranks, int physical) {
    std::vector<ncclComm_t> comms(ranks);
    ncclUniqueId group;
    if (physical == ranks) {
        std::vector<int> devices;
        for (int r=0; r<ranks; ++r) devices.push_back(r);
        CHECK(ncclCommInitAll(comms.data(), ranks, devices.data()) == ncclSuccess);
    } else {
        CHECK(ncclGetUniqueId(&group) == ncclSuccess);
        for (int r=0; r<ranks; ++r)
            CHECK(ncclCommInitRank(&comms[r], ranks, group, r) == ncclSuccess);
    }
    std::vector<std::thread> workers;
    std::vector<int> ok(ranks);
    for (int r=0; r<ranks; ++r) workers.emplace_back([&, r] {
        try {
            CHECK(cudaSetDevice(r % physical) == cudaSuccess);
            Buffers b;
            CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking) == cudaSuccess);
            CHECK(cudaMalloc(&b.input, 2 << 20) == cudaSuccess);
            CHECK(cudaMalloc(&b.output, 2 << 20) == cudaSuccess);
            exercise(comms[r], r, ranks, b);
            ok[r] = 1;
        } catch (const std::exception &e) {
            ncclCommAbort(comms[r]);
            std::fprintf(stderr, "rank %d failed: %s\n", r, e.what());
        }
    });
    for (auto &worker : workers) worker.join();
    for (int i=0; i<ranks; ++i) {
        CHECK(ok[i]);
        CHECK(ncclCommDestroy(comms[i]) == ncclSuccess);
    }
    std::printf("Windows TP transport passed, %d ranks on %d physical GPU(s)\n", ranks, physical);
}
}

int main() {
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess || visible < 1) return 77;
    try {
        checkErrors();
        for (int ranks : {2, 4, 8}) run(ranks, visible >= ranks ? ranks : 1);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test failed: %s\n", e.what());
        return 1;
    }
}
