#include "core/runtime.h"
#include "devices/moe_frequency_policy.h"
#include "devices/moe_prefill_policy.h"
#include "devices/cpu/computeutils.h"
#include "gguf.h"
#include "devices/cuda/moe-exchange.h"
#include "utils/hybrid_expert_order.h"
#include "deny.h"
#include "core/environment.h"
#include "core/operators.h"
#include "cuda_common.cuh"
#include "cudaworkspace.h"
#include "qwen4_exp.h"
#include "../app/engine.h"
#include "devices/numas/numasdevice.h"
#include "devices/numas/host_memory.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <sys/mman.h>

using namespace q4core;
namespace fastq4 {
void configureExpertPlacement(const Plan &, const std::map<std::string,int> &, const std::string &);
}
static void testHybridExpertOrder() {
    assert(!HybridExpertOrder::Ordered());
    {
        HybridExpertOrder outer(true), inner(false);
        assert(HybridExpertOrder::Ordered());
    }
    assert(!HybridExpertOrder::Ordered());
    MoeFrequencyPolicy policy({0, 0, 0, 1}, {0, 0, 1}, 2);
    policy.SetSlotAvailable(0, false);
    policy.SetCandidateEligible(1, false);
    policy.Admit(0, {2, 1});
    assert(policy.Owner(1) == 2 && policy.Owner(0) == -1);
    policy.BeginStep();
    const int expert = 2;
    policy.Observe(0, &expert, 1);
    policy.EndStep();
    assert(policy.Score(2) > 0 && policy.HasDecodeHistory());
    assert(!policy.HasWarmWorkingSet());
    for (int step = 1; step < 32; ++step) {
        policy.BeginStep();
        policy.Observe(0, &expert, 1);
        policy.EndStep();
    }
    assert(policy.HasWarmWorkingSet());
    // A streamed prompt should not displace the established decode expert.
    const float heat = policy.Score(2);
    policy.ObservePrefill(0, {4096, 0, 0, 12}, 4096, true);
    assert(policy.Score(2) == heat && policy.Owner(1) == 2);
    assert(policy.SelectPrefill(0, 0, {}, true).slot == -1);
    assert(policy.SelectPrefill(3, 0, {}, true).slot == 2);
    policy.Reset();
    assert(!policy.HasWarmWorkingSet());
    assert(!policy.HasDecodeHistory() && policy.Score(2) == 0 && policy.Slot(2) == -1);
    const std::vector<int> counts{1, 1, 1, 1};
    policy.ObservePrefill(0, counts, 1);
    assert(policy.SelectPrefill(0, 0, counts).slot == 1);
    assert(policy.SelectPrefill(1, 0, counts).slot == -1);
    assert(policy.SelectPrefill(3, 0, counts).slot == 2);
}

static void testPrefillSplit() {
    // Resident experts are pinned. Transfers overlap GPU work and only
    // the experts left on the device after the split need an upload.
    const std::vector<MoePrefillExpertCost> costs{{1, true}, {1, false}, {2, false}, {8, false}};
    const auto compute = PredictSingleGpuPrefillSplit(costs, 2., 1.);
    assert(compute.limit == 2 && compute.cpuMs == 2 && compute.gpuMs == 3);
    const auto cold = PredictSingleGpuPrefillSplit(costs, 2., 1., 5.);
    assert(cold.limit == 3 && cold.cpuMs == 6 && cold.gpuMs == 5);
    const auto hot = PredictSingleGpuPrefillSplit({{1, true}, {2, true}, {0, false}}, 2., 1., 5.);
    assert(hot.limit == 1 && hot.cpuMs == 0 && hot.gpuMs == 2);
}

// Compare fused worker tiles with a full SwiGLU followed by row quantization.
static void testFusedQ8() {
    constexpr int n = 3, m = 32, inter = 224, k = 2 * inter;
    std::vector<float> input(n*m), weights(k*m), tmp(n*k), act(n*inter);
    for (int i = 0; i < n*m; ++i) input[i] = (i % 13 - 6) / 8.f;
    for (int i = 0; i < k*m; ++i) weights[i] = (i % 19 - 9) / 16.f;
    auto run = [&](int start, int end, uint8_t *out, DataType type) {
        MultiThreadGemmAndCrossSwigluOp op(
            reinterpret_cast<uint8_t *>(input.data()), FLOAT32,
            reinterpret_cast<uint8_t *>(weights.data()), FLOAT32,
            reinterpret_cast<uint8_t *>(tmp.data()), FLOAT32, out ? nullptr : act.data(),
            n, m, k, start, end, 0, out, type);
        op.Run();
    };
    run(0, k, nullptr, FLOAT32);
    for (auto format : {GGML_TYPE_Q8_0, GGML_TYPE_Q8_1}) {
        const auto type = static_cast<DataType>(DATA_GGUF_FORMAT + format);
        std::vector<uint8_t> expected(n * ggml_row_size(format, inter)), actual(expected.size(), 0xff);
        ConvertFromFloat32(expected.data(), type, act.data(), n, inter);
        run(0, 64, actual.data(), type);
        run(64, k, actual.data(), type);
        assert(actual == expected);
    }
}

static void testDraftThreshold() {
    fastq4::Plan plan;
    assert(plan.draftThreshold() == 0.f);
    plan.min_p = "auto";
    assert(plan.draftThreshold() == -1.f);
    plan.min_p = "0.45";
    assert(plan.draftThreshold() == 0.45f);
    plan.min_p = "1";
    assert(plan.draftThreshold() == 1.f);
    for (const char *bad : {"", "nan", "inf", "-0.01", "1.1", "0.2tail"}) {
        plan.min_p = bad;
        try {
            plan.draftThreshold();
            assert(false);
        } catch (const std::invalid_argument &) {}
    }
}
static void testPlacement() {
    assert(flrt::host::shardCount(0, 8) == 1 && flrt::host::shardCount(1, 8) == 1);
    assert(flrt::host::shardCount(2, 1) == 1 && flrt::host::shardCount(2, 8) == 2);
    assert(flrt::host::shardCount(3, 8) == 2 && flrt::host::shardCount(8, 4) == 4);
    SetThreads(1);
    SetMoeDeviceMap({{"numa", 1}});
    assert(GetMoeDeviceMap().begin()->first == "cpu");
    SetThreads(8);
    const auto device = HostMoeShards(GetThreads()) > 1 ? "numa" : "cpu";
    for (auto name : {"cpu", "numa", "numas"}) {
        SetMoeDeviceMap({{name, 2}});
        assert(GetMoeDeviceMap().at(device) == 2);
    }
    SetMoeDeviceMap({{"disk", 1}});
    assert(GetMoeDeviceMap().at("disk") == 1);
    fastq4::Plan plan;
    const std::map<std::string,int> pipeline{{"cuda:0",1}};
    for (auto tp : {std::string(), std::string("cuda:0,1")}) {
        for (int tail : {36, 0, 4, 40, -1}) {
            plan.layers = tail;
            plan.moe = "cpu";
            fastq4::configureExpertPlacement(plan, pipeline, tp);
            Qwen4ExpModel model;
            model.ModelRuntime::InitParams();
            model.block_cnt = 40;
            for (int i = 0; i < 40; ++i) {
                const bool host = tail < 0 || i >= 40 - tail;
                assert(model.SelectMoeDeviceForLayer(i) == (host ? device : tp.empty() ? "cuda:0" : tp));
            }
        }
    }
    fastq4::configureExpertPlacement(fastq4::Plan(), pipeline, "");
}
// A native (non-batched) weight must own its mapping even on the fallback path.
// Reuse the same Data address to catch stale entries in the arena registry.
static void testNativeWeight(bool unbound) {
    const int shards = unbound ? 1 : HostMoeShards(GetThreads());
    std::vector<uint8_t> expected(32 * 96 * sizeof(uint16_t));
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = uint8_t(i * 17);
    for (int run = 0; run < 2; ++run) {
        std::vector<uint8_t *> pages;
        {
            Data weight(FLOAT16, {32, 96});
            weight.Allocate(false);
            std::memcpy(weight.cpuData, expected.data(), expected.size());
            RegisterHostMoeWeightBatch({{&weight, "linearColumn"}}, unbound);
            assert(!weight.cpuData && int(weight.numasData.size()) == shards);
            pages = weight.numasData;
            const size_t bytes = expected.size() / shards;
            for (int i = 0; i < shards; ++i)
                assert(!std::memcmp(pages[i], expected.data() + i * bytes, bytes));
        }
        for (auto *page : pages) {
            unsigned char state;
            assert(mincore(page, 1, &state) == -1 && errno == ENOMEM);
        }
    }
}
static void testPack(bool unbound);
int main() {
    const char *key = "FASTQ4_TEST_BACKEND_KEY";
    unsetenv(key);
    setenv("FASTLLM_TEST_BACKEND_KEY", "legacy", 1);
    assert(std::strcmp(Environment(key), "legacy") == 0);
    setenv(key, "", 1);
    assert(std::strcmp(Environment(key), "") == 0);
    setenv(key, "native", 1);
    assert(std::strcmp(Environment(key), "native") == 0);
    unsetenv(key);
    unsetenv("FASTLLM_TEST_BACKEND_KEY");

    for (const char *disabled : {"", "0", "-1", "invalid"}) {
        setenv("FASTQ4_MOE_EXCHANGE", disabled, 1);
        assert(MoeExchangeLimit() == 0);
    }
    setenv("FASTQ4_MOE_EXCHANGE", "auto", 1);
    assert(MoeExchangeLimit() > 0);
    setenv("FASTQ4_MOE_EXCHANGE", "32", 1);
    assert(MoeExchangeLimit() == 32);
    unsetenv("FASTQ4_MOE_EXCHANGE");
    assert(Environment(key) == nullptr);
    dies("Q4CudaMalloc", []{sink = Q4CudaMalloc(1);});
    dies("Q4CudaDirectMalloc", []{sink = Q4CudaDirectMalloc(1);});
    dies("Q4CudaTryMalloc", []{void *p; Q4CudaTryMalloc(&p,1);});
    dies("Q4CudaTryDirectMalloc", []{void *p; Q4CudaTryDirectMalloc(&p,1);});
    dies("Q4CudaTryMallocBigBuffers", []{Q4CudaTryMallocBigBuffers(1,1);});
    dies("Q4CudaMallocBigBuffer", []{Q4CudaMallocBigBuffer(1);});
    dies("pinned workspace", []{sink = Q4CudaTryHostMalloc(1);});
    dies("pinned workspace", []{sink = Q4CudaHostMalloc(1);});
    // A valid borrowed region would satisfy this call with no cudaMalloc.
    // Exit without a CUDA teardown, as this test also runs on CPU-only hosts.
    alignas(256) static unsigned char backing[4096];
    alignas(CudaWorkspace) static unsigned char storage[sizeof(CudaWorkspace)];
    static auto *workspace = new (storage) CudaWorkspace(0, {{backing,sizeof(backing)}}, []{});
    dies("CUDA workspace", []{sink = workspace->Allocate(128);});
    // Use the static backing above to check the sealed budget without a GPU.
    size_t freeBytes = 0;
    assert(!GetCudaReservationFreeBytes(0, freeBytes));
    {
        CudaMemoryReservation reservation(std::shared_ptr<CudaWorkspace>(workspace, [](CudaWorkspace *) {}));
        assert(GetCudaReservationFreeBytes(0, freeBytes) && freeBytes == sizeof(backing));
        void *slice = nullptr;
        assert(TryAllocateCudaReservation(0, 257, &slice) && slice);
        assert(GetCudaReservationFreeBytes(0, freeBytes) && freeBytes == sizeof(backing) - 512);
        assert(TryFreeCudaReservation(slice));
        assert(GetCudaReservationFreeBytes(0, freeBytes) && freeBytes == sizeof(backing));
    }
    assert(!GetCudaReservationFreeBytes(0, freeBytes));
    dies("mmap", []{sink = AllocateHostPages(128);});
    testHybridExpertOrder();
    testPrefillSplit();
    testFusedQ8();
    testDraftThreshold();
    testPlacement();
    testPack(true);
    testNativeWeight(true);
    if (HostMoeShards(GetThreads()) > 1) {
        testPack(false);
        testNativeWeight(false);
    }
}

static void testPack(bool unbound) {
    std::vector<std::unique_ptr<Data>> buffers;
    std::vector<std::vector<uint8_t>> expected;
    std::vector<std::pair<Data *,std::string>> jobs;
    std::mt19937 rng(42);
    auto add = [&](int rows, int cols, bool gate) {
        buffers.emplace_back(new Data(NVFP4_BLOCK_16_E4M3, {rows, cols}));
        auto &w = *buffers.back();
        w.blockK = 1;
        w.blockM = 16;
        w.scales = {0.01f};
        if (gate) w.scales.push_back(0.013f);
        w.Allocate(false);
        auto *scale = GetNVFP4ScaleData(w);
        assert(scale);
        for (size_t i=0; i<w.GetBytes(); ++i)
            w.cpuData[i] = rng() % (w.cpuData+i < scale ? 256 : 127);
        const auto bytes = rows * GetDataBytes(NVFP4_BLOCK_16_E4M3_PACKED, 1, cols);
        expected.emplace_back(bytes);
        // The original single-matrix CPU path packs every row at once.
        PackCompactE4M3NVFP4Block16Rows(rows,cols,w.cpuData,scale,w.scales,1,16,
                                       expected.back().data(),0,rows,gate,false,true);
        jobs.emplace_back(&w, gate ? "linearSwiglu" : "linearColumn");
    };
    for (int i=0; i<4; ++i) {
        add(1024,2048,true);
        add(2048,512,false);
        add(1280,2560,true);
        add(2560,640,false);
    }
    const int shards = unbound ? 1 : HostMoeShards(GetThreads());
    RegisterHostMoeWeightBatch(jobs, unbound);
    for (size_t i=0; i<jobs.size(); ++i) {
        auto &w = *jobs[i].first;
        assert(!w.cpuData && int(w.numasData.size()) == shards && w.hostMoeUnbound == unbound);
        assert(w.dataType==NVFP4_BLOCK_16_E4M3_PACKED);
        assert(w.GetBytes()==expected[i].size());
        const size_t bytes = w.GetBytes() / shards;
        for (int node = 0; node < shards; ++node) {
            assert(w.numasData[node]);
            assert(!std::memcmp(w.numasData[node], expected[i].data() + node * bytes, bytes));
        }
    }
    std::printf("16 expert buffers match the reference packer with %d shard(s)\n", shards);
}
