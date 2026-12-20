#include "deny.h"
#include "fastllm.h"
#include "fastllm-cuda.cuh"
#include "cudaworkspace.h"
#include "qwen4_exp.h"
#include "../app/engine.h"
#include "devices/numas/numasdevice.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

using namespace fastllm;
namespace fastq4 {
void configureExpertPlacement(const Plan &, const std::map<std::string,int> &, const std::string &);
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
    fastq4::Plan plan;
    const std::map<std::string,int> pipeline{{"cuda:0",1}};
    for (auto tp : {std::string(), std::string("cuda:0,1")}) {
        for (int tail : {36, 0, 4, 40, -1}) {
            plan.layers = tail;
            plan.moe = "numa";
            fastq4::configureExpertPlacement(plan, pipeline, tp);
            Qwen4ExpModel model;
            model.basellm::InitParams();
            model.block_cnt = 40;
            for (int i = 0; i < 40; ++i) {
                const bool host = tail < 0 || i >= 40 - tail;
                assert(model.SelectMoeDeviceForLayer(i) == (host ? "numa" : tp.empty() ? "cuda:0" : tp));
            }
        }
    }
    fastq4::configureExpertPlacement(fastq4::Plan(), pipeline, "");
}
int main() {
    dies("FastllmCudaMalloc", []{sink = FastllmCudaMalloc(1);});
    dies("FastllmCudaDirectMalloc", []{sink = FastllmCudaDirectMalloc(1);});
    dies("FastllmCudaTryMalloc", []{void *p; FastllmCudaTryMalloc(&p,1);});
    dies("FastllmCudaTryDirectMalloc", []{void *p; FastllmCudaTryDirectMalloc(&p,1);});
    dies("FastllmCudaTryMallocBigBuffers", []{FastllmCudaTryMallocBigBuffers(1,1);});
    dies("FastllmCudaMallocBigBuffer", []{FastllmCudaMallocBigBuffer(1);});
    dies("pinned workspace", []{sink = FastllmCudaTryHostMalloc(1);});
    dies("pinned workspace", []{sink = FastllmCudaHostMalloc(1);});
    // A valid borrowed region would satisfy this call with no cudaMalloc.
    // Exit without a CUDA teardown, as this test also runs on CPU-only hosts.
    alignas(256) static unsigned char backing[4096];
    alignas(CudaWorkspace) static unsigned char storage[sizeof(CudaWorkspace)];
    static auto *workspace = new (storage) CudaWorkspace(0, {{backing,sizeof(backing)}}, []{});
    dies("CUDA workspace", []{sink = workspace->Allocate(128);});
    testDraftThreshold();
    testPlacement();
    SetThreads(8);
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
    RegisterHostMoeWeightBatch(jobs,true);
    for (size_t i=0; i<jobs.size(); ++i) {
        auto &w = *jobs[i].first;
        assert(!w.cpuData && w.numasData.size()==1 && w.numasData[0]);
        assert(w.dataType==NVFP4_BLOCK_16_E4M3_PACKED);
        assert(w.GetBytes()==expected[i].size());
        assert(!std::memcmp(w.numasData[0],expected[i].data(),w.GetBytes()));
    }
    puts("All 16 host expert buffers match the original row packer byte for byte");
}
