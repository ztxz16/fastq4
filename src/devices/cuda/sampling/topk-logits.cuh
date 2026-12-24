#pragma once
#include "json11.hpp"
#include "kernel-benchmark.cuh"
#include <fastllm_runtime/sampling/topk.cuh>

namespace q4_topk_logits {
using flrt::topk::Workspace;
using flrt::topk::Run;
using flrt::topk::Capacity;
using flrt::topk::Candidate;
using flrt::topk::Operation;

using Json = json11::Json;
const q4core::kernels::Family family{9,"sampling.logits_topk",__DATE__ " " __TIME__,{
    {"cuda.sampling.topk.tile1024",Json::object{{"backend","cuda"},{"operation","stable partial selection, 1024 values per tile"},{"rows","arbitrary; bounded 64-row scratch tiles"},{"top_k","1..64"},{"architecture","portable CUDA block primitives"}}},
    {"cuda.sampling.topk.tile2048",Json::object{{"backend","cuda"},{"operation","stable partial selection, 2048 values per tile"},{"rows","arbitrary; bounded 64-row scratch tiles"},{"top_k","1..64"},{"architecture","portable CUDA block primitives"}}},
    {"cuda.sampling.topk.tile4096",Json::object{{"backend","cuda"},{"operation","stable partial selection, 4096 values per tile"},{"rows","arbitrary; bounded 64-row scratch tiles"},{"top_k","1..64"},{"architecture","portable CUDA block primitives"}}}
}};
const bool registered = [] { q4core::kernels::Register(&family); return true; }();
std::string Unsupported(void *, int) { return ""; }
double Measure(void *opaque, int impl, int repeats) {
    auto &c = *static_cast<Operation *>(opaque);
    struct Resources {
        cudaStream_t stream;
        cudaEvent_t a=nullptr,b=nullptr;
        cudaGraph_t graph=nullptr;
        cudaGraphExec_t exec=nullptr;
        bool capturing=false;
        ~Resources() {
            if (capturing && cudaStreamEndCapture(stream,&graph)!=cudaSuccess) cudaGetLastError();
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            if (a) cudaEventDestroy(a);
            if (b) cudaEventDestroy(b);
        }
    } resources{c.stream};
    using q4core::kernels::CudaCheck;
    CudaCheck(cudaEventCreate(&resources.a)); CudaCheck(cudaEventCreate(&resources.b));
    CudaCheck(cudaStreamBeginCapture(c.stream,cudaStreamCaptureModeThreadLocal));
    resources.capturing=true;
    const bool ok=Run(opaque,impl);
    const auto ended=cudaStreamEndCapture(c.stream,&resources.graph);resources.capturing=false;
    CudaCheck(ended);
    if (!ok) return -1.;
    CudaCheck(cudaGraphInstantiate(&resources.exec,resources.graph,nullptr,nullptr,0));
    CudaCheck(cudaGraphLaunch(resources.exec,c.stream));
    CudaCheck(cudaEventRecord(resources.a,c.stream));
    for (int i=0;i<repeats;++i) CudaCheck(cudaGraphLaunch(resources.exec,c.stream));
    CudaCheck(cudaEventRecord(resources.b,c.stream)); CudaCheck(cudaEventSynchronize(resources.b));
    float ms; CudaCheck(cudaEventElapsedTime(&ms,resources.a,resources.b));
    return ms/repeats;
}
bool Validate(void *opaque, int impl, double &l2, std::string &reason) {
    auto &c = *static_cast<Operation *>(opaque);
    const size_t bytes = size_t(c.batch) * Capacity * sizeof(Candidate);
    std::vector<unsigned char> original(bytes), reference(bytes), actual(bytes);
    using q4core::kernels::CudaCheck;
    auto read = [&](auto &v) {
        CudaCheck(cudaMemcpyAsync(v.data(),c.output,bytes,cudaMemcpyDeviceToHost,c.stream));
        CudaCheck(cudaStreamSynchronize(c.stream));
    };
    read(original);
    bool ok=Run(opaque,0); read(reference);
    ok=Run(opaque,impl)&&ok; read(actual);
    CudaCheck(cudaMemcpyAsync(c.output,original.data(),bytes,cudaMemcpyHostToDevice,c.stream));
    CudaCheck(cudaStreamSynchronize(c.stream));
    l2=0.;
    if (!ok || reference != actual) { reason="candidate scores or token/tie order differ"; return false; }
    return true;
}
} // namespace q4_topk_logits

size_t Q4CudaLogitsTopKWorkspaceBytes(int batch, int vocab) {
    if (batch <= 0 || vocab <= 0) return 0;
    return q4_topk_logits::Workspace(nullptr,batch,vocab).bytes;
}
static bool SelectLogitsTopK(const Q4CudaTopKRow *rows, int batch, int vocab,
        Q4CudaTopKCandidate *output, void *workspace, size_t workspaceBytes, void *stream, Q4CudaTopKShard *sharded) {
    using namespace q4_topk_logits;
    const size_t bytes = Q4CudaLogitsTopKWorkspaceBytes(batch,vocab);
    if (!rows || (!output && !sharded) || !workspace || !bytes || workspaceBytes < bytes || uintptr_t(workspace)%256) return false;
    for (int i=0;i<batch;++i)
        if (!rows[i].logits || !std::isfinite(rows[i].inverseTemperature) || rows[i].inverseTemperature <= 0.f) return false;
    Operation op{rows,batch,vocab,output,Workspace(workspace,batch,vocab),
        stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread, sharded, Q4CudaRuntimeArch()};
    int selected = ((vocab >= 32768 && batch >= 8) ? 2 : ((vocab >= 16384 && batch >= 4) ? 1 : 0));
    if (q4core::kernels::Enabled()) {
        q4core::kernels::Signature sig;
        sig.fields={9,op.sm,Q4CudaGetDevice(),batch,vocab,1,Capacity};
        cudaStreamCaptureStatus status; q4core::kernels::CudaCheck(cudaStreamIsCapturing(op.stream,&status));
        selected=q4core::kernels::Select({&family,sig,&op,
            sharded || status != cudaStreamCaptureStatusNone || Q4CudaGraphMemoryPoolActive(),
            Unsupported,Measure,Validate,q4core::kernels::CudaHardware,0});
    }
    return Run(&op,std::max(0,selected));
}

bool Q4CudaLogitsTopK(const Q4CudaTopKRow *rows, int batch, int vocab,
        Q4CudaTopKCandidate *output, void *workspace, size_t workspaceBytes, void *stream) {
    return SelectLogitsTopK(rows, batch, vocab, output, workspace, workspaceBytes, stream, nullptr);
}
