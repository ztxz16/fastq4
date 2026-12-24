#include "json11.hpp"
#include "block16-experts.cuh"
#include "devices/cuda/kernel-benchmark.cuh"
#include <cstring>

namespace q4core::cuda::block16 {
bool supported() {
    return flrt::moe::block16::supported(Q4CudaGraphIsCapturingFast);
}
namespace {
const kernels::Family family{
    16,
    "moe.nvfp4.e4m3.grouped",
    __DATE__ " " __TIME__,
    {{"cuda.moe.block16.marlin", json11::Json::object{{"activation", "fp16"}}},
     {"cuda.moe.block16.sm120.w4a4",
      json11::Json::object{{"activation", "block16 e2m1"}, {"weight", "e2m1 with e4m3 block16 scales"}}},
     {"cuda.moe.block16.sm120.w4a8",
      json11::Json::object{{"activation", "per-row e4m3"}, {"weight", "e2m1 with e4m3 block16 scales"}}}}};
const bool registered = [] {
    kernels::Register(&family);
    return true;
}();
} // namespace
int choose(const Operation &op, const std::function<bool()> &ref) {
    const int selected = kernels::UntunedChoice(family, 2); // W4A8 for supported SM120 batched experts.
    if (selected >= 0) return selected;
    struct Trial {
        const Operation &op;
        const std::function<bool()> &ref;
    } trial{op, ref};
    auto run = [](void *ptr, int mode) {
        auto &t = *static_cast<Trial *>(ptr);
        if (!mode)
            return t.ref();
        execute(t.op, mode == 1 ? Arithmetic::W4A4 : Arithmetic::W4A8);
        return true;
    };
    kernels::CudaOutputsCase c{
        {&trial, run, [](void *, int) { return std::string{}; }, nullptr, 0, false},
        {{op.output, size_t(op.routes.rows) * op.hidden, op.floatInput ? FLOAT32 : FLOAT16}}};
    uint32_t limitBits = 0;
    if (op.limit > 0)
        std::memcpy(&limitBits, &op.limit, sizeof(limitBits));
    kernels::Signature sig{{family.id, Q4CudaRuntimeArch(), Q4CudaGetDevice(), op.routes.rows, op.hidden,
                            op.intermediate, op.routes.top, op.routes.expertCount, op.floatInput, limitBits}};
    auto validate = [](void *ptr, int impl, double &l2, std::string &reason) {
        auto &c = *static_cast<kernels::CudaOutputsCase *>(ptr);
        return kernels::ValidateCudaOutputs(c.operation, c.outputs.data(), c.outputs.size(), impl, l2, reason,
                                            impl != 0);
    };
    return kernels::Select({&family, sig, &c, Q4CudaGraphIsCapturing() || Q4CudaGraphMemoryPoolActive(),
                            kernels::CudaOutputsUnsupported, kernels::CudaOutputsMeasure, validate,
                            kernels::CudaHardware});
}
} // namespace q4core::cuda::block16
