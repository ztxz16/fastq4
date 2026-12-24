#include "core/pages.h"
#include "kvmem.h"
#include "core/runtime.h"
#include "devices/cuda/cuda_common.cuh"

#include <fastllm_runtime/kv/tiered.cuh>

namespace q4core {
namespace {
struct KvDevice {
    static constexpr auto current = Q4CudaGetDevice;
    static constexpr auto select = Q4CudaSetDevice;
};
}
#include <fastllm_runtime/kv/tiered_cache.inc>
}
