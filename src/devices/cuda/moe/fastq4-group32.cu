// Group-32 E4M3 activation helpers shared by the low-bit expert caches.
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/moe_api.cuh"
#include "core/tensor.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
namespace {
using namespace q4core;
__device__ float round_block(float x) {
    float a = fabsf(x);
    #pragma unroll
    for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, d));
    unsigned bits = __float_as_uint(fmaxf(a, 1e-4f) * (1.0f/448.0f));
    float scale = __uint_as_float((bits + 0x7fffff) & 0xff800000);
    return float(__nv_fp8_e4m3(x / scale)) * scale;
}
template<class T>
__global__ void pack(const T *x, T *y, size_t n) {
    auto i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = T(round_block(float(x[i])));
}
template<class T>
__global__ void swiglu(const T *x, __nv_bfloat16 *y, size_t n, int dim, float limit, const float *scale, bool quant) {
    auto i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto j = i + (i / dim) * dim;
    float gate = float(__float2bfloat16_rn(float(x[j])));
    float up = float(__float2bfloat16_rn(float(x[j+dim])));
    if (limit > 0) {
        gate = fminf(limit, gate);
        up = fminf(limit, fmaxf(-limit, up));
    }
    float v = gate / (1.f + expf(-gate)) * up;
    v = float(__float2bfloat16_rn(scale ? v * scale[i / dim] : v));
    y[i] = __float2bfloat16_rn(quant ? round_block(v) : v);
}
bool gate(const Data &x, Data &y, float limit, const float *scale, bool quant) {
    if (!x.cudaData || x.dims.empty() || x.dims.back() % 2 || y.dataType != BFLOAT16) return false;
    auto dims = x.dims;
    const int dim = dims.back() /= 2;
    if (dim <= 0 || (quant && dim % 32)) return false;
    y.Resize(dims);
    y.Allocate(false);
    const size_t n = y.Count(0);
    if (!n) return true;
    auto run = [&](auto *src) {
        swiglu<<<(n+255)/256,256>>>(src, (__nv_bfloat16*)y.cudaData, n, dim, limit, scale, quant);
    };
    if (x.dataType == BFLOAT16) run((__nv_bfloat16*)x.cudaData);
    else if (x.dataType == FLOAT16) run((half*)x.cudaData);
    else if (x.dataType == FLOAT32) run((float*)x.cudaData);
    else return false;
    return cudaPeekAtLastError() == cudaSuccess;
}
}
extern "C" bool Q4CudaQuantizeActivationGroup32(const Data &x, Data &y) {
    if (x.dims.empty() || x.dims.back() % 32 || x.dataType != y.dataType || !x.cudaData) return false;
    auto n = x.Count(0);
    if (!n) return true;
    y.Resize(x.dims);
    y.Allocate(false);
    if (x.dataType == BFLOAT16) pack<<<(n+255)/256,256>>>((__nv_bfloat16*)x.cudaData,(__nv_bfloat16*)y.cudaData,n);
    else if (x.dataType == FLOAT16) pack<<<(n+255)/256,256>>>((half*)x.cudaData,(half*)y.cudaData,n);
    else if (x.dataType == FLOAT32) pack<<<(n+255)/256,256>>>((float*)x.cudaData,(float*)y.cudaData,n);
    else return false;
    return cudaPeekAtLastError() == cudaSuccess;
}
extern "C" bool Q4CudaGroup32SharedSwiglu(const Data &x, float limit, Data &y) {
    return gate(x,y,limit,nullptr,false);
}
extern "C" bool Q4CudaGroup32SharedSwigluQuantized(const Data &x, float limit, Data &y, const float *scale) {
    return gate(x,y,limit,scale,true);
}
extern "C" bool Q4CudaPrepareScaledMoeDownInput(const Data &x, Data &y, const float *scale, float limit, bool quant, int block) {
    return (!quant || block == 32) && gate(x,y,limit,scale,quant);
}
extern "C" bool Q4CudaGroup32BFloat16SwigluQuantized(const void *x, void *y, int rows, int mid, float limit, const float *scale) {
    if (rows <= 0 || mid <= 0 || mid%32 || !x || !y) return false;
    size_t n = size_t(rows)*mid;
    swiglu<<<(n+255)/256,256>>>((const __nv_bfloat16*)x,(__nv_bfloat16*)y,n,mid,limit,scale,true);
    return cudaPeekAtLastError() == cudaSuccess;
}
