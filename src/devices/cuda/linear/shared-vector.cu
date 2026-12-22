#include <cuda_fp16.h>
#include <cuda_runtime.h>

// For small verification batches the old shared expert runs one CTA per
// output, even when only one warp has real work. Keep the projections in
// FP32 and reuse each weight vector across the batch.
namespace {
__device__ __forceinline__ float4 Unpack(uint2 v) {
    const float2 a = __half22float2(*reinterpret_cast<half2 *>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<half2 *>(&v.y));
    return make_float4(a.x,a.y,b.x,b.y);
}

__device__ __forceinline__ float Dot(float4 a, float4 b, float value) {
    value = fmaf(a.x,b.x,value);
    value = fmaf(a.y,b.y,value);
    value = fmaf(a.z,b.z,value);
    return fmaf(a.w,b.w,value);
}

__device__ __forceinline__ float Sum(float value) {
#pragma unroll
    for (int i=16; i; i/=2) value += __shfl_down_sync(0xffffffffu,value,i);
    return value;
}

template<int N, int Threads>
__global__ void __launch_bounds__(Threads)
SharedGate(const float4 *__restrict__ x, const uint2 *__restrict__ w,
           const uint2 *__restrict__ gate, float *h, float *scale, int width) {
    constexpr int K = 2048/4, Warps = Threads/32;
    const int col = blockIdx.x, t = threadIdx.x;
    const bool scalar = col == width;
    const auto *a = scalar ? gate : w+K*col;
    const auto *b = scalar ? gate : w+K*(col+width);
    float acc[N]={}, up[N]={};
#pragma unroll 2
    for (int k=t; k<K; k+=Threads) {
        const auto wa = Unpack(__ldg(a+k));
        const auto wb = Unpack(__ldg(b+k));
#pragma unroll
        for(int j=0; j<N; ++j) {
            const auto v = __ldg(x+j*K+k);
            acc[j] = Dot(wa,v,acc[j]);
            up[j] = Dot(wb,v,up[j]);
        }
    }
    __shared__ float2 partial[Warps][N];
#pragma unroll
    for(int j=0; j<N; ++j) {
        float a0=Sum(acc[j]), b0=Sum(up[j]);
        if (t%32==0) partial[t/32][j]=make_float2(a0,b0);
    }
    __syncthreads();
    if (t<N) {
        float2 s=partial[0][t];
#pragma unroll
        for(int j=1;j<Warps;++j) {
            s.x += partial[j][t].x;
            s.y += partial[j][t].y;
        }
        if(scalar) scale[t]=1.f/(1.f+expf(-s.x));
        else h[t*width+col]=s.x/(1.f+expf(-s.x))*s.y;
    }
}

template<int N, int K>
__global__ void __launch_bounds__(128)
SharedDown(const float4 *__restrict__ x, const uint2 *__restrict__ weight,
           const float *scale, float *out) {
    const int col = blockIdx.x*4 + threadIdx.x/32;
    const int lane = threadIdx.x%32;
    float acc[N]={};
#pragma unroll
    for (int k=lane; k<K/4; k+=32) {
        const auto w = Unpack(__ldg(weight+col*(K/4)+k));
#pragma unroll
        for (int j=0; j<N; ++j) acc[j] = Dot(w,__ldg(x+j*(K/4)+k),acc[j]);
    }
#pragma unroll
    for(int j=0;j<N;++j) {
        float s = Sum(acc[j]);
        if (lane==0) out[j*2048+col] = s*scale[j];
    }
}
}

bool Q4LaunchSharedVector(int rows, int inter, const float *input,
        const half *up, const half *gate, const half *down,
        float *hidden, float *scalar, float *out) {
#define LAUNCH(N) case N: \
    SharedGate<N,128><<<inter+1,128,0,cudaStreamPerThread>>>( \
        (const float4*)input,(const uint2*)up,(const uint2*)gate,hidden,scalar,inter); \
    if (inter==256) SharedDown<N,256><<<512,128,0,cudaStreamPerThread>>>( \
        (const float4*)hidden,(const uint2*)down,scalar,out); \
    else SharedDown<N,512><<<512,128,0,cudaStreamPerThread>>>( \
        (const float4*)hidden,(const uint2*)down,scalar,out); \
    break
    switch (rows) {
        LAUNCH(1); LAUNCH(2); LAUNCH(3); LAUNCH(4); LAUNCH(5); LAUNCH(6); LAUNCH(7);
        default: return false;
    }
#undef LAUNCH
    return cudaGetLastError() == cudaSuccess;
}
