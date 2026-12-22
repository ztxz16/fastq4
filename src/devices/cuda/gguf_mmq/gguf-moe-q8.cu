#include "gguf-moe-q8.h"
#include "devices/cuda/cuda_common.cuh"
#include <cuda_fp16.h>
#include <cstring>
#include "../models/qwen4-kernel-image.cuh"

namespace q4_gguf_mmq {
namespace {
struct alignas(16) InputBlock {
    float scale[4];
    uint4 q[8];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void Dot(int &x, int &y, unsigned a, unsigned b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
        : "+r"(x), "+r"(y) : "r"(a), "r"(b));
}

__device__ __forceinline__ uint4 LoadTile(const uint4 *p) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
    return v;
}

// Eight consecutive canonical Q8_0 groups span exactly 17 aligned vectors.
// Load three at offset 2*g, then drop the preceding scales. Even the last
// vector of group 7 ends inside this 272-byte panel.
struct Weight {
    uint4 a,b,c;
    __device__ void fetch(const uint8_t *ptr) {
        if ((uintptr_t(ptr) & 15) == 0) {
            const auto *p = reinterpret_cast<const uint4 *>(ptr);
            a = p[0]; b = p[1]; c = p[2];
        } else {
            // A borrowed GGUF view need not start on a vector boundary.
            memcpy(&a, ptr, 16);
            memcpy(&b, ptr + 16, 16);
            memcpy(&c, ptr + 32, 16);
        }
    }
    __device__ void unpack(int g, uint4 &lo, uint4 &hi, float &d) const {
        const uint4 p = (g & 4) ? make_uint4(a.z,a.w,b.x,b.y) : a;
        const uint4 q = (g & 4) ? make_uint4(b.z,b.w,c.x,c.y) : b;
        const uint4 r = (g & 2) ? make_uint4(p.y,p.z,p.w,q.x) : p;
        const uint4 z = (g & 2) ? make_uint4(q.y,q.z,q.w,(g & 4)?c.z:c.x) : q;
        d = __half2float(__ushort_as_half((g & 1) ? r.x >> 16 : r.x));
        const unsigned y = (g & 4) ? ((g & 2) ? c.w : c.z) : ((g & 2) ? c.y : c.x);
        const unsigned mask = (g & 1) ? 0x7654 : 0x5432;
        lo = make_uint4(__byte_perm(r.x,r.y,mask), __byte_perm(r.y,r.z,mask),
                        __byte_perm(r.z,r.w,mask), __byte_perm(r.w,z.x,mask));
        hi = make_uint4(__byte_perm(z.x,z.y,mask), __byte_perm(z.y,z.z,mask),
                        __byte_perm(z.z,z.w,mask), __byte_perm(z.w,y,mask));
    }
};
#endif

template<int Rows, bool Compact, int Cols = 64>
__global__ void __launch_bounds__(Cols * 4, Cols == 128 ? 1 : Rows == 32 ? 3 : 2)
GroupedQ8(Q8Projection p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    int expert, start, live;
    if constexpr (Compact) {
        constexpr int bucket = Rows == 128 ? 0 : Rows == 64 ? 1 : 2;
        if (int(blockIdx.y) >= p.tileCounts[bucket]) return;
        const unsigned tile = Rows == 64 ? p.middle[blockIdx.y] :
            p.tiles[Rows == 32 ? p.tileCount-1-blockIdx.y : blockIdx.y];
        expert = tile >> 16;
        start = int(tile & 65535u) * 16;
    } else {
        expert = p.tiles[blockIdx.y];
        start = int(blockIdx.y) * 16 - p.offsets[expert];
        if (start % Rows) return;
    }
    const int first = p.offsets[expert] + start;
    live = min(Rows, p.counts[expert] - start);
    const int steps = p.columns / 128;
    static_assert((Cols == 64 || Cols == 128) && Rows % (Cols/2) == 0);
    const int col = blockIdx.x * Cols;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wr = tid / 4, wg = tid % 4, xr = tid / 8, xg = tid % 8;
    // Each lane accumulates four pairs spaced eight channels apart.
    // Transpose the 4 x 4 pairs within each 32-channel stripe in shared
    // memory so the pairs form one 16-byte store. Keep GGUF reads linear.
    const int slot = Compact ? (wr & ~0x1e) | ((wr & 6) << 2) | ((wr & 24) >> 2) : wr;
    int row = col+wr;
    if (!Compact && p.interleavedGate && !p.part) row = row*2 - (row >= p.width/2 ? p.width-1 : 0);
    const auto *base = p.weights[expert*2+p.part] + size_t(row) * (p.columns/256*272) + 32*wg;
    const auto *in = static_cast<const InputBlock *>(p.input);
    constexpr int slices = Rows / 32;
    const int channel = (warp % (Cols/32))*32, token = warp/(Cols/32)*8;
    __shared__ uint4 weights[Cols][8], values[Rows][8];
    // Consecutive subgroups write four different scales. Skew their
    // shared-memory banks while keeping the weight pairs 8-byte aligned.
    __shared__ float wd[4][Cols+8], xd[4][Rows+4];
    float sums[slices][4][2] = {};
    // Four threads load one weight row. Eight load one activation row.
    // A wider CTA reuses each gathered activation across more output channels.
    constexpr int inputRows = Cols/2;
    constexpr int reads = Rows/inputRows;
    const InputBlock *inputs[reads];
#pragma unroll
    for (int t = 0; t < reads; ++t) {
        const int src = xr + inputRows*t;
        const int i = first + (src < live ? src : 0);
        inputs[t] = in + (p.routes ? p.routes[i] / p.topk : i);
    }
    Weight w;
    uint4 x[reads];
    float dx[reads];
    auto fetchWeight = [&](int k) {
        w.fetch(base + (k/2)*272 + (k%2)*128);
    };
    auto fetchInput = [&](int k) {
#pragma unroll
        for (int t=0; t<reads; ++t) {
            const InputBlock &b = inputs[t][k*p.capacity];
            x[t] = b.q[xg];
            if (xg < 4) dx[t] = b.scale[wg];
        }
    };
    fetchWeight(0);
    fetchInput(0);
    for (int k = 0; k < steps; ++k) {
        uint4 lo,hi;
        float d;
        w.unpack(4*(k%2)+wg,lo,hi,d);
        weights[slot][(2*wg)^(slot%8)] = lo;
        weights[slot][(2*wg+1)^(slot%8)] = hi;
        wd[wg][slot] = d;
#pragma unroll
        for (int t=0; t<reads; ++t) {
            values[xr+inputRows*t][xg^(xr%8)] = x[t];
            if (xg < 4) xd[wg][xr+inputRows*t] = dx[t];
        }
        __syncthreads();
#pragma unroll
        for (int g=0; g<4; ++g) {
            // Start the scattered input reads one MMA group before the
            // contiguous weights when the wide tile leaves one CTA per SM.
            constexpr int weightStage = Compact ? 3 : 2;
            constexpr int inputStage = Cols == 128 ? 2 : weightStage;
            if (g == weightStage && k+1 < steps) fetchWeight(k+1);
            if (g == inputStage && k+1 < steps) fetchInput(k+1);
            const int bcol = channel + 2*wg;
            const auto a = LoadTile(&weights[channel + lane%16][(2*g + lane/16) ^ (lane%8)]);
            const auto b = LoadTile(&weights[channel + 16 + lane%16][(2*g + lane/16) ^ (lane%8)]);
            const unsigned l[4]={a.x,a.y,b.x,b.y}, h[4]={a.z,a.w,b.z,b.w};
#pragma unroll
            for (int t=0; t<slices; ++t) {
                const int r = token + 32*t;
                // Compact 128/64 tiles are always more than half full.
                if ((!Compact || t >= slices/2) && r >= live) break;
                unsigned a0,a1;
                const auto *ptr = &values[r + lane%8][(2*g + (lane/8)%2) ^ (lane%8)];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(a0), "=r"(a1) : "r"(unsigned(__cvta_generic_to_shared(ptr))) : "memory");
                const float scale = xd[g][r+lane/4];
#pragma unroll
                for (int j=0; j<4; ++j) {
                    int u=0,v=0;
                    Dot(u,v,a0,l[j]); Dot(u,v,a1,h[j]);
                    const float2 s=*reinterpret_cast<const float2 *>(&wd[g][bcol+8*j]);
                    sums[t][j][0] += (float(u)*s.x)*scale;
                    sums[t][j][1] += (float(v)*s.y)*scale;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t=0; t<slices; ++t) {
        const int r = token+32*t+lane/4;
        if (r >= live) break;
        int dest = first + r;
        if constexpr (!Compact) {
            if (p.destinations) {
                dest = p.destinations[dest];
                if (col == 0 && channel == 0 && wg == 0) p.valid[dest] = 1;
            }
        }
        const size_t offset = size_t(dest)*p.width + col + channel;
        if constexpr (Compact) {
            half2 pairs[4];
#pragma unroll
            for (int j=0; j<4; ++j)
                pairs[j] = __floats2half2_rn(sums[t][j][0], sums[t][j][1]);
            uint4 packed;
            memcpy(&packed, pairs, sizeof(packed));
            reinterpret_cast<uint4 *>(static_cast<half *>(p.output) + offset)[wg] = packed;
        } else {
            auto *dst = static_cast<float *>(p.output) + offset;
#pragma unroll
            for (int j=0; j<4; ++j)
                reinterpret_cast<float2 *>(dst)[wg+4*j] = make_float2(sums[t][j][0], sums[t][j][1]);
        }
    }
#endif
}
} // namespace

bool HasQ8Mma() {
    return Qwen4HasKernelImage<GroupedQ8<64, false>, 75>();
}

void ProjectQ8(const Q8Projection &p, bool halfOutput, cudaStream_t stream) {
    const int nx = p.width/64;
    if (halfOutput) {
        const int blocks = (p.totalRoutes+64)/65;
        // Wide tiles halve the number of CTAs. Keep narrow tiles when
        // a short prefill has fewer than 32 routes per expert on average.
        if (p.routes && p.totalRoutes >= 32*p.experts && p.width % 128 == 0 &&
            Q4CudaRuntimeArch() == 75) {
            GroupedQ8<128,true,128><<<dim3(nx/2,blocks),512,0,stream>>>(p);
            GroupedQ8<64,true,128><<<dim3(nx/2,p.experts),512,0,stream>>>(p);
        } else {
            GroupedQ8<128,true><<<dim3(nx,blocks),256,0,stream>>>(p);
            GroupedQ8<64,true><<<dim3(nx,p.experts),256,0,stream>>>(p);
        }
        GroupedQ8<32,true><<<dim3(nx,p.experts),256,0,stream>>>(p);
    } else {
        GroupedQ8<64,false><<<dim3(nx,p.tileCount),256,0,stream>>>(p);
    }
}
} // namespace q4_gguf_mmq
