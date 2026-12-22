#include "moe-q8-vector.h"
#include "moe-stages.cuh"
#include <type_traits>

namespace q4_gguf_moe {
namespace {

// Six routes fit in the old 32-byte job. A fifth verifier row can now
// reuse the same expert instead of streaming both projections twice.
constexpr int JobRows = 6;
struct alignas(16) Job {
    const uint8_t *gate, *down;
    uint8_t slot[JobRows], route[JobRows];
    int n;
};
static_assert(sizeof(Job) == 32);

struct Plan {
    int count;
    Job jobs[MaxVectorRoutes];
};

struct Records {
    const uint8_t *const *table;
    const uint8_t *arena;
    const uint64_t *offsets;
    size_t stride, downOffset;
    const int *mapping, *active;
    int experts;
    bool preserve;
};

// Split a hot expert into bounded jobs. Every route has
// its own partial row, so grouping changes neither top-k order nor the
// reduction tree. Slot IDs and mappings are read at graph replay time.
template<bool Cached>
__global__ void PlanQ8(const int *indices, int limit, Records v, Plan *plan) {
    const int t = threadIdx.x;
    const int routes = v.active ? max(0, min(limit, *v.active)) : limit;
    __shared__ int ids[MaxVectorRoutes];
    __shared__ int rows[MaxVectorRoutes];
    __shared__ int first;
    const int e = t < routes ? indices[t] : -1;
    ids[t] = e;
    rows[t] = t < routes && v.mapping ? v.mapping[t] : t;
    __syncthreads();

    // Two ballots' worth of matches without a device sort or an extra launch.
    unsigned lo = 0, hi = 0;
    const int lane = t % 32;
    const int a = ids[lane], b = ids[lane+32];
#pragma unroll
    for (int i=0; i<32; ++i) {
        lo |= unsigned(__shfl_sync(0xffffffffu, a, i) == e) << i;
        hi |= unsigned(__shfl_sync(0xffffffffu, b, i) == e) << i;
    }
    // A missing slot is -1, just like the launch padding. Never merge
    // padded lanes into a live job, including a missing-slot job.
    if (routes < 32) lo &= (1u << routes) - 1;
    if (routes < 64) hi &= routes > 32 ? (1u << (routes-32)) - 1 : 0;
    const unsigned before = (1u << lane) - 1;
    const int rank = t < 32 ? __popc(lo & before) : __popc(lo) + __popc(hi & before);
    const bool leader = t < routes && rank % JobRows == 0 && (e >= 0 || !v.preserve);
    const unsigned heads = __ballot_sync(0xffffffffu, leader);
    if (t == 0) first = __popc(heads);
    __syncthreads();
    if (t == 32) plan->count = first + __popc(heads);
    if (!leader) return;
    const int pos = __popc(heads & before) + (t >= 32 ? first : 0);
    Job &job = plan->jobs[pos];
    const uint8_t *g = nullptr, *d = nullptr;
    if constexpr (Cached) {
        if (e >= 0) {
            g = v.table ? v.table[e] : v.arena + (v.offsets ? v.offsets[e] : size_t(e)*v.stride);
            if (g) d = g + v.downOffset;
        }
    } else if (e >= 0 && e < v.experts) {
        g = v.table[2*e];
        d = v.table[2*e+1];
    }
    job.gate = g;
    job.down = d;
    lo = t < 32 ? lo & ~before : 0;
    if (t >= 32) hi &= ~before;
    const int count = min(JobRows, __popc(lo)+__popc(hi));
    job.n = !d && v.preserve ? 0 : count;
#pragma unroll
    for (int i=0; i<JobRows; ++i) {
        const int r = lo ? __ffs(lo)-1 : hi ? __ffs(hi)+31 : t;
        job.slot[i] = r;
        job.route[i] = rows[r];
        if (lo) lo &= lo-1;
        else hi &= hi-1;
    }
}

// A Q8_0 block starts with one half scale followed by 32 signed bytes.
// The last group in every pair ends on a word boundary.
__device__ __forceinline__ float4 Read4(const uint8_t *row, int col) {
    const auto *p = reinterpret_cast<const unsigned *>(row);
    const int g = col/32;
    const int base = g*8 + g/2;
    const unsigned s = __ldcs(p+base);
    const float scale = __half2float(__ushort_as_half(g & 1 ? s>>16 : s));
    const int i = base + col%32/4;
    // Aligned blocks need only the second word. Stream these weights
    // once, keeping the reused activation rows in cache.
    const unsigned q = (g & 1) ? __ldcs(p+i+1) :
        __byte_perm(__ldcs(p+i), __ldcs(p+i+1), 0x5432);
    return make_float4(float(int8_t(q))*scale, float(int8_t(q>>8))*scale,
                       float(int8_t(q>>16))*scale, float(int8_t(q>>24))*scale);
}

__device__ __forceinline__ float Fma4(float4 w, float4 x, float r) {
    r = fmaf(w.x,x.x,r);
    r = fmaf(w.y,x.y,r);
    r = fmaf(w.z,x.z,r);
    return fmaf(w.w,x.w,r);
}

template<int N, bool Gate, int Inner, int Lanes>
__device__ __forceinline__ void DotRows(const float *input, float *dst, const uint8_t *w,
        int upStride, int pitch, int col, const Job &job, int topk) {
    const int lane = threadIdx.x % Lanes;
    float gate[N]={}, up[N]={};
    int ids[N], slots[N];
#pragma unroll
    for (int i=0; i<N; ++i) { ids[i] = job.route[i]; slots[i] = job.slot[i]; }
#pragma unroll (Gate || Inner != 256 ? 2 : 8)
    for (int k=lane*4; k<Inner; k+=4*Lanes) {
        const auto g = Read4(w,k);
        [[maybe_unused]] const auto u = Gate ? Read4(w+upStride,k) : float4{};
#pragma unroll
        for (int i=0; i<N; ++i) {
            const int row = Gate ? ids[i]/topk : slots[i];
            const auto x = __ldg(reinterpret_cast<const float4 *>(input + row*Inner+k));
            gate[i] = Fma4(g,x,gate[i]);
            if constexpr (Gate) up[i] = Fma4(u,x,up[i]);
        }
    }
#pragma unroll
    for (int i=0; i<N; ++i) {
#pragma unroll
        for (int m=Lanes/2; m; m>>=1) {
            gate[i] += __shfl_down_sync(0xffffffffu,gate[i],m);
            if constexpr (Gate) up[i] += __shfl_down_sync(0xffffffffu,up[i],m);
        }
        if (lane == 0) {
            const float v = Gate ? gate[i]/(1.f+expf(-gate[i]))*up[i] : gate[i];
            dst[(Gate ? slots[i] : ids[i])*pitch+col] = v;
        }
    }
}

template<bool Gate, int Inner, int Lanes>
__global__ void __launch_bounds__(128) Q8Rows(const Plan *plan, const float *input, float *dst,
        int pitch, int topk, bool interleaved) {
    if (int(blockIdx.y) >= plan->count) return;
    const Job &job = plan->jobs[blockIdx.y];
    const uint8_t *ptr = Gate ? job.gate : job.down;
    const int col = (blockIdx.x*128+threadIdx.x)/Lanes;
    if (!job.n) return;
    if (!ptr) {
        if (threadIdx.x % Lanes == 0)
            for (int i=0;i<job.n;++i) dst[(Gate ? job.slot[i] : job.route[i])*pitch+col]=0;
        return;
    }
    constexpr int bytes = Inner/32*34;
    const uint8_t *w = ptr + bytes*(Gate && interleaved ? 2*col : col);
    const int step = Gate ? bytes*(interleaved ? 1 : pitch) : 0;
    // Instantiate the exact number of rows, avoiding padded activation
    // loads and FMAs for three- and five-row jobs.
    auto dot = [&](auto n) {
        DotRows<decltype(n)::value,Gate,Inner,Lanes>(input,dst,w,step,pitch,col,job,topk);
    };
    switch (job.n) {
        case 1: dot(std::integral_constant<int,1>{}); break;
        case 2: dot(std::integral_constant<int,2>{}); break;
        case 3: dot(std::integral_constant<int,3>{}); break;
        case 4: dot(std::integral_constant<int,4>{}); break;
        case 5: dot(std::integral_constant<int,5>{}); break;
        case JobRows: dot(std::integral_constant<int,JobRows>{}); break;
    }
}

__global__ void SumQ8(const float *partial, void *dst, const float *scores, int hidden, int topk,
                      const float *shared, bool halfOutput) {
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    float sum = 0.f;
    for (int k = 0; k<topk; ++k) {
        const int r = row*topk+k;
        sum += __fmul_rn(partial[r*hidden+col],scores[r]);
    }
    const int i = row*hidden+col;
    if (shared) sum += shared[i];
    if (halfOutput) static_cast<half *>(dst)[i] = __float2half_rn(sum);
    else static_cast<float *>(dst)[i] = sum;
}
}

size_t VectorScratch(int rows, int topk, int hidden) {
    return sizeof(Plan)+size_t(rows)*topk*hidden*sizeof(float);
}

bool VectorProject(const VectorBatch &b, const Q4CudaMoeGGUFCacheView *v, const Q4CudaMoeStageEvents *events) {
    if (!SupportsVector(b.rows, b.topk, b.hidden, b.inter) || !b.scratch ||
        b.bytes < (b.partial ? sizeof(Plan) : VectorScratch(b.rows, b.topk, b.hidden))) return false;
    auto *plan = static_cast<Plan *>(b.scratch);
    float *partial = b.partial ? b.partial : reinterpret_cast<float *>(plan+1);
    const int routes = v && v->routeMap ? v->routeCount : b.rows*b.topk;
    if (routes <= 0 || routes > b.rows*b.topk) return false;
    const auto stream = cudaStreamPerThread;
    Records r{};
    if (v) {
        r = {v->recordPointers, v->records, v->slotOffsets, v->recordStride, v->downOffset,
             v->routeMap, v->activeRouteCount, 0, b.partial && v->preserveMissing};
        PlanQ8<true><<<1,MaxVectorRoutes,0,stream>>>(b.indices, routes, r, plan);
    } else {
        r.table = b.weights; r.experts = b.experts;
        PlanQ8<false><<<1,MaxVectorRoutes,0,stream>>>(b.indices, routes, r, plan);
    }
    Q8Rows<true,2048,32><<<dim3(b.inter/4,routes),128,0,stream>>>(
        plan, b.input, b.gate, b.inter, b.topk, v && v->numaGateType>=0);
    if (events && !Q4MoeWaitDown(*events)) return false;
    const dim3 down(b.hidden/16,routes);
    if (b.inter==256) Q8Rows<false,256,8><<<down,128,0,stream>>>(plan,b.gate,partial,b.hidden,b.topk,false);
    else Q8Rows<false,512,8><<<down,128,0,stream>>>(plan,b.gate,partial,b.hidden,b.topk,false);
    // First consumer of both sides of the parallel shared/routed region.
    if (b.shared && b.region >= 0) Q4CudaGraphMarkParallelJoin(b.region);
    if (!b.partial)
        SumQ8<<<dim3(b.hidden/256,b.rows),256,0,stream>>>(
            partial, b.out, b.scores, b.hidden, b.topk, b.shared, b.halfOutput);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace q4_gguf_moe
