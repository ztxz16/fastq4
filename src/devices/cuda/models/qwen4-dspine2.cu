// Qwen4 DSpine2 b8. See Tencent/DSpine, sglang_dspine/models/qwen4_dspine2.py.
// The target owns KV and GDN. Only the last three GDN inputs persist per request.
#include "../../../models/dspine2.h"
#include "../../../peer_access.h"
#include "core/generation.h"
#include "core/pages.h"
#include "core/runtime.h"
#include "cuda_common.cuh"
#include "utils/decode_graph.h"
#include "cuda-device-scope.h"
#include "../linear/sm75-linear.cuh"
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#include "qwen4-kernel-image.cuh"
#endif
#include "../dflash-draw.cuh"
#include "gguf.h"
#include "json11.hpp"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>

namespace q4core {
std::string DraftQuantMode();
namespace {
constexpr int H = 2048, N = 7, V = 248320, Core = 8192, Dyn = 512, K = 1024;
constexpr auto Rows = N * H;
constexpr int Top = DSpine2::Candidates;
using std::string;
using std::to_string;

void require(bool ok, const string &why) {
    if (!ok) throw std::runtime_error("DSpine2: " + why);
}
void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(string("DSpine2: ") + cudaGetErrorString(s));
}
struct Buffer {
    void *p = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    ~Buffer() {
        if (p) Q4CudaFree(p);
    }
    void alloc(size_t n) {
        require(!p && n > 0, "invalid workspace size");
        p = Q4CudaMalloc(n);
        require(p != nullptr, "device allocation failed");
    }
};
struct View {
    const void *p;
    int type;
    __device__ float operator[](size_t i) const {
        if (type == FLOAT16) return float(((const half *)p)[i]);
        if (type == BFLOAT16) return __uint_as_float(unsigned(((const uint16_t *)p)[i]) << 16);
        if (type == FP8_E4M3) return float(((const __nv_fp8_e4m3 *)p)[i]);
        return ((const float *)p)[i];
    }
};
View view(const Data &d) {
    require(
        d.dataDevice == CUDA && d.cudaData &&
            (d.dataType == FLOAT32 || d.dataType == FLOAT16 || d.dataType == BFLOAT16 || d.dataType == FP8_E4M3),
        "expected CUDA floating-point tensor " + d.name);
    return {d.cudaData, d.dataType};
}
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
template <bool Max = false> __device__ float reduce(float x) {
    __shared__ float part[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = 16; i; i /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    __syncthreads();
    if (!lane) part[warp] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? part[lane] : (Max ? -INFINITY : 0.f);
    for (int i = 16; i; i /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}
__global__ void stageVectors(const uint4 *src, uint4 *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}
template<int Count, class T> void stage(const T *src, T *dst) {
    constexpr int bytes = sizeof(T) * Count;
    static_assert(bytes % (128 * sizeof(uint4)) == 0);
    stageVectors<<<bytes / (128 * sizeof(uint4)), 128, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst));
}
__global__ void convert(View src, half *dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i];
}
struct NormWeights {
    const half *w[5];
};
template<bool Add = false, bool Separate = false>
__global__ void normRows(const half *x, const half *w, half *out, half *residual = nullptr,
                         NormWeights weights = {}) {
    if constexpr (Separate) w = weights.w[blockIdx.x];
    const int vector = blockIdx.x * (H / 8) + threadIdx.x;
    uint4 values = reinterpret_cast<const uint4 *>(x)[vector];
    uint4 weights8 = reinterpret_cast<const uint4 *>(w)[threadIdx.x];
    auto data = reinterpret_cast<half *>(&values);
    float sum = 0;
    if constexpr (Add) {
        uint4 r = reinterpret_cast<const uint4 *>(residual)[threadIdx.x];
#pragma unroll
        for (int i = 0; i < 8; ++i) data[i] = __hadd(data[i], reinterpret_cast<const half *>(&r)[i]);
        reinterpret_cast<uint4 *>(residual)[threadIdx.x] = values;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += float(data[i]) * float(data[i]);
    float inv = rsqrtf(reduce(sum) / H + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        data[i] = float(data[i]) * inv * float(reinterpret_cast<const half *>(&weights8)[i]);
    reinterpret_cast<uint4 *>(out)[vector] = values;
}
__global__ void silu(half *a, const half *up) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = a[i];
    a[i] = x * sig(x) * (up ? float(up[i]) : 1.f);
}
__global__ void axpy(half *x, const half *delta, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = float(x[i]) + scale * float(delta[i]);
}
__global__ void makeContext(half *base, const half *taps, const float *logits) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, layer = blockIdx.y;
    float total = 0, a = 0, m = -INFINITY;
    for (int i = 0; i < 6; ++i) m = fmaxf(m, logits[6 * layer + i]);
    for (int i = 0; i < 6; ++i) {
        float p = expf(logits[6 * layer + i] - m);
        a += p * float(taps[i * H + j]);
        total += p;
    }
    base[(layer + 1) * H + j] = float(base[j]) + a / total;
}
// The slot checkpoint is [6, 512, H]. Sum each tile along its
// contiguous columns instead of dispatching six single-row GEMMs.
__global__ void slotUp(const half *x, const half *w, half *y) {
    const int col = blockIdx.x * 32 + threadIdx.x % 32;
    const int warp = threadIdx.x / 32, slot = blockIdx.y;
    __shared__ float parts[8][32];
    float sum = 0;
#pragma unroll 8
    for (int j = warp; j < 512; j += 8)
        sum += float(x[slot * 512 + j]) * float(w[(slot * 512 + j) * H + col]);
    parts[warp][col % 32] = sum;
    __syncthreads();
    if (!warp) {
#pragma unroll
        for (int i = 1; i < 8; ++i) sum += parts[i][col % 32];
        y[slot * H + col] = sum;
    }
}
__global__ void initSlots(half *h, const half *anchor, const half *gate, const half *slots) {
    float sum = 0;
    for (int j = threadIdx.x; j < H; j += blockDim.x) sum += float(anchor[j]) * float(anchor[j]);
    float rms = sqrtf(fmaxf(1e-6f, reduce(sum) / H));
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        int i = blockIdx.x * H + j;
        h[i] = blockIdx.x ? rms * (float(h[i]) + float(slots[i - H]))
                          : float(anchor[j]) + float(gate[j]) * float(h[i]);
    }
}
__global__ void inject(half *h, const half *ctx, const half *gate, const half *write, float scale,
                       const half *weight, half *out) {
    int off = blockIdx.x * H;
    float sum = 0;
    for (int j = threadIdx.x; j < H; j += blockDim.x) sum += float(h[off + j]) * float(h[off + j]);
    float rms = sqrtf(reduce(sum) / H);
    sum = 0;
    half x[8];
#pragma unroll
    for (int j = threadIdx.x; j < H; j += 256) {
        int i = off + j;
        const half v = float(h[i]) + (write ? rms * scale * float(write[i]) : 0.f) + float(ctx[j]) * float(gate[j]);
        h[i] = v;
        x[j / 256] = v;
        sum += float(v) * float(v);
    }
    const float inv = rsqrtf(reduce(sum) / H + 1e-6f);
#pragma unroll
    for (int j = threadIdx.x; j < H; j += 256) out[off + j] = float(x[j / 256]) * inv * float(weight[j]);
}
__global__ void conv2(const half *x, const half *proj, const half *base, half *out, bool residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = i % H, r = i / H;
    int off = (residual ? 2 : 0);
    base += off * H + j;
    proj += r * 512 + off * 128 + j / 16;
    float v = (float(base[0]) + float(proj[0])) * float(x[i]);
    if (r) v += (float(base[H]) + float(proj[128])) * float(x[i - H]);
    out[i] = v + (residual ? float(out[i]) : 0.f);
}
__global__ void steerInput(const half *x, const half *steer, half *q, half *kv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float s = steer ? float(steer[i]) : 0.f;
    q[i] = float(x[i]) + s;
    kv[i] = float(x[i]) + 0.5f * s;
}

// QSA uses split-half RoPE on the first 64 channels. Each query is followed
// by its 256 gate channels, which are deliberately left untouched.
struct CacheView {
    View x;
    const int *pages;
    int pageSize, stride, heads;
    __device__ size_t offset(int t, int head) const {
        if (!pages) return size_t(head) * stride + t * 256;
        int p = pages[t / pageSize];
        return ((size_t(p) * pageSize + t % pageSize) * heads + head) * 256;
    }
};
// The graph owns all scratch. Only this descriptor refers to request storage.
// Refresh it on each replay, including on prefix restore or a change of width.
struct DraftParams {
    int len, anchor;
    float temperature, draw[N];
    CacheView key[5][2], value[5][2];
    View state[2][2];
    const int *indices[5];
    int stride[5];
};
__global__ void anchorInput(View emb, const DraftParams *p, int *tok, half *expected) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (!j) tok[0] = p->anchor;
    expected[j] = emb[p->anchor * H + j];
}
__global__ void rope(half *x, const half *norm, const half *scale, const DraftParams *p) {
    int pos = p->len;
    int head = blockIdx.x, j = threadIdx.x;
    x += (blockIdx.y * gridDim.x + head) * (scale ? 512 : 256);
    float v = float(x[j]);
    v *= rsqrtf(reduce(v * v) / 256.f + 1e-6f) * (1.f + float(norm[j]));
    __shared__ float z[64];
    if (j < 64) z[j] = v;
    __syncthreads();
    if (j < 64) {
        float angle = (pos + int(blockIdx.y)) * powf(1e7f, -float(j % 32) / 32);
        v = v * cosf(angle) + (j < 32 ? -1.f : 1.f) * z[j ^ 32] * sinf(angle);
    }
    x[j] = v * (scale ? 1.f + float(scale[head * 256 + j]) : 1.f);
}
CacheView cacheView(const Data &d) {
    require(!d.kvMemCache && d.dims.size() == 3 && d.dims[2] == 256, "unsupported target KV layout");
    if (d.isPagedKVCache) {
        require(d.pagedKVCacheData && d.pageLen > 0 && d.cudaData, "missing target page table");
        return {view(*d.pagedKVCacheData), (const int *)d.cudaData, d.pageLen, 0, d.dims[0]};
    }
    return {view(d), nullptr, 0, int(d.strides[0]), d.dims[0]};
}
// The draft combines sparse history from the last committed QSA row with a
// dense local window. Ignore duplicate attention sinks and any rejected suffix.
constexpr int History = 2048, Window = 512;
__global__ void selectHistory(const DraftParams *p, int *ids) {
    const int layer = blockIdx.x;
    ids += layer * History;
    int len = p->len;
    if (len <= History) {
        for (int j = threadIdx.x; j < History; j += blockDim.x) ids[j] = j < len ? j : -1;
        return;
    }
    const int *raw = p->indices[layer];
    int n = p->stride[layer];
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    int kept = 0, tail = len - Window;
    const bool compressed = n == History / 4;
    const int entries = compressed ? History : n;
    for (int base = 0; base < entries && kept < History - Window; base += 256) {
        int i = base + threadIdx.x, id = i < entries ? raw[compressed ? i / 4 : i] : -1;
        if (compressed && id >= 0) id = id * 4 + i % 4;
        int valid = id >= 0 && id < tail && (compressed || i < 3 || (id != raw[0] && id != raw[1] && id != raw[2]));
        int rank, count;
        Scan(temp).ExclusiveSum(valid, rank, count);
        if (valid && kept + rank < History - Window) ids[kept + rank] = id;
        kept = min(kept + count, History - Window);
        __syncthreads();
    }
    for (int j = threadIdx.x; j < History - kept; j += 256) ids[kept + j] = j < Window ? tail + j : -1;
}
__global__ void gatherKv(const DraftParams *p, int layer, int h, const int *idx, half *buf) {
    const auto &k = p->key[layer][h];
    const auto &v = p->value[layer][h];
    int head = h % k.heads, len = p->len;
    // One warp copies a row. Vectorize both the cache read and the P2P store.
    int t = blockIdx.x * 4 + threadIdx.x / 32, j = threadIdx.x % 32;
    int id = idx[t];
    auto row = [&](const CacheView &c) {
        if (id < 0 || id >= len) return uint4{};
        size_t off = c.offset(id, head) + j * 8;
        if (c.x.type == FLOAT16 && off % 8 == 0)
            return reinterpret_cast<const uint4 *>(c.x.p)[off / 8];
        uint4 res;
        auto data = reinterpret_cast<half *>(&res);
        if (c.x.type == FP8_E4M3 && off % 8 == 0) {
            uint2 pair = reinterpret_cast<const uint2 *>(c.x.p)[off / 8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                data[i] = float(reinterpret_cast<const __nv_fp8_e4m3 *>(&pair)[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) data[i] = c.x[off + i];
        }
        return res;
    };
    reinterpret_cast<uint4 *>(buf)[t * 32 + j] = row(k);
    reinterpret_cast<uint4 *>(buf)[(History + t) * 32 + j] = row(v);
}
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// One warp reads a 16-key tile once for all eight query heads of a KV head.
__global__ void qsaScoreTile(const half *q, const half *kv, const half *local, const int *idx, float *scores) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    int group = blockIdx.y, base = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (base >= History + N) return;
    int g = threadIdx.x % 32 / 4, pair = threadIdx.x % 4;
    auto key = [&](int t) {
        return t < History ? kv + ((group & 1) * 2 * History + t) * 256 :
               local + (min(t - History, N - 1) * 2 + (group & 1)) * 256;
    };
    const auto *k0 = (const uint4 *)key(base + g);
    const auto *k1 = (const uint4 *)key(base + g + 8);
    const auto *query = (const uint4 *)(q + (group * 8 + g) * 512);
    float a = 0, b = 0, c = 0, d = 0;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
        uint4 x = k0[i + pair], y = k1[i + pair], z = query[i + pair];
        q4_sm75::Mma(a, b, c, d, x.x, y.x, z.x);
        q4_sm75::Mma(a, b, c, d, x.y, y.y, z.y);
        q4_sm75::Mma(a, b, c, d, x.z, y.z, z.z);
        q4_sm75::Mma(a, b, c, d, x.w, y.w, z.w);
    }
    auto store = [&](int t, float lo, float hi) {
        if (t >= History + N) return;
        bool ok = t < History ? idx[t] >= 0 : t - History <= group / 2;
        auto dst = scores + (group * 8 + pair * 2) * (History + N) + t;
        dst[0] = ok ? lo * 0.0625f : -INFINITY;
        dst[History + N] = ok ? hi * 0.0625f : -INFINITY;
    };
    store(base + g, a, b);
    store(base + g + 8, c, d);
#endif
}
#endif
__global__ void qsaScore(const half *q, const half *kv, const half *local, const int *idx, int count,
                         float *scores) {
    int row = blockIdx.y, head = row % 16, t = blockIdx.x * 8 + threadIdx.x / 32;
    int j = threadIdx.x % 32;
    if (t >= count + N) return;
    const half *key =
        t < count ? kv + ((head / 8) * 2 * count + t) * 256 : local + ((t - count) * 2 + head / 8) * 256;
    float dot = 0;
#pragma unroll
    for (int i = 0; i < 256; i += 32) dot += float(q[row * 512 + j + i]) * float(key[j + i]);
    for (int i = 16; i; i /= 2) dot += __shfl_xor_sync(0xffffffff, dot, i);
    bool ok = t < count ? idx[t] >= 0 : t - count <= row / 16;
    if (!j) scores[row * (count + N) + t] = ok ? dot * 0.0625f : -INFINITY;
}
__global__ void qsaWeights(const float *sink, int count, float *scores, float *stats, float *scales) {
    int row = blockIdx.x, head = row % 16, j = threadIdx.x;
    scores += row * (count + N);
    float m = -INFINITY, z = 0;
    for (int t = j; t < count + N; t += 256) m = fmaxf(m, scores[t]);
    m = reduce<true>(m);
    for (int t = j; t < count + N; t += 256) {
        float p = expf(scores[t] - m);
        z += p;
        scores[t] = p;
    }
    z = reduce(z);
    float lse = m + logf(z), skip = sig(sink[head] - lse);
    if (!j) {
        stats[row / 16 * 32 + head] = skip;
        stats[row / 16 * 32 + 16 + head] = tanhf(0.1f * lse);
        scales[row] = (1.f - skip) / z;
    }
}
// Eight heads share the same value matrix. Compute their products with
// the FP32 scores as a leading half plus its residual, accumulating in FP32.
constexpr int Slices = 8;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
__global__ void qsaValue(const half *kv, const float *scores, float *partial) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int stride = History + N;
    const int group = blockIdx.y, slice = blockIdx.z;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int g = lane / 4, pair = lane % 4;
    const int col = blockIdx.x * 64;
    kv += ((group % 2 * 2 + 1) * History + slice * (History / Slices)) * 256 + col;
    scores += (group * 8 + g) * stride + slice * (History / Slices);
    __shared__ half tile[4][8][72];
    float acc[4][4]{};
#pragma unroll 2
    for (int off = warp * 8; off < History / Slices; off += 32) {
        float a = scores[off + pair * 2], b = scores[off + pair * 2 + 1];
        half2 hi = __floats2half2_rn(a,b);
        float2 h = __half22float2(hi);
        half2 lo = __floats2half2_rn(a-h.x,b-h.y);
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<uint4 *>(&tile[warp][i*4+lane/8][lane%8*8]) =
                *reinterpret_cast<const uint4 *>(kv + (off+i*4+lane/8)*256 + lane%8*8);
        __syncwarp();
#pragma unroll
        for (int i=0;i<4;++i) {
            uint32_t x,y;
            auto ptr = __cvta_generic_to_shared(&tile[warp][lane%8][16*i + (lane/8%2)*8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                          : "=r"(x), "=r"(y) : "r"(unsigned(ptr)));
            auto &r = acc[i];
            q4_sm75::Mma(r[0],r[1],r[2],r[3],x,y,*reinterpret_cast<uint32_t *>(&hi));
            q4_sm75::Mma(r[0],r[1],r[2],r[3],x,y,*reinterpret_cast<uint32_t *>(&lo));
        }
        __syncwarp();
    }
    __shared__ float red[4][8][64];
#pragma unroll
    for (int i=0;i<4;++i) {
        red[warp][pair*2][i*16+g] = acc[i][0];
        red[warp][pair*2+1][i*16+g] = acc[i][1];
        red[warp][pair*2][i*16+g+8] = acc[i][2];
        red[warp][pair*2+1][i*16+g+8] = acc[i][3];
    }
    __syncthreads();
#pragma unroll
    for (int i=threadIdx.x;i<512;i+=128) {
        float v = 0;
#pragma unroll
        for (int w=0;w<4;++w) v+=red[w][i/64][i%64];
        partial[((slice * N * 16 + group * 8) + i/64) * 256 + col + i%64] = v;
    }
#endif
}
#endif
__global__ void qsaOutput(const half *q, const float *partial, const half *local, const float *scores,
                          half *out, const float *scales) {
    int row = blockIdx.x, j = threadIdx.x, group = (row / 8) & 1;
    float acc = 0;
#pragma unroll
    for (int i = 0; i < Slices; ++i) acc += partial[(i * N * 16 + row) * 256 + j];
    for (int t = 0; t <= row / 16; ++t)
        acc += scores[row * (History + N) + History + t] * float(local[t * 512 + group * 256 + j]);
    out[row * 256 + j] = acc * scales[row] * sig(float(q[row * 512 + 256 + j]));
}
__global__ void qsaOriginal(const half *q, const half *kv, const half *local, const float *scores, half *out,
                          const float *scales) {
    // Four query heads share one value tile. Retain the original FP32
    // reduction order for every head, including the causal local suffix.
    constexpr int stride = History + N;
    int row = blockIdx.y * 4, group = (row / 8) & 1;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = blockIdx.x * 32 + lane;
    scores += row * stride;
    kv += (2 * group + 1) * History * 256;
    float v[4]{};
#pragma unroll 8
    for (int t = warp; t < History; t += 8) {
        float val = kv[t * 256 + j];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += scores[i * stride + t] * val;
    }
    __shared__ float partial[4][8][32];
#pragma unroll
    for (int i = 0; i < 4; ++i) partial[i][warp][lane] = v[i];
    __syncthreads();
    if (warp >= 4) return;
    row += warp;
    float acc = partial[warp][0][lane];
#pragma unroll
    for (int w = 1; w < 8; ++w) acc += partial[warp][w][lane];
    for (int t = 0; t <= row / 16; ++t)
        acc += scores[warp * stride + History + t] * float(local[t * 512 + group * 256 + j]);
    out[row * 256 + j] = acc * scales[row] * sig(float(q[row * 512 + 256 + j]));
}
__global__ void conv4(const half *src, int stride, const half *weight, half *out, bool normalize) {
    int j = threadIdx.x, col = blockIdx.x * 128 + j, row = blockIdx.y;
    float a = 0;
    for (int t = 0; t < 4; ++t) a += float(src[(row + t) * stride + col]) * float(weight[col * 4 + t]);
    a *= sig(a);
    if (normalize) a *= rsqrtf(reduce(a * a) + 1e-6f);
    out[row * stride + col] = a;
}
// Prepend the three committed activations to both GDN projections so
// their weights are streamed once for all ten rows.
__global__ void packHistory(const half *boundary, const half *x, const half *q, half *packed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    half v = i < 3 * H ? boundary[i] : q[i - 3 * H];
    packed[i] = v;
    packed[10 * H + i] = i < 3 * H ? v : x[i - 3 * H];
}
// The small control matrices use a block per output. Both GDN gates share a grid.
__global__ void controlDown(const half *x, const half *wa, half *a, const half *wb = nullptr, half *b = nullptr) {
    int row = blockIdx.y, col = blockIdx.x;
    const half *w = (blockIdx.z ? wb : wa) + col * H;
    float v = 0;
#pragma unroll
    for (int j = threadIdx.x; j < H; j += 128)
        v += float(x[row * H + j]) * float(w[j]);
    v = reduce(v);
    if (!threadIdx.x) (blockIdx.z ? b : a)[row * gridDim.x + col] = v;
}
// Direct causal delta recurrence. The target state stays read-only.
__global__ void recurrence(const DraftParams *p, int index, int ranks, const half *q, const half *kv, const half *a, const half *b,
                           const float *logA, const float *bias, float *out) {
    int hv = blockIdx.x, hk = hv / 2, col = blockIdx.y * blockDim.x + threadIdx.x;
    int perRank = 32 / ranks;
    View state = p->state[index][hv / perRank];
    float s[128];
#pragma unroll
    for (int j = 0; j < 128; ++j) s[j] = state[((hv % perRank) * 128 + j) * 128 + col];
    for (int t = 0; t < N; ++t) {
        if (kv) {
            float x = float(a[t * 32 + hv]) + bias[hv];
            float g = expf(-expf(logA[hv]) * (x > 20 ? x : log1pf(expf(x))));
            const half *k = kv + t * 6144 + hk * 128;
            float pred = 0;
#pragma unroll
            for (int j = 0; j < 128; ++j) pred += s[j] * float(k[j]);
            float delta = (float(kv[t * 6144 + H + hv * 128 + col]) - g * pred) * sig(float(b[t * 32 + hv]));
#pragma unroll
            for (int j = 0; j < 128; ++j) s[j] = g * s[j] + delta * float(k[j]);
        }
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 128; ++j) sum += s[j] * float(q[t * H + hk * 128 + j]);
        out[(t * 32 + hv) * 128 + col] = sum * 0.08838834764831845f;
    }
}
__global__ void gatedNorm(const float *x, const half *w, const half *z, half *out) {
    int j = threadIdx.x, i = blockIdx.x * 128 + j;
    float v = x[i], r = rsqrtf(reduce(v * v) / 128.f + 1e-6f);
    out[i] = v * r * float(w[j]) * sig(float(z[i]));
}
__global__ void clsmGate(const float *stats, const float *w, const float *bias, half *h) {
    int j = threadIdx.x, i = blockIdx.x * 128 + j;
    float v = float(h[i]) + bias[j];
    for (int k = 0; k < 32; ++k) v += stats[blockIdx.x * 32 + k] * w[j * 32 + k];
    h[i] = v * sig(v);
}
__global__ void clsmAdd(half *ao, const half *go, const half *g, const float *base) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ao[i] = float(ao[i]) + float(go[i]) * (base[i % H] + 0.5f * tanhf(float(g[i])));
}

// The bridge reads a fixed core and two routed clusters. Invalid or repeated
// core entries in a cluster have zero probability, not an extra softmax term.
// Read individual rows directly from their owner. The full projection runs
// in parallel on both target shards so it never streams weights over the link.
struct Vocabulary {
    const half *local = nullptr, *remote = nullptr;
    // Staged lookups only contain the requested remote rows, in request order.
    const half *selected = nullptr;
    __device__ half operator[](int i) const {
        constexpr int split = (V / 2) * H;
        return remote && i >= split ? remote[i - split] : local[i];
    }
};
template<bool Transpose>
__global__ void coreRows(const int64_t *ids, Vocabulary lm, View emb, half *wc, half *ec) {
    int id = ids[blockIdx.x];
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        wc[blockIdx.x * H + j] = lm.selected && id >= V / 2 ?
            lm.selected[blockIdx.x * H + j] : lm[id * H + j];
        ec[Transpose ? j * Core + blockIdx.x : blockIdx.x * H + j] = emb[id * H + j];
    }
}
__device__ int best(float x, int id) {
    float m = reduce<true>(x);
    return -int(reduce<true>(x == m ? -float(id) : -1e9f));
}
__global__ void route(const half *scores, const int *tokens, const bool *novel, const bool *valid, int *ids) {
    int j = threadIdx.x, r = blockIdx.x, prev = -1;
    for (int c = 0; c < 2; ++c) {
        float x = -INFINITY;
        int id = -1;
        for (int i = j; i < 1024; i += 256) {
            float v = scores[r * 1024 + i];
            if (i != prev && v > x) {
                x = v;
                id = i;
            }
        }
        prev = best(x, id);
        int off = prev * 256 + j;
        ids[r * Dyn + c * 256 + j] = prev >= 0 && prev < 1024 && valid[off] && novel[off] ? tokens[off] : -1;
    }
}
// The shortlist is known before the first correction. Fetch remote
// rows during independent work, leaving local rows in the original head.
template <class Id>
__global__ void prefetchRows(const half *w, const Id *ids, half *dst) {
    int i = blockIdx.x, id = ids[i];
    if (id < V / 2 || id >= V) return;
    reinterpret_cast<uint4 *>(dst + i * H)[threadIdx.x] =
        reinterpret_cast<const uint4 *>(w + (id - V / 2) * H)[threadIdx.x];
}
template<int Shard = -1>
__global__ void dotRows(const half *x, Vocabulary w, const int *ids, float *logits, const half *cached = nullptr) {
    int i = blockIdx.y * gridDim.x + blockIdx.x, id = ids[i];
    if constexpr (Shard >= 0) {
        if ((id >= V / 2) != bool(Shard)) return;
    }
    float v = 0;
    if (id >= 0 && id < V) {
        const half *row = id >= V / 2 && w.remote ?
            (cached ? cached + i * H : w.remote + (id - V / 2) * H) : w.local + id * H;
#pragma unroll
        for (int j = threadIdx.x; j < H / 8; j += 128) {
            uint4 a = reinterpret_cast<const uint4 *>(row)[j];
            uint4 b = reinterpret_cast<const uint4 *>(x + blockIdx.y * H)[j];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                v += float(reinterpret_cast<const half *>(&a)[k]) * float(reinterpret_cast<const half *>(&b)[k]);
        }
    }
    v = reduce(v);
    if (!threadIdx.x) logits[i] = id >= 0 && id < V ? v : -INFINITY;
}
__global__ void mixture(const half *core, float *dyn, float beta, half *prob) {
    int r = blockIdx.x, j = threadIdx.x;
    float m = -INFINITY, z = 0;
    for (int i = j; i < Core; i += 256) m = fmaxf(m, float(core[r * Core + i]));
    for (int i = j; i < Dyn; i += 256) m = fmaxf(m, dyn[r * Dyn + i]);
    m = reduce<true>(m);
    for (int i = j; i < Core; i += 256) z += expf((float(core[r * Core + i]) - m) * beta);
    for (int i = j; i < Dyn; i += 256) z += expf((dyn[r * Dyn + i] - m) * beta);
    z = reduce(z);
    for (int i = j; i < Core; i += 256) prob[r * Core + i] = expf((float(core[r * Core + i]) - m) * beta) / z;
    for (int i = j; i < Dyn; i += 256) dyn[r * Dyn + i] = expf((dyn[r * Dyn + i] - m) * beta) / z;
}
// Each warp streams contiguous columns from one candidate at a time.
__global__ void dynamicParts(View emb, const int *ids, const float *p, float *out) {
    constexpr int Warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, r = blockIdx.y;
    int j = blockIdx.x * 32 + lane;
    float v = 0.f;
#pragma unroll 4
    for (int i = r * Dyn + warp; i < (r + 1) * Dyn; i += Warps) {
        int id = ids[i];
        if (id >= 0 && id < V) v += p[i] * emb[id * H + j];
    }
    out[(warp * 6 + r) * H + j] = v;
}
__global__ void addDynamic(const float *part, half *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = out[i];
#pragma unroll
    for (int b = 0; b < 8; ++b) sum += part[b * 6 * H + i];
    out[i] = sum;
}
__global__ void causal(const half *q, const half *k, const half *v, half *out, int start) {
    int r = blockIdx.y + start, head = blockIdx.x, dim = blockDim.x, n = dim * gridDim.x;
    int j = head * dim + threadIdx.x;
    float m = -INFINITY, z = 0, acc = 0;
    float slope = -0.25f * exp2f(float(head) / (gridDim.x - 1));
    for (int t = 0; t <= r; ++t) {
        float score = reduce(float(q[r * n + j]) * float(k[t * n + j])) * rsqrtf(float(dim)) + slope * (r - t);
        float next = fmaxf(m, score), a = expf(m - next), b = expf(score - next);
        acc = acc * a + b * float(v[t * n + j]);
        z = z * a + b;
        m = next;
    }
    out[r * n + j] = acc / z;
}
__global__ void spineStep(half *u, half *mod, const half *attn, const half *adj, const half *gq, const half *ge,
                          const float *bias, const float *rec, const half *ctx, const half *latent, half *steer) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = i % 512;
    float v = sig(float(gq[i]) + float(ge[i]) + bias[j]) * (float(attn[i]) + float(adj[i]));
    if (rec) v += sig(rec[j]) * float(u[i]);
    u[i] = v;
    mod[i] = v * (1.f + tanhf(float(ctx[i])));
    steer[(i / 512) * 1024 + j] = latent[i];
    steer[(i / 512) * 1024 + 512 + j] = v;
}
__global__ void tailInput(const int *token, View emb, Vocabulary lm, const half *expected, const half *u,
                          half *cat, half *in, const half *ew, const half *lw, const half *iw, const half *uw) {
    const int op = blockIdx.x, row = token[0], n = op == 3 ? 512 : H;
    const half *weight = op == 0 ? ew : op == 1 ? lw : op == 2 ? iw : uw;
    half *dst = op < 2 ? cat + (op + 1) * H : in + (op - 2) * H;
    float values[8], sum = 0;
    const int base = row * H + threadIdx.x * 8;
    const bool packed = op != 3 && (op == 1 || emb.type == FLOAT16 || emb.type == BFLOAT16);
    uint4 group{};
    if (packed) {
        auto src = op != 1 ? static_cast<const half *>(emb.p) + base :
            lm.selected && row >= V / 2 ? lm.selected + threadIdx.x * 8 :
            lm.remote && row >= V / 2 ? lm.remote + (base - (V / 2) * H) : lm.local + base;
        group = *reinterpret_cast<const uint4 *>(src);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = op == 3 ? i * 256 + threadIdx.x : threadIdx.x * 8 + i;
        float v = 0;
        if (j < n) {
            if (op == 3) v = u[j];
            else if (op == 1) v = reinterpret_cast<const half *>(&group)[i];
            else {
                if (!packed) v = emb[row * H + j];
                else if (emb.type == FLOAT16) v = reinterpret_cast<const half *>(&group)[i];
                else v = __uint_as_float(unsigned(reinterpret_cast<const uint16_t *>(&group)[i]) << 16);
                if (op == 2) v -= float(expected[j]);
                v = float(half(v));
            }
        }
        values[i] = v;
        sum += v * v;
    }
    float inv = rsqrtf(reduce(sum) / n + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = op == 3 ? i * 256 + threadIdx.x : threadIdx.x * 8 + i;
        if (j < n) dst[j] = values[i] * inv * float(weight[j]);
    }
}
// Find the exact FP16 shortlist using two byte histograms. Ties at the
// cutoff are filled in vocabulary order. Only the K survivors are sorted.
constexpr int Tile = 2048, Tiles = (V + Tile - 1) / Tile;
__device__ unsigned scoreKey(half score) {
    unsigned bits = __half_as_ushort(score);
    if (bits == 0x8000) bits = 0;
    return bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
}
template<bool Low>
__global__ void scoreHistogram(const half *scores, int *hist, const int *cut) {
    __shared__ int bins[256];
    int j = threadIdx.x, row = blockIdx.y, tile = blockIdx.x;
    bins[j] = 0;
    __syncthreads();
    const unsigned high = Low ? cut[row * 2] : 0;
#pragma unroll
    for (int i = j; i < Tile; i += 256) {
        int id = tile * Tile + i;
        if (id < V) {
            unsigned key = scoreKey(scores[row * V + id]);
            if (!Low || (key >> 8) == high)
                atomicAdd(bins + (Low ? key & 255 : key >> 8), 1);
        }
    }
    __syncthreads();
    hist[(row * Tiles + tile) * 256 + j] = bins[j];
}
template<bool Low>
__global__ void scoreCut(const int *hist, int *cut) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    int j = 255 - threadIdx.x, row = blockIdx.x;
    int count = 0;
    for (int i = 0; i < Tiles; ++i) count += hist[(row * Tiles + i) * 256 + j];
    int before;
    Scan(temp).ExclusiveSum(count, before);
    const int want = Low ? cut[row * 2 + 1] : K;
    __syncthreads();
    if (before < want && before + count >= want) {
        if (Low) cut[row * 2] = (cut[row * 2] << 8) | j;
        else {
            cut[row * 2] = j;
            cut[row * 2 + 1] = want - before;
        }
    }
}
__global__ void scoreCounts(const half *scores, const int *cut, int2 *counts) {
    int tile = blockIdx.x, row = blockIdx.y;
    unsigned threshold = cut[2 * row];
    int value = 0;
#pragma unroll
    for (int j = 0; j < Tile; j += 256) {
        const int id = tile * Tile + j + threadIdx.x;
        if (id < V) {
            unsigned key = scoreKey(scores[row * V + id]);
            value += (key > threshold) + ((key == threshold) << 12);
        }
    }
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    int rank, total;
    Scan(temp).ExclusiveSum(value, rank, total);
    if (!threadIdx.x) counts[row * Tiles + tile] = make_int2(total & 4095, total >> 12);
}
__global__ void scoreOffsets(int2 *counts) {
    using Scan = cub::BlockScan<int, 128>;
    static_assert(Tiles <= 128);
    __shared__ typename Scan::TempStorage temp;
    const int tile = threadIdx.x, i = blockIdx.x * Tiles + tile;
    const int2 n = tile < Tiles ? counts[i] : make_int2(0, 0);
    int gt, eq, total;
    Scan(temp).ExclusiveSum(n.x, gt, total);
    __syncthreads();
    Scan(temp).ExclusiveSum(n.y, eq);
    if (tile < Tiles) counts[i] = make_int2(gt, total + eq);
}
__global__ void compactScores(const half *scores, const int *cut, const int2 *counts, int *ids) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;
    int tile = blockIdx.x, row = blockIdx.y;
    int2 off = counts[row * Tiles + tile];
    const unsigned threshold = cut[2 * row];
    int keys[8], value = 0;
    int base = tile * Tile + threadIdx.x * 8;
    if (base < V) {
        uint4 pack = *reinterpret_cast<const uint4 *>(scores + row * V + base);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned key = scoreKey(reinterpret_cast<const half *>(&pack)[j]);
            keys[j] = (key > threshold) + ((key == threshold) << 12);
            value += keys[j];
        }
    }
    int rank;
    Scan(temp).ExclusiveSum(value, rank);
    if (base >= V) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int dst = keys[j] == 1 ? off.x + (rank & 4095) : off.y + (rank >> 12);
        if (keys[j] && dst < K) ids[row * K + dst] = base + j;
        rank += keys[j];
    }
}
__global__ void orderShortlist(const half *scores, int *ids) {
    using Sort = cub::BlockRadixSort<unsigned short, 256, 4, int>;
    __shared__ typename Sort::TempStorage temp;
    unsigned short keys[4];
    int values[4];
    int base = blockIdx.x * K + threadIdx.x * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = ids[base + i];
        keys[i] = scoreKey(scores[blockIdx.x * V + values[i]]);
    }
    Sort(temp).SortDescending(keys, values);
#pragma unroll
    for (int i = 0; i < 4; ++i) ids[base + i] = values[i];
}
// The tail corrector supplies logits over the first-pass shortlist. Select
// the best 16 corrected rows, then draw from the same proposal as DFlash2.
// Only the target applies the request's top-k and nucleus filters.
__global__ void selectToken(float *logits, const int *ids, const DraftParams *params, int row, int *out,
                            int *candidate, float *prob) {
    __shared__ float scratch[32];
    const int j = threadIdx.x;
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage temp;
    float keys[4];
    int values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        keys[i] = logits[j * 4 + i];
        values[i] = ids[j * 4 + i];
    }
    Sort(temp).SortDescendingBlockedToStriped(keys, values);
    if (j < Top) candidate[j] = values[0];
    if (j < 32) {
        float q;
        bool valid;
        __syncwarp();
        const int selected = dflash::SelectCandidate(j < Top ? keys[0] : -INFINITY, Top,
                                                      params->temperature, params->draw[row],
                                                      false, scratch, q, valid);
        if (j < Top) prob[j] = valid ? q : 0.f;
        if (!j) *out = valid ? candidate[selected] : 0;
    }
}

struct Tensor {
    void *ptr;
    bool packed = false;
    size_t size, fileOffset, deviceOffset;
    string dtype;
    std::vector<int> shape;
};
const auto Stream = cudaStreamPerThread;
void copy(void *dst, const void *src, size_t bytes) {
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, Stream));
}
void mm(const half *x, const half *w, half *y, int rows, int n, int k, bool transpose = true, int stride = 0) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (transpose && !stride && n <= Core && q4_sm75::TryDraftLinear(x, w, y, rows, n, k)) return;
#endif
    const float one = 1, zero = 0;
    auto handle = getQ4CublasFp32ReductionHandle();
    if (!handle) handle = getQ4CublasHandle();
    auto status = cublasGemmEx(handle, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, rows, k, &one, w,
                               CUDA_R_16F, transpose ? k : n, x, CUDA_R_16F, k, &zero, y, CUDA_R_16F,
                               stride ? stride : n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    require(status == CUBLAS_STATUS_SUCCESS, "GEMM failure " + to_string(int(status)));
}
void add(half *x, const half *delta, int rows = N, float scale = 1.f) {
    axpy<<<rows * H / 256, 256, 0, Stream>>>(x, delta, scale);
}
void activate(half *a, int n, const half *up = nullptr) { silu<<<n / 128, 128, 0, Stream>>>(a, up); }
} // namespace

struct DSpine2::Impl {
    int device;
    Buffer weights, headStore, scratch;
    DraftParams *params;
    int ranks = 1, graphWidth = 0, peer = -1;
    void *peerTable = nullptr, *peerWeights = nullptr;
    half *peerScratch = nullptr;
    half *peerInput = nullptr;
    cudaEvent_t inputReady = nullptr, scoresReady = nullptr;
    bool tpHead = false, packHead = false, packBody = false;
    // The fallback keeps the draft on the owner. The target vocabulary and
    // caches stay sharded. The two streams take turns using one pinned plane.
    struct alignas(16) Staging {
        DraftParams request;
        alignas(16) int64_t ids[Core];
        alignas(16) float state[2][16 * 128 * 128];
        alignas(16) half rows[Core * H];
    };
    Staging *host = nullptr;
    bool stagedHead = false;
    void *shortHead[2]{};
    float *partials[2]{};
    bool warmed = false;
    void *exec = nullptr;
    ~Impl() {
        if (exec) Q4CudaGraphExecDestroy(exec);
        if (inputReady) cudaEventDestroy(inputReady);
        if (host) cudaFreeHost(host);
        if (peer >= 0) {
            CudaDeviceScope guard({peer});
            if (scoresReady) cudaEventDestroy(scoresReady);
            if (peerInput) Q4CudaFree(peerInput);
            if (peerTable) Q4CudaFree(peerTable);
            if (peerWeights) Q4CudaFree(peerWeights);
            if (peerScratch) Q4CudaFree(peerScratch);
        }
    }
    Vocabulary head;
    View embedding{};
    std::map<string, Tensor> tensors;
    std::map<string, std::vector<float>> scales;
    size_t used = 0;
    static constexpr size_t arenaSize = 128ull << 20;
    half *coreHead, *coreEmbed;
    int *historyIds, *peerIds = nullptr;
    half *historyKv;
    int *sorted;
    half *scores;
    std::mt19937 rng{std::random_device{}()};

    template <class T = half> T *take(size_t count) {
        size_t off = used;
        used = (used + sizeof(T) * count + 255) & ~size_t(255);
        require(used <= arenaSize, "draft workspace exceeded");
        return reinterpret_cast<T *>((char *)scratch.p + off);
    }
    template <class T = half> T *get(const string &name, size_t count) const {
        auto it = tensors.find(name);
        require(it != tensors.end(), "missing tensor " + name);
        const auto &t = it->second;
        const char *type = std::is_same_v<T, float>     ? "F32"
                           : std::is_same_v<T, half>    ? "BF16"
                           : std::is_same_v<T, int>     ? "I32"
                           : std::is_same_v<T, int64_t> ? "I64"
                                                        : "BOOL";
        require(!t.packed && t.size == count * sizeof(T) && t.dtype == type, "wrong size or type for " + name);
        return static_cast<T *>(t.ptr);
    }
    // Split independent projections across the ranks without duplicating weights.
    bool peerTensor(const string &name) const {
        return name.find(".gdn_reader.") != string::npos || name.find(".mlp.up_proj.") != string::npos ||
               (!packBody && (name == "tail_corrector.up_proj.weight" || name == "tail_corrector.pfx_v.weight")) ||
               name == "context_proj.weight" ||
               name == "context_norm.weight" || name == "layer_fusion_weights" ||
               name.find(".ctx_inject_proj.") != string::npos;
    }
    template<class Fn> void forkPeer(Fn fn) {
        check(cudaEventRecord(inputReady, Stream));
        CudaDeviceScope guard({peer});
        check(cudaStreamWaitEvent(Stream, inputReady));
        fn();
        check(cudaEventRecord(scoresReady, Stream));
    }
    void joinPeer() { check(cudaStreamWaitEvent(Stream, scoresReady)); }

    template <class Id> const half *fetchRows(const Id *ids, int count) {
        if (!stagedHead) return nullptr;
        require(count > 0 && count <= Core, "invalid staged vocabulary count");
        copy(host->ids, ids, size_t(count) * sizeof(Id));
        forkPeer([&] {
            prefetchRows<<<count, H / 8, 0, Stream>>>(head.remote, reinterpret_cast<Id *>(host->ids), host->rows);
        });
        joinPeer();
        return host->rows;
    }

    // Exclude tensor views, lookup tables, and narrow control vectors.
    bool packLinear(const string &name, int n, int k) const {
        if (!packBody || n < 256 || n > 8192 || n % 64 || k < 512 || k > 12288 || k % 64) return false;
        if (name.size() <= 7 || name.compare(name.size() - 7, 7, ".weight") != 0) return false;
        return name == "context_proj.weight" || name == "slot_init.down.weight" ||
               name == "mtp_slot0.eh_proj.weight" || name == "aux_fusion.down.weight" ||
               name.find("tail_corrector.") == 0 || name.find("layers.") == 0 ||
               name.find("bridge.") == 0;
    }
    void load(const string &path) {
        std::ifstream f(path + "model.safetensors", std::ios::binary | std::ios::ate);
        int64_t size = f.tellg();
        uint64_t len = 0;
        f.seekg(0);
        f.read((char *)&len, 8);
        require(f && len && len < (16u << 20) && int64_t(len) + 8 < size, "invalid model.safetensors");
        string header(len, ' '), err;
        f.read(header.data(), len);
        auto json = json11::Json::parse(header, err);
        require(err.empty() && json.is_object(), "bad safetensors header");
        size -= len + 8;
        require(size > 0 && size < (2ll << 30), "unexpected weight size");
        // Safetensors packs BF16 projections directly after scalar tensors.
        // Align each start for vectorized loads without keeping a second copy.
        size_t sizes[2]{};
        const size_t headBytes = packHead ? q4_sm75::DraftBytes(V / 2, H) : 0;
        // Each rank needs independent split-K partials during graph replay.
        if (packHead) sizes[0] = sizes[1] = headBytes + (packBody ? 8 * 10 * H * sizeof(float) : 0);
        std::vector<std::pair<size_t, size_t>> ranges;
        for (const auto &[name, desc] : json.object_items()) {
            if (name == "__metadata__") continue;
            const auto &offsets = desc["data_offsets"].array_items();
            require(offsets.size() == 2, "missing tensor range " + name);
            const double a = offsets[0].number_value(), b = offsets[1].number_value();
            const auto &type = desc["dtype"].string_value();
            const int unit = type == "BF16"                   ? 2
                       : type == "I64"                  ? 8
                       : type == "F32" || type == "I32" ? 4
                       : type == "BOOL"                 ? 1
                                                        : 0;
            require(unit && offsets[0].is_number() && offsets[1].is_number() &&
                    a >= 0 && a < b && b <= size && a == int(a) && b == int(b) && !(int(a) % unit),
                    "bad tensor range " + name);
            ranges.emplace_back(size_t(a), size_t(b));
            auto &t = tensors[name];
            t.fileOffset = size_t(a);
            t.size = size_t(b - a);
            t.dtype = type;
            size_t bytes = unit;
            require(desc["shape"].is_array(), "missing tensor shape " + name);
            for (const auto &dim : desc["shape"].array_items()) {
                double n = dim.number_value();
                require(n > 0 && n <= t.size / bytes && n == int(n), "invalid tensor shape " + name);
                bytes *= size_t(n);
                t.shape.push_back(int(n));
            }
            require(bytes == t.size, "invalid tensor size " + name);
            t.packed = type == "BF16" && t.shape.size() == 2 && packLinear(name, t.shape[0], t.shape[1]);
            auto &total = sizes[tpHead && peerTensor(name)];
            t.deviceOffset = total;
            total += t.packed ? q4_sm75::DraftBytes(t.shape[0], t.shape[1]) : (t.size + 15) & ~size_t(15);
        }
        std::sort(ranges.begin(), ranges.end());
        size_t end = 0;
        for (const auto &[start, next] : ranges) {
            require(start == end, "overlapping or missing tensor data");
            end = next;
        }
        require(end == size_t(size), "incomplete tensor data");
        require(tensors.count("bridge.cluster_routers.0.weight") && tensors.count("bridge.steer_scales"),
                "expected the full DSpine2 b8 with dynamic clusters (revision 52c91fbb); "
                "minimal-spine checkpoints are not supported");
        weights.alloc(sizes[0]);
        if (tpHead) {
            CudaDeviceScope guard({peer});
            peerWeights = Q4CudaMalloc(sizes[1]);
            peerScratch = (half *)Q4CudaMalloc((2 << 20) + 5 * History * sizeof(int));
            require(peerWeights && peerScratch, "peer draft allocation failed");
            peerIds = reinterpret_cast<int *>(peerScratch + (1 << 20));
        }
        void *store[] = {weights.p, peerWeights};
        for (int i = 0; i < 2 && packHead; ++i) {
            shortHead[i] = store[i];
            if (packBody) partials[i] = reinterpret_cast<float *>(static_cast<char *>(store[i]) + headBytes);
        }
        std::vector<unsigned char> buf;
        // Keep integer maps and FP32 gates intact. Dense BF16 projections
        // are converted to half before optional NVFP4 packing.
        for (auto &[name, t] : tensors) {
            const auto &type = t.dtype;
            const bool remote = tpHead && peerTensor(name);
            CudaDeviceScope guard({remote ? peer : device});
            t.ptr = static_cast<char *>(store[remote]) + t.deviceOffset;
            f.seekg(8 + len + t.fileOffset);
            buf.resize(t.size);
            f.read((char *)buf.data(), t.size);
            require(bool(f), "short read " + name);
            if (type == "I64") {
                require(name == "bridge.core_ids", "unexpected index tensor");
                for (size_t j = 0; j < t.size / 8; ++j) {
                    auto id = ((const int64_t *)buf.data())[j];
                    require(id >= 0 && id < V, "invalid core token");
                }
            }
            if (type == "F32" && t.size == 4 * sizeof(float))
                scales[name] = std::vector<float>((float *)buf.data(), (float *)buf.data() + 4);
            if (t.packed) {
                // Process one matrix at a time. No dense copy remains resident.
                Buffer staging;
                staging.alloc(t.size);
                auto tmp = static_cast<half *>(staging.p);
                check(cudaMemcpy(tmp, buf.data(), t.size, cudaMemcpyHostToDevice));
                convert<<<(t.size / 2 + 255) / 256, 256, 0, Stream>>>({tmp, BFLOAT16}, tmp, t.size / 2);
                check(cudaStreamSynchronize(Stream));
                require(q4_sm75::PackDraft(tmp, t.ptr, t.shape[0], t.shape[1]), "packing " + name);
                continue;
            }
            check(cudaMemcpy(t.ptr, buf.data(), t.size, cudaMemcpyHostToDevice));
            if (type == "BF16")
                convert<<<(t.size / 2 + 255) / 256, 256, 0, Stream>>>({t.ptr, BFLOAT16}, (half *)t.ptr,
                                                                      t.size / 2);
            if (remote) check(cudaStreamSynchronize(Stream));
        }
        check(cudaStreamSynchronize(Stream));
    }
    void bindHead(Data &weight, bool sharded) {
        require(weight.dims == std::vector<int>({V, H}), "expected 248320 x 2048 target head");
        if (!sharded && weight.dataType == FLOAT16 && weight.dataDevice == CUDA && weight.cudaData) {
            head.local = (const half *)weight.cudaData;
            return;
        }
        if (sharded && weight.dataType == FLOAT16 && !weight.IsRepacked) {
            tpHead = true;
            return;
        }
        const void *src = weight.dataDevice == CUDA ? weight.cudaData : weight.cpuData;
        require(src != nullptr, "target head unavailable before TP sharding");
        headStore.alloc(size_t(V) * H * sizeof(half));
        auto dest = (half *)headStore.p;
        head.local = dest;
        if (weight.dataType == DATA_GGUF_FORMAT) {
            require(!weight.IsRepacked, "expected an unmodified GGUF head");
            auto type = ggml_type(weight.ggmlType);
            auto decode = ggml_type_to_float(type);
            require(decode != nullptr, "unsupported GGUF head");
            const size_t stride = ggml_row_size(type, H);
            std::vector<char> raw(stride * 256);
            std::vector<float> values(H * 256);
            auto staging = take<float>(H * 256);
            for (int r = 0; r < V; r += 256) {
                int rows = std::min(V - r, 256);
                check(cudaMemcpy(raw.data(), (const char *)src + r * stride, rows * stride, cudaMemcpyDefault));
                decode(raw.data(), values.data(), rows * H);
                check(cudaMemcpy(staging, values.data(), rows * H * sizeof(float), cudaMemcpyHostToDevice));
                convert<<<rows * H / 256, 256, 0, Stream>>>({staging, FLOAT32}, dest + r * H, rows * H);
            }
        } else {
            require(weight.dataType == FLOAT16 || weight.dataType == BFLOAT16,
                    "use the default FP16/BF16 target projection");
            check(cudaMemcpy(dest, src, size_t(V) * H * sizeof(half), cudaMemcpyDefault));
            if (weight.dataType == BFLOAT16)
                convert<<<V * H / 256, 256, 0, Stream>>>({dest, BFLOAT16}, dest, V * H);
        }
        check(cudaStreamSynchronize(Stream));
    }
    void linear(const string &name, const half *input, half *out, int rows = N, int k = H, int n = H) {
        const auto key = name + ".weight";
        const auto &w = tensors.at(key);
        require(w.shape == std::vector<int>({n, k}), "invalid shape for " + name);
        if (w.packed) {
            require(rows <= 10, "too many packed projection rows");
            q4_sm75::DraftGemm(input, w.ptr, out, partials[peerTensor(key)], rows, n, k);
        } else mm(input, get(key, size_t(n) * k), out, rows, n, k);
    }
    // One grid for projections with the same input and shape. Keep each
    // matrix in its existing allocation and write directly into each output.
    void project(const half *input, int rows, int n,
                 std::initializer_list<std::pair<string, half *>> parts, int inner = H) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        q4_sm75::DraftGroup group{};
        require(parts.size() <= std::size(group.weight), "too many grouped projections");
        int count = 0;
        for (const auto &[name, out] : parts) {
            const auto &w = tensors.at(name + ".weight");
            require(w.shape == std::vector<int>({n, inner}) && w.dtype == "BF16" && w.packed == packBody &&
                    w.size == size_t(n) * inner * sizeof(half), "invalid grouped projection " + name);
            group.weight[count] = static_cast<const half *>(w.ptr);
            group.output[count++] = out;
        }
        if (packBody) {
            q4_sm75::DraftGroupGemm(input, group, partials[0], count, rows, n, inner);
            return;
        }
        if (q4_sm75::TryDraftGroup(input, group, count, rows, n, inner)) return;
#endif
        for (const auto &[name, out] : parts) linear(name, input, out, rows, inner, n);
    }
    void norm(const string &name, const half *input, half *out, int rows = N) {
        normRows<><<<rows, 256, 0, Stream>>>(input, get(name + ".weight", H), out);
    }
    void shortlist() {
        auto hist = take<int>(N * Tiles * 256);
        auto cut = take<int>(N * 2);
        auto counts = take<int2>(N * Tiles);
        const dim3 grid(Tiles, N);
        scoreHistogram<false><<<grid, 256, 0, Stream>>>(scores, hist, cut);
        scoreCut<false><<<N, 256, 0, Stream>>>(hist, cut);
        scoreHistogram<true><<<grid, 256, 0, Stream>>>(scores, hist, cut);
        scoreCut<true><<<N, 256, 0, Stream>>>(hist, cut);
        scoreCounts<<<grid, 256, 0, Stream>>>(scores, cut, counts);
        scoreOffsets<<<N, 128, 0, Stream>>>(counts);
        compactScores<<<grid, 256, 0, Stream>>>(scores, cut, counts, sorted);
        orderShortlist<<<N, 256, 0, Stream>>>(scores, sorted);
    }
    void gatherPeer(int layer) {
        gatherKv<<<History / 4, 128, 0, Stream>>>(params, layer, 1, peerIds + layer * History,
                                            historyKv + (4 * layer + 2) * History * 256);
    }
    void attention(const half *history, int layer, const half *x, const half *steer, half *ao);
    void bridge(int layer, const half *h, half *expected, half *u, half *write, half *steer);
    void tail(const half *h, const half *expected, const half *u, int width, int *tok, int *ix, float *pr);
};

DSpine2::DSpine2(const string &path, int device, Data &head, int peer) : impl(new Impl) {
    auto &m = *impl;
    m.device = device;
    m.ranks = peer >= 0 ? 2 : 1;
    m.peer = peer;
    Q4CudaSetDevice(device);
    if (peer >= 0) {
        bool direct = fastq4::enablePeer(peer);
        if (direct) {
            CudaDeviceScope guard({peer});
            direct = fastq4::enablePeer(device);
        }
        if (!direct) {
            check(cudaHostAlloc(&m.host, sizeof(Impl::Staging), cudaHostAllocPortable | cudaHostAllocMapped));
            check(cudaEventCreateWithFlags(&m.inputReady, cudaEventDisableTiming));
            CudaDeviceScope guard({peer});
            check(cudaEventCreateWithFlags(&m.scoresReady, cudaEventDisableTiming));
            std::fprintf(stderr, "[fastq4] DSpine2 TP2 transport=pinned host memory.\n");
        }
    }
    m.scratch.alloc(Impl::arenaSize);
    m.bindHead(head, peer >= 0);
    if (m.host && m.tpHead) {
        m.stagedHead = true;
        m.tpHead = false;
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (m.tpHead && q4_sm75::CanPackDraft()) {
        CudaDeviceScope guard({peer});
        const auto mode = DraftQuantMode();
        m.packHead = mode != "off" && q4_sm75::CanPackDraft();
        m.packBody = m.packHead && mode == "nvfp4";
    }
#endif
    m.load(path);
    m.used = 0;
    m.params = m.take<DraftParams>(1);
    const size_t table = m.packBody ? q4_sm75::DraftBytes(Core, H) / sizeof(half) : Core * H;
    m.coreHead = m.take(table);
    m.coreEmbed = m.take(table);
    m.historyIds = m.take<int>(5 * History);
    m.historyKv = m.take(5 * 4 * History * 256);
    m.sorted = m.take<int>(N * K);
    m.scores = m.take(N * V);
    check(cudaStreamSynchronize(Stream));
}
DSpine2::~DSpine2() = default;

void DSpine2::bindTarget(Data &embedding, const Data &localHead, const Data *peerHead) {
    auto &m = *impl;
    if (m.tpHead || m.stagedHead) {
        auto shard = [](const Data &head) {
            require(head.dims == std::vector<int>({V / 2, H}) && head.dataType == FLOAT16 &&
                        !head.IsRepacked && head.dataDevice == CUDA && head.cudaData,
                    "invalid TP head");
            return (const half *)head.cudaData;
        };
        require(peerHead != nullptr, "missing TP head shard");
        m.head.local = shard(localHead);
        m.head.remote = shard(*peerHead);
        if (!m.host) check(cudaEventCreateWithFlags(&m.inputReady, cudaEventDisableTiming));
        CudaDeviceScope guard({m.peer});
        if (!m.host) check(cudaEventCreateWithFlags(&m.scoresReady, cudaEventDisableTiming));
        if (m.stagedHead) {
            m.peerScratch = (half *)Q4CudaMalloc(sizeof(half) * N * (V / 2));
            require(m.peerScratch, "peer score allocation failed");
        }
        m.peerInput = (half *)Q4CudaMalloc(sizeof(half) * Rows);
        require(m.peerInput, "peer input allocation failed");
    }
    require(embedding.dims == std::vector<int>({V, H}), "unexpected target embedding");
    if (embedding.dataDevice != CUDA) {
        require(!embedding.lockInCPU, "GPU embedding required");
        embedding.ToDevice(CUDA, {m.device}, true);
    }
    require(embedding.dataType == FLOAT16 || embedding.dataType == BFLOAT16 || embedding.dataType == FLOAT32,
            "target embedding must be FP16, BF16 or FP32");
    m.embedding = view(embedding);
    // The draft reads up to 4 x 6 x 512 embeddings per step. Keep one
    // table on the less-loaded peer when TP uses host lookup and there is
    // enough headroom to keep at least 1.5 GiB available on each rank.
    if (m.peer >= 0 && !m.host && embedding.IsMappedCudaEmbedding() && !m.peerTable) {
        size_t localFree, peerFree, total;
        check(cudaMemGetInfo(&localFree, &total));
        Q4CudaSetDevice(m.peer);
        auto status = cudaMemGetInfo(&peerFree, &total);
        const size_t bytes = embedding.GetBytes();
        if (status == cudaSuccess && peerFree > bytes + (1536ull << 20) &&
            localFree > (1536ull << 20) && peerFree >= localFree &&
            Q4CudaTryMalloc(&m.peerTable, bytes) == FASTQ4_CUDA_TRY_MALLOC_SUCCESS) {
            status = cudaMemcpy(m.peerTable, embedding.cpuData, bytes, cudaMemcpyHostToDevice);
        }
        Q4CudaSetDevice(m.device);
        check(status);
    }
    if (m.peerTable) {
        m.embedding.p = m.peerTable;
        std::fprintf(stderr, "[fastq4] DSpine2 draft embedding on cuda:%d (%.2f MiB).\n",
                     m.peer, embedding.GetBytes() / 1048576.0);
    }
    if (m.packHead) {
        require(q4_sm75::PackDraft(m.head.local, m.shortHead[0], V / 2, H), "packing local shortlist");
        CudaDeviceScope guard({m.peer});
        require(q4_sm75::PackDraft(m.head.remote, m.shortHead[1], V / 2, H), "packing remote shortlist");
    }
    const auto *ids = m.get<int64_t>("bridge.core_ids", Core);
    if (m.packBody) {
        const auto mark = m.used;
        auto a = m.take(Core * H), b = m.take(Core * H);
        coreRows<true><<<Core, 256, 0, Stream>>>(ids, m.head, m.embedding, a, b);
        check(cudaStreamSynchronize(Stream));
        require(q4_sm75::PackDraft(a, m.coreHead, Core, H) &&
                q4_sm75::PackDraft(b, m.coreEmbed, H, Core), "packing bridge tables");
        m.used = mark;
    } else {
        auto table = m.head;
        table.selected = m.fetchRows(ids, Core);
        coreRows<false><<<Core, 256, 0, Stream>>>(ids, table, m.embedding, m.coreHead, m.coreEmbed);
    }
    std::fprintf(stderr, "[fastq4] DSpine2 draft projections=%s shortlist=%s rerank=FP16.\n",
                 m.packBody ? "NVFP4" : "FP16", m.packHead ? "NVFP4" : "FP16");
    check(cudaStreamSynchronize(Stream));
}

void DSpine2::Impl::attention(const half *history, int layer, const half *x, const half *steer, half *ao) {
    string l = "layers." + to_string(layer) + ".", p = l + "qsa_reader.";
    auto qIn = take(Rows), kvIn = take(Rows);
    steerInput<<<Rows / 256, 256, 0, Stream>>>(x, steer, qIn, kvIn);
    auto go = take(Rows);
    auto gdn = [&](const half *x, const half *qIn, half *go) {
        size_t offset = 0;
        auto reserve = [&](size_t n) {
            if (!tpHead) return take(n);
            const size_t start = offset;
            offset += n;
            require(offset <= (1 << 20), "GDN workspace exceeded");
            return peerScratch + start;
        };
        auto floats = [&](size_t n) { return reinterpret_cast<float *>(reserve(2 * n)); };
        const string g = l + "gdn_reader.";
        const bool update = layer > 2;
        const half *boundary = history + (layer == 4 ? 3 * H : 0);
        auto packed = reserve(20 * H);
        packHistory<<<10 * H / 256, 256, 0, Stream>>>(boundary, x, qIn, packed);
        x = packed + 13 * H;
        auto qAll = reserve(10 * H), qNorm = reserve(Rows), z = reserve(N * 4096);
        linear(g + "q_proj", packed, qAll, 10);
        linear(g + "in_proj_z", x, z, N, H, 4096);
        conv4<<<dim3(16, N), 128, 0, Stream>>>(qAll, H, get(g + "conv_q_weight", H * 4), qNorm, true);
        half *kvNorm = nullptr, *a = nullptr, *b = nullptr;
        float *logA = nullptr, *bias = nullptr;
        if (update) {
            auto kvAll = reserve(10 * 6144);
            kvNorm = reserve(N * 6144);
            a = reserve(N * 32);
            b = reserve(N * 32);
            logA = get<float>(g + "A_log", 32);
            bias = get<float>(g + "dt_bias", 32);
            linear(g + "kv_proj", packed + 10 * H, kvAll, 10, H, 6144);
            if (packBody)
                controlDown<<<dim3(32, N, 2), 128, 0, Stream>>>(x, get(g + "in_proj_a.weight", 32 * H), a,
                    get(g + "in_proj_b.weight", 32 * H), b);
            else {
                linear(g + "in_proj_a", x, a, N, H, 32);
                linear(g + "in_proj_b", x, b, N, H, 32);
            }
            auto w = get(g + "conv_kv_weight", 6144 * 4);
            conv4<<<dim3(16, N), 128, 0, Stream>>>(kvAll, 6144, w, kvNorm, true);
            conv4<<<dim3(32, N), 128, 0, Stream>>>(kvAll + H, 6144, w + H * 4, kvNorm + H, false);
        }
        auto y = floats(N * 4096);
        recurrence<<<dim3(32, 4), 32, 0, Stream>>>(params, layer == 4, ranks, qNorm, kvNorm, a, b, logA, bias, y);
        auto tmp = reserve(N * 4096);
        gatedNorm<<<N * 32, 128, 0, Stream>>>(y, get(g + "norm.weight", 128), z, tmp);
        linear(g + "out_proj", tmp, go, N, 4096, H);
    };
    auto idx = historyIds + layer * History;
    auto kv = historyKv + layer * 4 * History * 256;
    if (tpHead && layer >= 2) forkPeer([&] { gdn(x, qIn, go); });
    auto q = take(N * 8192), k = take(N * 512), v = take(N * 512);
    linear(p + "q_proj", qIn, q, N, H, 8192);
    project(kvIn, N, 512, {{p + "k_proj", k}, {p + "v_proj", v}});
    rope<<<dim3(16, N), 256, 0, Stream>>>(q, get(p + "q_norm.weight", 256), get(p + "q_scale", 4096), params);
    rope<<<dim3(2, N), 256, 0, Stream>>>(k, get(p + "k_norm.weight", 256), nullptr, params);
    constexpr int count = History;
    gatherKv<<<count / 4, 128, 0, Stream>>>(params, layer, 0, idx, kv);
    if (host) {
        copy(host->ids, idx, count * sizeof(int));
        forkPeer([&] {
            gatherKv<<<count / 4, 128, 0, Stream>>>(&host->request, layer, 1,
                reinterpret_cast<const int *>(host->ids), host->rows);
        });
        joinPeer();
        copy(kv + 2 * count * 256, host->rows, 2 * count * 256 * sizeof(half));
    } else if (!tpHead) gatherKv<<<count / 4, 128, 0, Stream>>>(params, layer, 1, idx, kv + 2 * count * 256);
    auto logits = take<float>(N * 16 * (count + N)), stats = take<float>(N * 32);
    if (tpHead && layer == 0) joinPeer();
    auto attn = take(N * 4096), adapter = take(N * 256), delta = take(Rows);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (Qwen4HasKernelImage<qsaScoreTile, 75>())
        qsaScoreTile<<<dim3((count + N + 63) / 64, N * 2), 128, 0, Stream>>>(q, kv, k, idx, logits);
    else
#endif
        qsaScore<<<dim3((count + N + 7) / 8, N * 16), 256, 0, Stream>>>(q, kv, k, idx, count, logits);
    auto scale = take<float>(N * 16);
    qsaWeights<<<N * 16, 256, 0, Stream>>>(get<float>(p + "sink_logits", 16), count, logits, stats, scale);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (packBody) {
        auto part = take<float>(N * 4096 * Slices);
        qsaValue<<<dim3(4, N * 2, Slices), 128, 0, Stream>>>(kv, logits, part);
        qsaOutput<<<N * 16, 256, 0, Stream>>>(q, part, v, logits, attn, scale);
    } else
#endif
        qsaOriginal<<<dim3(8, N * 4), 256, 0, Stream>>>(q, kv, v, logits, attn, scale);
    linear(p + "o_proj", attn, ao, N, 4096, H);
    linear(p + "o_adapt_down", ao, adapter, N, H, 256);
    activate(adapter, N * 256);
    linear(p + "o_adapt_up", adapter, delta, N, 256, H);
    add(ao, delta);
    if (layer < 2) return;
    if (!tpHead) gdn(x, qIn, go);
    const string c = l + "clsm_gate.";
    auto gate = take(Rows), latent = take(N * 128);
    if (packBody)
        controlDown<<<dim3(128, N), 128, 0, Stream>>>(x, get(c + "h_down.weight", 128 * H), latent);
    else linear(c + "h_down", x, latent, N, H, 128);
    clsmGate<<<N, 128, 0, Stream>>>(stats, get<float>(c + "s_down.weight", 128 * 32),
                                    get<float>(c + "s_down.bias", 128), latent);
    linear(c + "gate_up", latent, gate, N, 128, H);
    if (tpHead) joinPeer();
    clsmAdd<<<Rows / 256, 256, 0, Stream>>>(ao, go, gate, get<float>(c + "base_scale", H));
}

void DSpine2::Impl::bridge(int layer, const half *h, half *expected, half *u, half *write, half *steer) {
    const string b = "bridge.", suffix = "." + to_string(layer);
    // Staging the next layer's committed KV overlaps bridge projections.
    if (tpHead) forkPeer([&] { gatherPeer(layer + 1); });
    auto read = take(6 * H), g = take(6 * 384), d = take(6 * 384), up = take(6 * H);
    norm(b + "read_norms" + suffix, h, read, 6);
    project(read, 6, 384, {{b + "read_gate" + suffix, g}, {b + "read_down" + suffix, d}});
    activate(g, 6 * 384, d);
    linear(b + "read_up" + suffix, g, up, 6, 384, H);
    add(read, up, 6, scales.at(b + "read_res_scales")[layer]);

    auto router = take(6 * 1024), core = take(6 * Core), weights = take(6 * Core);
    auto dyn = take<float>(6 * Dyn);
    auto ids = take<int>(6 * Dyn);
    linear(b + "cluster_routers" + suffix, read, router, 6, H, 1024);
    route<<<6, 256, 0, Stream>>>(router, get<int>(b + "cluster_token_ids", 1024 * 256),
                                 get<bool>(b + "cluster_is_novel", 1024 * 256),
                                 get<bool>(b + "cluster_valid_mask", 1024 * 256), ids);
    if (tpHead) forkPeer([&] {
        auto idx = reinterpret_cast<int *>(peerScratch);
        stage<6 * H>(read, peerInput);
        stage<6 * Dyn>(ids, idx);
        dotRows<1><<<dim3(Dyn, 6), 128, 0, Stream>>>(peerInput, head, idx, dyn);
    });
    if (packBody) q4_sm75::DraftGemm(read, coreHead, core, partials[0], 6, Core, H);
    else mm(read, coreHead, core, 6, Core, H);
    if (tpHead) {
        dotRows<0><<<dim3(Dyn, 6), 128, 0, Stream>>>(read, head, ids, dyn);
        joinPeer();
    } else {
        auto *cached = fetchRows(ids, 6 * Dyn);
        dotRows<><<<dim3(Dyn, 6), 128, 0, Stream>>>(read, head, ids, dyn, cached);
    }
    float beta = 0.5f + 11.5f / (1.f + std::exp(-scales.at(b + "raw_inv_temp")[layer]));
    mixture<<<6, 256, 0, Stream>>>(core, dyn, beta, weights);
    // Compute the dynamic terms on the peer alongside the dense core.
    // Keep the eight partials separate to preserve FP32 summation order.
    const bool peerMix = tpHead && peerTable;
    auto parts = take<float>(8 * 6 * H);
    auto mix = [&](const int *idx, const float *prob) {
        dynamicParts<<<dim3(H / 32, 6), 256, 0, Stream>>>(embedding, idx, prob, parts);
    };
    if (peerMix) forkPeer([&] {
        auto idx = reinterpret_cast<int *>(peerScratch);
        auto prob = reinterpret_cast<float *>(idx + 6 * Dyn);
        // The previous peer dot product already staged this list.
        stage<6 * Dyn>(dyn, prob);
        mix(idx, prob);
    });
    else mix(ids, dyn);
    if (packBody) q4_sm75::DraftGemm(weights, coreEmbed, expected + H, partials[0], 6, H, Core);
    else mm(weights, coreEmbed, expected + H, 6, H, Core, false);

    auto en = take(Rows), hn = take(Rows);
    norm(b + "state_norms" + suffix, h, hn);
    auto q = take(N * 512), gq = take(N * 512), ctx = take(N * 512);
    project(hn, N, 512, {{b + "pfx_q", q}, {b + "gate_q", gq}, {b + "ctx_mods" + suffix, ctx}});
    if (peerMix) joinPeer();
    addDynamic<<<6 * H / 256, 256, 0, Stream>>>(parts, expected + H);
    norm(b + "emb_norms" + suffix, expected, en);
    auto k = take(N * 512), v = take(N * 512), adj = take(N * 512), ge = take(N * 512), lat = take(N * 512);
    project(en, N, 512, {{b + "pfx_k", k}, {b + "pfx_v", v}, {b + "adj_v", adj},
                         {b + "gate_e", ge}, {b + "steer_e_projs" + suffix, lat}});
    auto a = take(N * 512), mod = take(N * 512), st = take(N * 1024);
    causal<<<dim3(8, N), 64, 0, Stream>>>(q, k, v, a, 0);
    spineStep<<<N * 2, 256, 0, Stream>>>(
        u, mod, a, adj, gq, ge, get<float>(b + "gate_biases", 4 * 512) + layer * 512,
        layer ? get<float>(b + "rec_gate_biases", 3 * 512) + (layer - 1) * 512 : nullptr, ctx, lat, st);
    linear(b + "write_projs" + suffix, mod, write, N, 512, H);
    linear(b + "steer_out_projs" + suffix, st, steer, N, 1024, H);
    // Fold the learned steering scale into the query and KV deltas.
    float scale = scales.at(b + "steer_scales")[layer];
    add(steer, steer, N, scale - 1.f);
}

void DSpine2::Impl::tail(const half *h, const half *expected, const half *u, int width, int *tok, int *ix,
                         float *pr) {
    if (tpHead) {
        // Fork and rejoin the peer stream inside the same CUDA graph.
        // Only the input and the peer's FP16 logits cross the link.
        forkPeer([&] {
            stage<Rows>(h, peerInput);
            if (packHead) q4_sm75::DraftGemm(peerInput, shortHead[1], scores + V / 2, nullptr, N, V / 2, H, true);
            else mm(peerInput, head.remote, scores + V / 2, N, V / 2, H, true, V);
        });
        if (packHead) q4_sm75::DraftGemm(h, shortHead[0], scores, nullptr, N, V / 2, H, true);
        else mm(h, head.local, scores, N, V / 2, H, true, V);
        joinPeer();
    } else if (stagedHead) {
        copy(host->rows, h, Rows * sizeof(half));
        forkPeer([&] {
            copy(peerInput, host->rows, Rows * sizeof(half));
            mm(peerInput, head.remote, peerScratch, N, V / 2, H);
            copy(host->rows, peerScratch, size_t(N) * (V / 2) * sizeof(half));
        });
        mm(h, head.local, scores, N, V / 2, H, true, V);
        joinPeer();
        constexpr size_t pitch = (V / 2) * sizeof(half);
        check(cudaMemcpy2DAsync(scores + V / 2, 2 * pitch, host->rows, pitch, pitch, N, cudaMemcpyHostToDevice, Stream));
    } else {
        mm(h, head.local, scores, N, V, H);
    }
    shortlist();
    auto logits = take<float>(K);
    auto cat = take(3 * H), in = take(H + 512), innov = take(384), m = take(H), down = take(H);
    auto g = take(H), up = take(H), x = take(H), q = take(Rows), k = take(Rows), v = take(Rows), a = take(Rows);
    // Prefetch the peer rows for the whole shortlist in parallel with the
    // first correction. No peer rendezvous is needed between positions.
    const bool remoteTail = tpHead && !packBody;
    auto cached = tpHead ? take((packBody ? width : 1) * K * H) : nullptr;
    if (packBody) forkPeer([&] {
        auto idx = reinterpret_cast<int *>(peerScratch);
        stage<N * K>(sorted, idx);
        prefetchRows<<<width * K, H / 8, 0, Stream>>>(head.remote, idx, cached);
    });
    const string t = "tail_corrector.";
    for (int r = 0; r < width; ++r) {
        auto table = head;
        table.selected = fetchRows(tok + r, 1);
        tailInput<<<4, 256, 0, Stream>>>(tok + r, embedding, table, expected + r * H, u + r * 512, cat, in,
            get(t + "embed_norm.weight", H), get(t + "lm_norm.weight", H),
            get("bridge.innov_norm.weight", H), get("bridge.spine_norm.weight", 512));
        linear("bridge.innov_down", in, innov, 1, H + 512, 384);
        activate(innov, 384);
        linear("bridge.innov_up", innov, m, 1, 384, H);
        normRows<true><<<1, 256, 0, Stream>>>(h + r * H, get(t + "h_norm.weight", H), cat, m);
        if (packBody) {
            project(cat, 1, H, {{t + "gate_proj", g}, {t + "up_proj", up}}, 3 * H);
        } else {
            if (remoteTail) forkPeer([&] {
                stage<3 * H>(cat, peerInput);
                linear(t + "up_proj", peerInput, up, 1, 3 * H, H);
            });
            linear(t + "gate_proj", cat, g, 1, 3 * H, H);
            if (remoteTail) joinPeer();
            else linear(t + "up_proj", cat, up, 1, 3 * H, H);
        }
        activate(g, H, up);
        linear(t + "down_proj", g, down, 1);
        normRows<true><<<1, 256, 0, Stream>>>(down, get(t + "pfx_norm.weight", H), x, m);
        if (remoteTail) forkPeer([&] {
            stage<H>(x, peerInput);
            linear(t + "pfx_v", peerInput, v + r * H, 1);
            stage<K>(sorted + r * K, reinterpret_cast<int *>(peerScratch));
            prefetchRows<<<K, H / 8, 0, Stream>>>(head.remote, reinterpret_cast<int *>(peerScratch), cached);
        });
        if (packBody) project(x, 1, H, {{t + "pfx_q", q + r * H}, {t + "pfx_k", k + r * H},
                                        {t + "pfx_v", v + r * H}});
        else {
            linear(t + "pfx_q", x, q + r * H, 1);
            linear(t + "pfx_k", x, k + r * H, 1);
            if (remoteTail) joinPeer();
            else linear(t + "pfx_v", x, v + r * H, 1);
        }
        causal<<<16, 128, 0, Stream>>>(q, k, v, a, r);
        linear(t + "pfx_o", a + r * H, down, 1);
        add(m, down, 1);
        if (packBody && r == 0) joinPeer();
        const half *rows = stagedHead ? fetchRows(sorted + r * K, K) :
                           packBody ? cached + r * K * H : cached;
        dotRows<><<<K, 128, 0, Stream>>>(m, head, sorted + r * K, logits, rows);
        selectToken<<<1, 256, 0, Stream>>>(logits, sorted + r * K, params, r,
                                           tok + r + 1, ix + r * Top, pr + r * Top);
    }
}

void DSpine2::advance(DSpineState &s, const std::vector<Data> &features, int committed, int anchor, int width,
                      const GenerationConfig &config, std::vector<int> &tokens, std::vector<int> &ids,
                      std::vector<float> &probs) {
    auto &m = *impl;
    Q4CudaSetDevice(m.device);
    require(width >= 0 && width <= N, "invalid proposal width");
    require(features.size() == 8 && committed > 0 && s.cache[0] && s.cache[0]->size() >= 40,
            "missing committed target features");
    tokens.clear();
    ids.clear();
    probs.clear();
    if (s.boundary.dims.empty()) {
        s.boundary.dataType = FLOAT16;
        s.boundary.UpdateUnitSize();
        s.boundary.Resize({2, 3, H});
        s.boundary.ToDevice(CUDA, {m.device}, false);
        s.boundary.Allocate(0.f);
    }
    const size_t start = m.used;
    auto last = [&](int i, int count, half *dst) {
        auto &x = features[i];
        int n = x.Count(0) / H;
        const int end = std::min(committed, n);
        require(!x.dims.empty() && x.dims.back() == H && n >= end && end >= count,
                "invalid target feature " + to_string(i));
        View row = view(x);
        row.p = (const char *)row.p + (end - count) * H * x.unitSize;
        convert<<<count * H / 256, 256, 0, Stream>>>(row, dst, count * H);
    };
    auto boundary = m.take(6 * H);
    for (int i = 0; i < 2; ++i) {
        int n = std::min(3, committed);
        if (n < 3)
            copy(boundary + i * 3 * H, (half *)s.boundary.cudaData + (i * 3 + n) * H, (3 - n) * H * sizeof(half));
        last(4 + 2 * i, n, boundary + (i * 3 + 3 - n) * H);
    }
    copy(s.boundary.cudaData, boundary, 6 * H * sizeof(half));
    if (anchor < 0 || !width) {
        m.used = start;
        return;
    }
    require(anchor < V, "invalid anchor token");
    DraftParams args{};
    int len = args.len = s.cache[0]->at(39).first.dims.at(1);
    require(len > 0 && (s.cache[1] ? 2 : 1) == m.ranks, "invalid target cache");
    for (int layer = 0; layer < 5; ++layer) {
        if (len > History) {
            const auto &indices = s.indices[layer];
            require(indices.dataType == INT32 && indices.dataDevice == CUDA && indices.cudaData &&
                        indices.dims.size() == 2 && (indices.dims[0] == 1 || indices.dims[0] >= committed) &&
                        indices.dims[1] >= 3, "missing sparse QSA selection");
            const int row = indices.dims[0] == 1 ? 0 : committed - 1;
            args.stride[layer] = indices.dims[1];
            args.indices[layer] = (const int *)indices.cudaData + row * indices.dims[1];
        }
        for (int h = 0; h < 2; ++h) {
            const auto &pair = s.cache[m.ranks == 2 ? h : 0]->at(23 + 4 * layer);
            auto key = args.key[layer][h] = cacheView(pair.first);
            auto value = args.value[layer][h] = cacheView(pair.second);
            require(key.heads == 2 / m.ranks && value.heads == key.heads && pair.first.dims[1] >= len &&
                        pair.second.dims[1] >= len, "inconsistent QSA cache shards");
        }
    }
    for (int r = 0; r < m.ranks; ++r) {
        for (int i = 0; i < 2; ++i) {
            const Data &state = s.cache[r]->at(i ? 38 : 34).second;
            require(state.Count(0) == size_t(32 / m.ranks) * 128 * 128, "unexpected GDN state");
            args.state[i][r] = view(state);
        }
    }
    args.anchor = anchor;
    if (!config.IsSimpleGreedy()) {
        args.temperature = std::max(1.e-5f, config.temperature);
        for (int r = 0; r < width; ++r) args.draw[r] = std::generate_canonical<float, 24>(m.rng);
    }
    if (m.host) {
        m.forkPeer([&] {
            for (int i = 0; i < 2; ++i) {
                auto &state = args.state[i][1];
                size_t bytes = state.type == FLOAT32 ? 4 : state.type == FP8_E4M3 ? 1 : 2;
                copy(m.host->state[i], state.p, 16 * 128 * 128 * bytes);
                state.p = m.host->state[i];
            }
        });
        m.joinPeer();
    }
    copy(m.params, &args, sizeof(args));
    if (m.host) copy(&m.host->request, m.params, sizeof(args));
    auto taps = m.take(6 * H);
    for (int i = 0; i < 5; ++i) last(i == 4 ? 5 : i, 1, taps + i * H);
    last(7, 1, taps + 5 * H);
    auto tok = m.take<int>(N + 1), ix = m.take<int>(Top * N);
    auto pr = m.take<float>(Top * N);
    const int rows = std::max(width, m.graphWidth);
    auto run = [&] {
        // The injections depend only on committed target taps. On TP2
        // prepare all five on the second rank while initializing the slots.
        selectHistory<<<5, 256, 0, Stream>>>(m.params, m.historyIds);
        auto cx = m.take(5 * H);
        auto context = [&](const half *input, half *ctx) {
            m.linear("context_proj", input, ctx, 1, 6 * H, H);
            makeContext<<<dim3(H / 256, 5), 256, 0, Stream>>>(ctx, input, m.get<float>("layer_fusion_weights", 30));
            m.norm("context_norm", ctx + H, ctx + H, 5);
            for (int i = 0; i < 5; ++i)
                m.linear("layers." + to_string(i) + ".ctx_inject_proj", ctx + (i + 1) * H, cx + i * H, 1);
        };
        if (m.tpHead) m.forkPeer([&] {
            stage<6 * H>(taps, m.peerScratch);
            context(m.peerScratch, m.peerScratch + 6 * H);
            stage<5 * History>(m.historyIds, m.peerIds);
        });
        else context(taps, m.take(6 * H));
        auto aux = m.take(5 * H), latent = m.take(512), fused = m.take(H);
        NormWeights norms{};
        for (int i = 0; i < 5; ++i) norms.w[i] = m.get("aux_fusion.norms." + to_string(i) + ".weight", H);
        normRows<false, true><<<5, 256, 0, Stream>>>(taps, nullptr, aux, nullptr, norms);
        m.linear("aux_fusion.down", aux, latent, 1, 5 * H, 512);
        activate(latent, 512);
        m.linear("aux_fusion.up", latent, fused, 1, 512, H);
        add(fused, taps + 5 * H, 1);

        auto expected = m.take(Rows), h = m.take(Rows), eh = m.take(2 * H), slot = m.take(6 * 512);
        anchorInput<<<H / 256, 256, 0, Stream>>>(m.embedding, m.params, tok, expected);
        m.norm("mtp_slot0.enorm", expected, eh, 1);
        m.norm("mtp_slot0.hnorm", fused, eh + H, 1);
        m.linear("mtp_slot0.eh_proj", eh, h, 1, 2 * H, H);
        m.norm("slot_init.enorm", expected, eh, 1);
        m.norm("slot_init.hnorm", fused, eh + H, 1);
        m.linear("slot_init.down", eh, slot, 1, 2 * H, 6 * 512);
        activate(slot, 6 * 512);
        slotUp<<<dim3(H / 32, 6), 256, 0, Stream>>>(slot, m.get("slot_init.up", 6 * 512 * H), h + H);
        initSlots<<<N, 256, 0, Stream>>>(h, expected, m.get("mtp_slot0.gate", H),
                                         m.get("slot_init.slot_embed", 6 * H));

        auto hn = m.take(Rows), proj = m.take(N * 512);
        auto u = m.take(N * 512), steer = m.take(Rows), write = m.take(Rows), x = m.take(Rows), y = m.take(Rows);
        if (m.tpHead) {
            m.joinPeer();
            m.forkPeer([&] { m.gatherPeer(0); });
        }
        const auto mark = m.used;
        for (int layer = 0; layer < 5; ++layer) {
            string l = "layers." + to_string(layer) + ".";
            inject<<<N, 256, 0, Stream>>>(h, cx + layer * H, m.get(l + "ctx_inject_gate", H), layer ? write : nullptr,
                                          layer ? m.scales.at("bridge.write_scales")[layer - 1] : 0.f,
                                          m.get(l + "input_layernorm.weight", H), hn);
            auto sublayer = [&](const string &conv, bool attention) {
                m.linear(l + conv + ".kernel_projection", hn, proj, N, H, 512);
                auto base = m.get(l + conv + ".base_kernel", 4 * H);
                conv2<<<Rows / 256, 256, 0, Stream>>>(hn, proj, base, x, false);
                if (attention) {
                    m.attention(boundary, layer, x, layer ? steer : nullptr, y);
                } else {
                    auto g = m.take(N * 6144), up = m.take(N * 6144);
                    if (m.tpHead) m.forkPeer([&] {
                        stage<Rows>(x, m.peerInput);
                        m.linear(l + "mlp.up_proj", m.peerInput, up, N, H, 6144);
                    });
                    m.linear(l + "mlp.gate_proj", x, g, N, H, 6144);
                    if (m.tpHead) m.joinPeer();
                    else m.linear(l + "mlp.up_proj", x, up, N, H, 6144);
                    activate(g, N * 6144, up);
                    m.linear(l + "mlp.down_proj", g, y, N, 6144, H);
                }
                conv2<<<Rows / 256, 256, 0, Stream>>>(y, proj, base, h, true);
                m.used = mark;
            };
            sublayer("attn_conv", true);
            m.norm(l + "post_attention_layernorm", h, hn);
            sublayer("mlp_conv", false);
            if (layer < 4) m.bridge(layer, h, expected, u, write, steer);
            m.used = mark;
        }
        m.norm("norm", h, hn);
        m.tail(hn, expected, u, rows, tok, ix, pr);
    };
    const bool graph = GetBackendOptions().cudaGraph;
    if (graph && m.warmed && rows > m.graphWidth && GraphCaptureScope::Allowed()) {
        const size_t mark = m.used;
        void *captured = nullptr, *exec = nullptr;
        if (Q4CudaGraphBeginCapture()) {
            try {
                run();
            } catch (...) {
                Q4CudaGraphEndCapture(&captured);
                Q4CudaGraphDestroy(captured);
                throw;
            }
            if (Q4CudaGraphEndCapture(&captured) && Q4CudaGraphInstantiate(captured, &exec)) {
                Q4CudaGraphExecDestroy(m.exec);
                m.exec = exec;
                m.graphWidth = rows;
                std::fprintf(stderr, "[fastq4] DSpine2 draft graph ready: rows=%d cuda:%d.\n", rows, m.device);
            }
            Q4CudaGraphDestroy(captured);
        }
        m.used = mark;
    }
    if (graph && m.exec && rows <= m.graphWidth)
        require(Q4CudaGraphLaunch(m.exec), "draft graph launch failed");
    else {
        run();
        m.warmed = true;
    }
    tokens.resize(width);
    ids.resize(width * Top);
    probs.resize(width * Top);
    copy(tokens.data(), tok + 1, width * sizeof(int));
    copy(ids.data(), ix, ids.size() * sizeof(int));
    copy(probs.data(), pr, probs.size() * sizeof(float));
    check(cudaStreamSynchronize(Stream));
    for (int i = 0; i < width; ++i)
        require(tokens[i] >= 0 && tokens[i] < V && std::isfinite(probs[i * Top]) && probs[i * Top] > 0,
                "invalid proposal at row " + to_string(i));
    m.used = start;
}
} // namespace q4core
