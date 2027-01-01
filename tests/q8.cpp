#include "../src/devices/cuda/gguf_mmq/gguf-moe-q8.h"
#include "../src/devices/cuda/gguf_mmq/gguf-moe-stream.cuh"
#include "../src/devices/cuda/moe/moe-q8-vector.h"
#include "../src/devices/cuda/moe/moe-gguf-resident.h"
#include "devices/cuda/moe_api.cuh"
#include "gguf.h"
#include "devices/cuda/moe-prefetch.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {
static_assert(q4_gguf_moe::SupportsVector(8, 8, 2048, 256));
static_assert(q4_gguf_moe::SupportsVector(8, 8, 2048, 512));
static_assert(!q4_gguf_moe::SupportsVector(9, 8, 2048, 512));
static_assert(!q4_gguf_moe::SupportsVector(1, 0, 2048, 256));
static_assert(!q4_gguf_moe::SupportsVector(1, 8, 2048, 128));

template<class T>
struct Buffer {
    T *ptr = nullptr;
    explicit Buffer(size_t count) { assert(cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess); }
    explicit Buffer(const std::vector<T> &v) : Buffer(v.size()) {
        assert(cudaMemcpy(ptr, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { assert(cudaFree(ptr) == cudaSuccess); }
    void read(std::vector<T> &v) {
        assert(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
        assert(cudaMemcpy(v.data(), ptr, v.size()*sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
    }
};

// Vary each D4 activation scale independently. All gate weights are
// 1/h and each 32-wide group of up weights has its own multiplier.
// The down projection averages the quantized SwiGLU values.
void streamedD4() {
    using namespace q4core;
    using namespace q4_gguf_mmq;
    constexpr int h = 2048, f = 512, k = 8;
    // 147 and 43 live rows cover all three tile sizes and both padded tails.
    constexpr int first = 147, padded = 160, n = first + 43, cap = padded + 48;
    std::vector<block_q2_K> gu(2*f*h/256);
    std::vector<block_q4_K> dw(h*f/256);
    for (int i = 0; i < int(gu.size()); ++i) {
        auto &b = gu[i];
        const int row = i / (h/256);
        b.d = b.dmin = 0x1000; // 1/2048
        std::memset(b.scales, row < f ? 0x12 : 0x12 + row/32 % 4, sizeof(b.scales));
        std::memset(b.qs, 0x55, sizeof(b.qs));
    }
    for (auto &b : dw) {
        b.d = b.dmin = 0x1800; // 1/512
        // The upper groups borrow high bits. Both 2 - 1 and 34 - 33 give 1.
        std::fill_n(b.scales, 4, 0x82);
        std::fill_n(b.scales + 4, 4, 0x81);
        std::fill_n(b.scales + 8, 4, 0x12);
        std::memset(b.qs, 0x11, sizeof(b.qs));
    }
    std::vector<int> route(cap, -1);
    std::vector<float> x(n*h), y(n*h);
    for (int i = 0; i < n; ++i) {
        route[i < first ? i : i + padded - first] = (n-1-i)*k + i%k;
        for (int j = 0; j < h; ++j) x[i*h+j] = (1+i%3)*(1+j/32%4)*(127.f/1024);
    }
    Buffer<block_q2_K> g(gu);
    Buffer<block_q4_K> d(dw);
    Buffer<const uint8_t *> weights(std::vector<const uint8_t *>{
        reinterpret_cast<uint8_t *>(g.ptr), reinterpret_cast<uint8_t *>(d.ptr),
        reinterpret_cast<uint8_t *>(g.ptr), reinterpret_cast<uint8_t *>(d.ptr)});
    Buffer<float> in(x), out(y.size()), scores(std::vector<float>(n*k, 1.f));
    Data input(FLOAT32, {n,h}, CUDA, in.ptr), output(FLOAT32, {n,h}, CUDA, out.ptr), gate;
    Buffer<int> counts(std::vector<int>{first, n-first}), offsets(std::vector<int>{0,padded,cap}), routes(route);
    std::vector<int> owners(cap/16, 1);
    std::fill_n(owners.begin(), padded/16, 0);
    Buffer<int> fallback(owners), compact(std::vector<int>{0, 1 << 16, 8});
    Buffer<uint8_t> work(StreamedMoeWorkspaceBytes(n,h,f,k,cap,false,true));
    StreamedMoeBatch b{};
    b.experts = 2; b.rows = cap; b.weights = weights.ptr;
    b.counts = counts.ptr; b.offsets = offsets.ptr; b.routes = routes.ptr;
    b.compactScratch = true;
    for (bool direct : {false, true}) {
        if (direct && Q4CudaRuntimeArch() != 75) continue;
        b.directD4 = direct;
        b.tileExperts = direct ? compact.ptr : fallback.ptr;
        b.tiles[0] = b.tiles[1] = b.tiles[2] = direct;
        for (auto phase : {StreamedMoePhase::Prepare, StreamedMoePhase::Compute, StreamedMoePhase::Finish})
            assert(RunStreamedMoe(phase,input,gate,output,work.ptr,cap,h,f,k,GGML_TYPE_Q2_K,GGML_TYPE_Q4_K,b,scores.ptr));
        out.read(y);
        for (int i = 0; i < n; ++i) {
            const float a = (1+i%3)*2.5f*(127.f/1024);
            const float v = a/(1.f+std::exp(-a))*a;
            float expected = 0;
            for (int u = 1; u <= 4; ++u) expected += float(half(u*v/127.f))*(127.f/4);
            for (int j = 0; j < h; ++j) assert(std::fabs(y[i*h+j]-expected) < 1e-5f);
        }
    }
}

// IQ4_XS verifier replay must respect the live count, scatter map and
// missing slots. Two adjacent missing routes cross a warp boundary.
template<int k>
void cachedIQ4() {
    using namespace q4core;
    constexpr int h = 2048, f = 512, routes = 64, n = routes/k;
    constexpr int plane = f*h/256;
    std::vector<block_iq4_xs> weights(3*plane);
    for (int i = 0; i < int(weights.size()); ++i) {
        auto &b = weights[i];
        b.d = i < 2*plane ? 0x1000 : 0x1800;
        b.scales_h = 0xaaaa;
        std::memset(b.scales_l, 0x11, sizeof(b.scales_l)); // scale 33-32
        std::memset(b.qs, 0x88, sizeof(b.qs));             // IQ4 code for +1
    }
    std::vector<float> x(n*h), y(routes*h);
    std::vector<int> ids(routes), order(routes);
    for (int i = 0; i < n; ++i) std::fill_n(x.data()+i*h, h, (i+1)*(127.f/1024));
    for (int i = 0; i < routes; ++i) order[i] = (i*13+1)%routes;
    ids[0] = ids[31] = ids[32] = ids[55] = -1;
    Buffer<block_iq4_xs> w(weights);
    Buffer<int> slots(ids), map(order), live(1);
    Buffer<float> in(x), act(routes*f), out(y.size()), scores(std::vector<float>(routes, 1.f));
    Data input(FLOAT32, {n,h}, CUDA, in.ptr), gate(FLOAT32, {routes,f}, CUDA, act.ptr), output;
    const size_t size = Q4CudaMoeGGUFCacheBatchWorkspaceBytes(h,f,n,k);
    Buffer<uint8_t> scratch(size);
    Q4CudaMoeGGUFCacheView v{reinterpret_cast<uint8_t *>(w.ptr), slots.ptr,
        3*plane*sizeof(block_iq4_xs), 2*plane*sizeof(block_iq4_xs),
        GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, h, f, scratch.ptr, size};
    v.routeCount = routes; v.routeMap = map.ptr; v.activeRouteCount = live.ptr;
    for (int count : {0, 1, 31, 32, 33, 61, routes}) {
        assert(cudaMemcpy(live.ptr, &count, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
        assert(cudaMemset(out.ptr, 0xff, y.size()*sizeof(float)) == cudaSuccess);
        assert(Q4CudaMoeGGUFCacheComputeStaged(input,gate,output,v,scores.ptr,k,out.ptr,{}));
        out.read(y);
        for (int i = 0; i < routes; ++i) {
            const float a = x[order[i]/k*h];
            const float expected = ids[i] < 0 ? 0.f : 127.f*float(half((a*a/(1.f+std::exp(-a)))/127.f));
            for (int j = 0; j < h; ++j) {
                const float got = y[order[i]*h+j];
                assert(i >= count ? std::isnan(got) : std::fabs(got-expected) < 1e-5f);
            }
        }
    }
}

void hostRows() {
    constexpr int width = 513, rows = 33, total = 80;
    std::vector<float> x(width * total), dst(x.size(), 1.0f), packed(rows * (width + 1));
    std::vector<int> ids(rows);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(i) * 0.125f;
    for (int i = 0; i < rows; ++i) ids[i] = 2 * i + 1;
    std::memcpy(packed.data() + rows * width, ids.data(), rows * sizeof(int));
    Buffer<float> source(x), staging(packed), result(dst);
    Q4CudaMoePackHostRows(staging.ptr, source.ptr, rows, width, cudaStreamPerThread);
    Q4CudaMoeAddHostRows(result.ptr, staging.ptr, rows, width);
    staging.read(packed);
    result.read(dst);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < width; ++j)
            assert(packed[i * width + j] == x[ids[i] * width + j]);
    for (int i = 0; i < total; ++i)
        for (int j = 0; j < width; ++j) {
            const int idx = i * width + j;
            assert(dst[idx] == ((i % 2 && i < rows * 2) ? 1.0f + x[idx] : 1.0f));
        }
}

struct Block {
    half scale;
    int8_t q[32];
};

struct Input {
    float scale[4];
    int8_t q[128];
};
static_assert(sizeof(Block) == 34 && sizeof(Input) == 144);

// Adding one empty expert puts the same routes below the IQ1_M MMQ
// threshold. Compare the two projections including a partial final tile.
void iq1Gate() {
    using namespace q4core;
    constexpr int rows = 65, dim = 256;
    std::vector<block_iq1_m> gu(2*dim);
    std::vector<Block> down(dim*dim/32);
    for (int i = 0; i < 2*dim; ++i) {
        auto &b = gu[i];
        for (int j = 0; j < 32; ++j) b.qs[j] = uint8_t(7*i + 37*j);
        for (int j = 0; j < 16; ++j) b.qh[j] = uint8_t(3*i + 23*j);
        // Base FP16 scale 0x2000, different sub-block scales.
        const uint16_t scales[] = {0x0a61, 0x0354, 0x0093, 0x2162};
        std::memcpy(b.scales, scales, sizeof(scales));
    }
    for (auto &b : down) {
        b.scale = half(1.f/dim);
        std::fill_n(b.q, 32, 1);
    }
    std::vector<int> ids(rows, 0);
    std::vector<half> x(rows*dim), ref(x.size()), y(x.size());
    for (int i = 0; i < int(x.size()); ++i) x[i] = half(((i*13)%127-63)/128.f);
    Buffer<block_iq1_m> g(gu);
    Buffer<Block> d(down);
    std::vector<const uint8_t *> table(10, nullptr);
    table[0] = reinterpret_cast<const uint8_t *>(g.ptr);
    table[1] = reinterpret_cast<const uint8_t *>(d.ptr);
    Buffer<const uint8_t *> weights(table);
    Buffer<int> indices(ids);
    Buffer<float> scores(std::vector<float>(rows, 1.f));
    Buffer<half> in(x), act(x.size()), out(x.size());
    Data input(FLOAT16, {rows,dim}, CUDA, in.ptr), gate(FLOAT16, {rows,dim}, CUDA, act.ptr);
    Data output(FLOAT16, {rows,dim}, CUDA, out.ptr);
    for (int experts : {5,4}) {
        size_t bytes = Q4CudaMoeGGUFGroupedWorkspaceBytes(GGML_TYPE_IQ1_M, GGML_TYPE_Q8_0,
            rows, dim, dim, experts, 1);
        assert(bytes);
        Buffer<uint8_t> scratch(bytes);
        assert(Q4CudaMoeGGUFGrouped(input, gate, output, weights.ptr, indices.ptr, scores.ptr,
            scratch.ptr, GGML_TYPE_IQ1_M, GGML_TYPE_Q8_0, dim, dim, experts, 1));
        out.read(experts == 5 ? ref : y);
    }
    double norm = 0, error = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double a = float(ref[i]), diff = a - float(y[i]);
        norm += a*a;
        error += diff*diff;
    }
    assert(norm > 0 && error <= 1e-6*norm);
}

// One expert spans a full tile and a partial tile. Deliberately permute
// the token and output indices so that row order cannot mask a gather bug.
void project(bool compact, int width) {
    constexpr int counts[] = {193, 0, 32, 33};
    constexpr int n = 4, cols = 256, rows = 129;
    std::vector<int> offsets{0}, tiles, routes, middle(n), meta(3), histogram(counts, counts+n);
    int route = 0;
    for (int e=0; e<n; ++e) {
        const int padded = (counts[e]+15)/16*16;
        for (int i=0; i<counts[e]; ++i) routes.push_back((route++*5+1) % (2*rows));
        routes.resize(offsets.back()+padded, -1);
        offsets.push_back(offsets.back()+padded);
        tiles.insert(tiles.end(), padded/16, e);
    }
    const int cap = offsets.back();
    if (compact) {
        tiles[0] = 0;
        tiles[1] = 8;
        middle[0] = 3 << 16;
        tiles.back() = 2 << 16;
        meta = {2,1,1};
    }
    const int pitch = compact ? rows : cap;
    std::vector<Input> x(pitch*2);
    std::vector<Block> w(width*8*n);
    for (int i=0; i<int(x.size()); ++i) {
        for (int j=0; j<4; ++j) x[i].scale[j] = (1+(i+j)%13)/1024.f;
        for (int j=0; j<128; ++j) x[i].q[j] = (i+3*j)%211-105;
    }
    for (int i=0; i<int(w.size()); ++i) {
        w[i].scale = half((i%11-5)/256.f);
        for (int j=0; j<32; ++j) w[i].q[j] = (3*i+j)%227-113;
    }
    Buffer<Block> weight(w);
    std::vector<const uint8_t*> table(2*n);
    for (int e=0; e<n; ++e)
        table[2*e+!compact] = reinterpret_cast<uint8_t *>(weight.ptr + e*width*8);
    Buffer<const uint8_t*> weights(table);
    Buffer<int> c(histogram), o(offsets), t(tiles), m(middle), b(meta), r(routes);
    Buffer<Input> input(x);
    // Only live destinations are written. Poison padding as well, since
    // the reference reads the entire device allocation back to the host.
    std::vector<float> y(compact ? cap*width/2 : cap*width);
    Buffer<float> output(y.size());
    assert(cudaMemset(output.ptr, 0xff, y.size()*sizeof(float)) == cudaSuccess);
    Buffer<uint8_t> valid(cap);
    assert(cudaMemset(valid.ptr, 0, cap) == cudaSuccess);
    q4_gguf_mmq::Q8Projection p{weights.ptr, input.ptr, output.ptr, c.ptr, o.ptr, t.ptr,
        !compact, cols, width, pitch, cap/16, compact ? r.ptr : nullptr, 2, m.ptr, b.ptr, n, 2*rows};
    if (!compact) { p.destinations = r.ptr; p.valid = valid.ptr; }
    q4_gguf_mmq::ProjectQ8(p, compact, cudaStreamPerThread);
    output.read(y);
    std::vector<uint8_t> seen(cap);
    valid.read(seen);
    for (int e=0; e<n; ++e) for (int i=offsets[e]; i<offsets[e]+counts[e]; ++i) {
        const int dst = compact ? i : routes[i];
        if (!compact) assert(seen[dst] == 1);
        for (int col=0; col<width; ++col) {
            float sum = 0;
            for (int g=0; g<8; ++g) {
                const auto &a = x[(g/4)*pitch + (compact ? routes[i]/2 : i)];
                const auto &v = w[(e*width+col)*8+g];
                int dot=0;
                for (int j=0; j<32; ++j) dot += a.q[g%4*32+j]*v.q[j];
                sum = std::fma(dot*float(v.scale), a.scale[g%4], sum);
            }
            const int index = dst*width+col;
            if (compact) {
                half h;
                std::memcpy(&h, reinterpret_cast<const char *>(y.data())+index*sizeof(h), sizeof(h));
                assert(float(h) == float(half(sum)));
            } else assert(y[index] == sum);
        }
    }
}

// Compare repeated routes in the verifier with the single-token path.
// IQ4_XS consumes Q8_1 activations, whereas Q4_K must retain FP32.
template<class G, class D>
void smallK(int gateType, int downType) {
    using namespace q4core;
    constexpr int h=2048, f=256, k=8, n=5;
    std::vector<G> gu(2*f*h/256);
    std::vector<D> dw(h);
    auto fill = [](auto &blocks) {
        unsigned seed=83;
        for (auto &b : blocks) {
            auto *p = reinterpret_cast<unsigned char *>(&b);
            for (size_t i=0; i<sizeof(b); ++i) {
                seed = 1664525u*seed + 1013904223u;
                p[i] = seed >> 24;
            }
            b.d = 0x0800;
        }
    };
    fill(gu);
    fill(dw);
    if constexpr (std::is_same_v<G,block_q2_K>) for (auto &b : gu) b.dmin = 0x0c00;
    if constexpr (std::is_same_v<D,block_q4_K>) for (auto &b : dw) b.dmin = 0x0c00;
    Buffer<G> g(gu);
    Buffer<D> d(dw);
    Data a(DATA_GGUF_FORMAT, gateType, {2*f,h}), b(DATA_GGUF_FORMAT, downType, {h,f});
    for (auto *w : {&a,&b}) {
        w->isFake = true;
        w->dataDevice = CUDA;
        w->dataDeviceIds = {0};
    }
    a.cudaData = g.ptr;
    b.cudaData = d.ptr;
    Data *weights[] = {nullptr,nullptr,&a,&b};
    std::vector<int> ids(n*k, 0);
    ids[1] = -1;
    ids[k+3] = 1;
    ids.back() = -1; // Odd route count exercises the unpaired tail.
    std::vector<float> x(n*h), shared(n*h), scores(n*k);
    for (int i=0; i<n*h; ++i) {
        x[i] = ((i*7)%97-48)/64.f;
        shared[i] = ((i*13)%23-11)/4096.f;
    }
    for (int i=0; i<n*k; ++i) scores[i] = (i%11+1)/48.f;
    Buffer<int> idx(ids);
    Buffer<float> in(x), sh(shared), sc(scores);
    Data input(FLOAT32,{n,h},CUDA,in.ptr), index(INT32,{n,k},CUDA,idx.ptr);
    Data score(FLOAT32,{n,k},CUDA,sc.ptr), add(FLOAT32,{n,h},CUDA,sh.ptr);
    Data gate, work, result;
    auto plain = [&](const Data &src, int offset, Data &out) {
        assert(Q4CudaMergeMOEGGUFResidentIndexed(src,gate,work,out,weights,4,
                                                  idx.ptr+offset*k,sc.ptr+offset*k,k));
    };
    std::vector<float> ref(n*h);
    Data row;
    for (int r=0; r<n; ++r) {
        Data one(FLOAT32,{1,h},CUDA,in.ptr+r*h);
        plain(one,r,row);
        assert(cudaStreamSynchronize(cudaStreamPerThread)==cudaSuccess);
        assert(cudaMemcpy(ref.data()+r*h,row.cudaData,h*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess);
    }
    if (downType == GGML_TYPE_IQ4_XS) {
        assert(TryGgufExpertsWithShared(input,index,score,add,result,work,weights,4,-1,true));
        assert(cudaStreamSynchronize(cudaStreamPerThread)==cudaSuccess);
        std::vector<half> y(n*h);
        assert(cudaMemcpy(y.data(),result.cudaData,y.size()*sizeof(half),cudaMemcpyDeviceToHost)==cudaSuccess);
        for (int i=0; i<n*h; ++i) assert(float(y[i]) == float(half(ref[i]+shared[i])));
    } else {
        plain(input,0,result);
        assert(cudaStreamSynchronize(cudaStreamPerThread)==cudaSuccess);
        std::vector<float> y(n*h);
        assert(cudaMemcpy(y.data(),result.cudaData,y.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(y==ref);
    }
    Q4CudaReleaseMoeGGUFResident(&a);
}

// Exercise masked routes and partial jobs in both resident and staged layouts.
void verify(int inner, bool staged) {
    constexpr int hidden=2048, rows=8, topk=8, routes=rows*topk;
    const int down=2*inner*hidden/32;
    std::vector<Block> w(3*inner*hidden/32);
    for (int i=0; i<int(w.size()); ++i) {
        const bool up = staged ? i/(hidden/32)%2 : i>=down/2;
        w[i].scale = half(i >= down ? 1.f/inner : up ? -1.f/hidden : 1.f/hidden);
        std::fill_n(w[i].q, 32, 1);
    }
    std::vector<float> x(rows*hidden), y(routes*hidden, -7.f), scores(routes, 1.f/topk);
    std::vector<int> ids(routes, 0), order(routes);
    for (int i=0; i<rows; ++i) std::fill_n(x.data()+i*hidden, hidden, (i+1)/8.f);
    for (int i=0; i<routes; ++i) order[i] = staged ? routes-1-i : i;
    Buffer<Block> weight(w);
    // Cover all job sizes with a shared reference weight. The last expert
    // also spans both warps. Staged routes all refer to the same cache slot.
    constexpr int experts = 6;
    std::vector<const uint8_t *> records(2*experts);
    for (int e=0; e<experts; ++e) {
        records[2*e] = reinterpret_cast<uint8_t *>(weight.ptr);
        records[2*e+1] = reinterpret_cast<uint8_t *>(weight.ptr+down);
    }
    if (!staged) {
        auto first = ids.begin()+1;
        for (int e=0; e<experts-1; ++e) first = std::fill_n(first, e+1, e);
        std::fill(first, ids.end(), experts-1);
    }
    ids[0] = ids[31] = ids[34] = -1;
    Buffer<const uint8_t*> table(records);
    Buffer<int> slots(ids), map(order), live(std::vector<int>{routes-2});
    Buffer<float> in(x), gate(routes*inner), out(y), s(scores);
    const size_t size = q4_gguf_moe::VectorScratch(rows, topk, hidden);
    Buffer<uint8_t> scratch(size);
    Q4CudaMoeGGUFCacheView v{};
    v.records = reinterpret_cast<uint8_t *>(weight.ptr);
    v.downOffset = down*sizeof(Block);
    v.activeRouteCount = live.ptr;
    v.routeMap = map.ptr;
    v.routeCount = routes;
    v.numaGateType = v.numaDownType = GGML_TYPE_Q8_0;
    v.preserveMissing = true;
    q4_gguf_moe::VectorBatch batch{in.ptr, gate.ptr, staged ? nullptr : out.ptr, staged ? out.ptr : nullptr,
        slots.ptr, s.ptr, rows, topk, hidden, inner, scratch.ptr, size, table.ptr, experts};
    batch.rows++;
    assert(!q4_gguf_moe::VectorProject(batch, staged ? &v : nullptr));
    batch.rows--;
    assert(q4_gguf_moe::VectorProject(batch, staged ? &v : nullptr));
    out.read(y);
    std::vector<float> expected(staged ? routes : rows);
    for (int i=0; i<routes; ++i) {
        const int r = order[i], row = r/topk;
        const float a = x[row*hidden], val = -a*a/(1.f+std::exp(-a));
        if (staged) expected[r] = i >= routes-2 || ids[i] < 0 ? -7.f : val;
        else if (ids[i] >= 0) expected[row] += val/topk;
    }
    for (int i=0; i<int(expected.size())*hidden; ++i)
        assert(std::fabs(y[i]-expected[i/hidden]) < 2e-6f);
}
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count || !q4_gguf_mmq::HasQ8Mma()) return 77;
    streamedD4();
    if (Q4CudaRuntimeArch() == 75) {
        cachedIQ4<4>();
        cachedIQ4<8>();
    }
    hostRows();
    iq1Gate();
    smallK<block_q2_K,block_iq4_xs>(GGML_TYPE_Q2_K,GGML_TYPE_IQ4_XS);
    smallK<block_q3_K,block_iq4_xs>(GGML_TYPE_Q3_K,GGML_TYPE_IQ4_XS);
    smallK<block_q2_K,block_q4_K>(GGML_TYPE_Q2_K,GGML_TYPE_Q4_K);
    smallK<block_q3_K,block_q4_K>(GGML_TYPE_Q3_K,GGML_TYPE_Q4_K);
    project(false, 64);
    project(true, 64);
    project(true, 256);
    for (bool staged : {false,true}) {
        for (int width : {256, 512}) verify(width, staged);
    }
    puts("Q8_0 resident and streamed projections passed");
}
