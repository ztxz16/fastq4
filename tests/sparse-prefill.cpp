#include "models/qwen4_paged_cache.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>
#include <vector>

using namespace q4core;

template<class T>
static void upload(Data &tensor, const std::vector<T> &host) {
    tensor.dataDevice = CUDA;
    tensor.dataDeviceIds = {0};
    tensor.Allocate(false);
    assert(tensor.GetBytes() == host.size() * sizeof(T));
    assert(cudaMemcpy(tensor.cudaData, host.data(), tensor.GetBytes(), cudaMemcpyHostToDevice) == cudaSuccess);
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7 || prop.minor != 5) return 77;
    Q4CudaSetDevice(0);
    // Exercise the SM75 union planner with a partial CTA, independent K/V
    // page tables and an odd selection width. Only one group has duplicates.
    constexpr int rows = 131, width = 513, length = 719, dim = 256, heads = 8;
    constexpr int page = 32, pages = (length + page - 1) / page;
    std::mt19937 rng(991);
    std::normal_distribution<float> normal;
    std::vector<half> q(heads * rows * dim), k(pages * page * dim), v(k.size()), result(q.size());
    for (auto *data : {&q, &k, &v})
        for (auto &x : *data) x = __float2half(normal(rng));
    std::vector<int> kp(pages), vp(pages), ids(rows * width);
    for (int i = 0; i < pages; ++i) {
        kp[i] = pages - 1 - i;
        vp[i] = (i + 5) % pages;
    }
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < width; ++j)
            ids[r * width + j] = r == 3 || j >= width - r % 7 ? -1 : (147 * r + j) % length;
    ids[8 * width + 1] = ids[8 * width];
    PagedCacheManager keys, values;
    Data kt(INT32, {pages}), vt(INT32, {pages}), query(FLOAT16, {heads, rows, dim});
    Data indices(INT32, {rows, width}), output(FLOAT16);
    upload(kt, kp);
    upload(vt, vp);
    upload(query, q);
    upload(indices, ids);
    Data key(FLOAT16, {1, length, dim}, CUDA, kt.cudaData);
    Data value(FLOAT16, {1, length, dim}, CUDA, vt.cudaData);
    auto bind = [&](Data &view, PagedCacheManager &pool, const std::vector<half> &data) {
        pool.dataType = FLOAT16;
        pool.UpdateUnitSize();
        pool.Resize({pages, page, 1, dim});
        pool.maxPages = pages;
        pool.pageLen = page;
        upload(pool, data);
        view.isPagedKVCache = true;
        view.pageLen = page;
        view.pagedKVCacheData = &pool;
    };
    bind(key, keys, k);
    bind(value, values, v);
    output.dataDevice = CUDA;
    output.dataDeviceIds = {0};
    assert(Q4CudaQwen4SparsePrefill(query, key, value, indices, output, heads, 1.f / 16));
    assert(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    assert(cudaMemcpy(result.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess);

    auto offset = [](const std::vector<int> &map, int t) { return (map[t / page] * page + t % page) * dim; };
    for (int r : {0, 3, 8, 9, 127, rows - 1}) {
        const int *selected = ids.data() + r * width;
        for (int h = 0; h < heads; ++h) {
            const int base = (h * rows + r) * dim;
            float scores[width], maximum = -INFINITY, total = 0, reference[dim] = {};
            int n = 0;
            while (n < width && selected[n] >= 0) {
                const int pos = offset(kp, selected[n]);
                float dot = 0;
                for (int j = 0; j < dim; ++j) dot += float(q[base + j]) * float(k[pos + j]);
                scores[n] = float(__float2half(dot / 16));
                maximum = std::max(maximum, scores[n++]);
            }
            for (int i = 0; i < n; ++i) {
                const int pos = offset(vp, selected[i]);
                const float weight = std::exp(scores[i] - maximum);
                total += weight;
                for (int j = 0; j < dim; ++j) reference[j] += weight * float(v[pos + j]);
            }
            for (int j = 0; j < dim; ++j) {
                const float expected = n ? reference[j] / total : 0;
                assert(std::abs(float(result[base + j]) - expected) < 1.e-3f);
            }
        }
    }
}
