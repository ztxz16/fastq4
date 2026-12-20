#include <cstdint>
#include "../../../weights/pack.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cmath>
#include <algorithm>

namespace fastq4::io {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<typename T>
struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

// A row of 32 FP4 values is four independent 32-bit words. Place the
// low nibbles in the low half, the high nibbles in the high half.
__device__ uint32_t transposeNibbles(uint32_t word) {
    uint32_t t = (word ^ (word >> 4)) & 0x00f000f0u;
    word ^= t ^ (t << 4);
    t = (word ^ (word >> 8)) & 0x0000ff00u;
    return word ^ t ^ (t << 8);
}

// Read an entire 32-row tile before overwriting it. Both the code plane and
// the scale plane have the same footprint before and after the permutation.
// No second device weight or per-expert allocation is needed.
template<bool validate>
__global__ void convert(Planar *items, unsigned *invalid) {
    extern __shared__ uint4 tile[];
    const auto w = items[blockIdx.y];
    int row = blockIdx.x * 32;
    if (row >= w.rows) return;
    const int pairs = w.cols / 32;
    const int n = 32 * pairs;
    auto *dst = reinterpret_cast<uint4 *>(w.base) + row * pairs;
    auto *scales = w.base + size_t(w.rows) * w.cols / 2;
    auto *pairScale = reinterpret_cast<uint16_t *>(scales) + row * pairs;
    auto *factors = reinterpret_cast<float *>(scales + size_t(w.rows) * w.cols / 16);
    float g = row < w.rows / 2 ? w.first : w.second;
    if constexpr (validate) {
        // Same finite-range test as the scalar checkpoint packer.
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            unsigned v = pairScale[i];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned b = (v >> (8 * j)) & 255;
                if (b >= 127) { atomicOr(invalid, 1u); return; }
                if (fabsf(g) * 448.f > 3.99f) {
                    float f = b < 8 ? b * (1.f / 512.f) : ldexpf(float(8 + (b & 7)), int(b >> 3) - 10);
                    if (f * fabsf(g) > 3.99f) { atomicOr(invalid, 1u); return; }
                }
            }
        }
        return;
    }
    auto *sharedScales = reinterpret_cast<uint16_t *>(tile + n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        tile[i] = dst[i];
        sharedScales[i] = pairScale[i];
    }
    __syncthreads();
    auto *codes = reinterpret_cast<unsigned *>(dst);
    auto *packedScales = reinterpret_cast<unsigned char *>(pairScale);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int c = i % 32, pair = i / 32;
        int src = c * pairs + pair;
        int sub = c / 8, r = c % 8;
        int k = pair * 128 + r * 16 + sub;
        uint4 v = tile[src];
        codes[k] = transposeNibbles(v.x);
        codes[k + 4] = transposeNibbles(v.y);
        codes[k + 8] = transposeNibbles(v.z);
        codes[k + 12] = transposeNibbles(v.w);
        int m = pair * 64 + r * 8 + sub;
        packedScales[m] = sharedScales[src] & 255;
        packedScales[m + 4] = sharedScales[src] >> 8;
    }
    if (!threadIdx.x) factors[blockIdx.x] = g;
}
}
bool packExperts(const std::vector<Planar> &all) {
    if (all.empty()) return true;
    int tiles = 0, cols = 0;
    for (const auto &w : all) {
        if (!w.base || w.rows <= 0 || w.cols <= 0 || w.rows % 64 || w.cols % 32 ||
            w.cols > 2560 || !std::isfinite(w.first) || !std::isfinite(w.second) ||
            std::max(std::abs(w.first), std::abs(w.second)) * 256.f > 65504.f) return false;
        tiles = std::max(tiles, w.rows / 32);
        cols = std::max(cols, w.cols);
    }
    if (all.size() > 65535) return false;
    Buffer<Planar> items(all.size());
    Buffer<unsigned> error(1);
    check(cudaMemset(error.p, 0, sizeof(unsigned)));
    check(cudaMemcpy(items.p, all.data(), all.size() * sizeof(Planar), cudaMemcpyHostToDevice));
    dim3 grid(tiles, unsigned(all.size()));
    convert<true><<<grid, 256>>>(items.p, error.p);
    check(cudaGetLastError());
    unsigned invalid = 0;
    check(cudaMemcpy(&invalid, error.p, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (invalid) return false;
    // Small scattered PCIe stores to mapped host RAM are expensive.
    // Pack a slab on the GPU, then transfer the entire slab back in one DMA.
    // All weights must pass validation before any of them are rewritten.
    if (std::none_of(all.begin(), all.end(), [](const Planar &w){return w.host;})) {
        convert<false><<<grid, 256, 18 * cols>>>(items.p, error.p);
        check(cudaGetLastError());
    } else {
        // Split the same 64 MiB staging budget across two independent
        // streams so a slab can return while the next one uploads. A slot
        // retains its host descriptors until its previous copy completes.
        constexpr size_t capacity = 32u << 20;
        Buffer<unsigned char> scratch(2 * capacity);
        struct Slot {
            cudaStream_t stream = nullptr;
            std::vector<Planar> group;
            Slot() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
            ~Slot() {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
            }
        } slots[2];
        // Reuse the validated device descriptor array. Consecutive groups
        // update non-overlapping slices, including mixed host/device plans.
        unsigned turn = 0;
        for (size_t i = 0; i < all.size();) {
            size_t begin = i;
            auto *base = all[i].host;
            if (!base) {
                while (i < all.size() && !all[i].host) ++i;
                convert<false><<<dim3(tiles, unsigned(i-begin)), 256, 18 * cols>>>(items.p + begin, error.p);
                check(cudaGetLastError());
                continue;
            }
            const int index = turn++ & 1;
            auto *staging = scratch.p + index * capacity;
            auto stream = slots[index].stream;
            auto &group = slots[index].group;
            check(cudaStreamSynchronize(stream));
            group.clear();
            size_t end = 0;
            while (i < all.size() && all[i].host) {
                auto w = all[i];
                size_t offset = uintptr_t(w.host) - uintptr_t(base);
                size_t size = size_t(w.rows)*w.cols/16*9 + w.rows/32*sizeof(float);
                if (offset != ((end + 255) & ~size_t(255)) || offset > capacity || size > capacity-offset) break;
                w.base = staging + offset;
                end = offset + size;
                group.push_back(w);
                ++i;
            }
            if (!end) {
                // An oversized single matrix can be converted in place.
                convert<false><<<tiles, 256, 18 * cols>>>(items.p + i, error.p);
                ++i;
                check(cudaGetLastError());
                continue;
            }
            check(cudaMemcpyAsync(staging, base, end, cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(items.p + begin, group.data(), group.size()*sizeof(Planar),
                                  cudaMemcpyHostToDevice, stream));
            convert<false><<<dim3(tiles, unsigned(group.size())), 256, 18 * cols, stream>>>(items.p + begin, error.p);
            check(cudaGetLastError());
            check(cudaMemcpyAsync(base, staging, end, cudaMemcpyDeviceToHost, stream));
        }
        for (auto &slot : slots) check(cudaStreamSynchronize(slot.stream));
    }
    check(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}
}
