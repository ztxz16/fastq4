#include "devices/cuda/fp8-sm70.cuh"
#include "devices/cuda/fp4-unpack.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace q4core::qwen4 {
namespace {
constexpr int kHeadWidth = 2048;
#include "devices/cuda/models/qwen4-volta-head.cuh"

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::abort();
    }
}

template<int Bits>
__global__ void unpack(const uint8_t *data, const half *sc, uint4 *exact, uint4 *draft) {
    const int row = blockIdx.x;
    const int k = threadIdx.x * 8;
    const auto *tile = data + (row / 8) * kHeadTile * 2;
    const half *scales = sc + (row / 8) * kHeadGroups;
    const int group = HeadGroup(row, k), part = (k >> 3) & 1;
    const int idx = row * (kHeadWidth / 8) + threadIdx.x;
    exact[idx] = ReadHeadTile<Bits, false>(tile, scales, group, part);
    draft[idx] = ReadHeadTile<Bits, true>(tile, scales, group, part);
}

template<int Bits>
void test() {
    constexpr int tiles = 2, count = tiles * kHeadTile;
    std::vector<half> input(count), exact(count), draft(count);
    for (int i = 0; i < count; ++i) {
        // BF16-representable normals, subnormals and both signed zeros.
        unsigned value = (i*59u) % 16000;
        if (value >= 1024) value &= ~7u;
        if (i%113 == 0) value = 0;
        input[i] = __ushort_as_half(value | ((i & 1) << 15));
    }
    half *weights, *scales;
    float *norm;
    unsigned *bad;
    uint4 *restored, *predicted;
    constexpr size_t bytes = count * sizeof(half);
    check(cudaMalloc(&weights, bytes));
    check(cudaMalloc(&scales, count / 16 * sizeof(half)));
    check(cudaMalloc(&norm, tiles * 8 * sizeof(float)));
    check(cudaMalloc(&bad, sizeof(unsigned)));
    check(cudaMalloc(&restored, bytes));
    check(cudaMalloc(&predicted, bytes));
    auto valid = [&] {
        check(cudaMemcpy(weights, input.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemset(bad, 0, sizeof(unsigned)));
        PackVoltaHeadKernel<Bits, false><<<tiles,256>>>(weights, scales, norm, bad);
        unsigned flag;
        check(cudaMemcpy(&flag, bad, sizeof(flag), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(exact.data(), weights, bytes, cudaMemcpyDeviceToHost));
        assert(!std::memcmp(exact.data(), input.data(), bytes));
        return !flag;
    };
    assert(valid());
    PackVoltaHeadKernel<Bits, true><<<tiles,256>>>(weights, scales, norm, nullptr);
    unpack<Bits><<<tiles*8,256>>>(reinterpret_cast<const uint8_t *>(weights), scales, restored, predicted);
    check(cudaMemcpy(exact.data(), restored, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(draft.data(), predicted, bytes, cudaMemcpyDeviceToHost));
    assert(!std::memcmp(exact.data(), input.data(), bytes));

    constexpr float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int g = 0; g < count; g += 16) {
        float peak = 0;
        for (int j = 0; j < 16; ++j) peak = std::max(peak, std::fabs(float(input[g+j])));
        const float scale = float(half(std::max(peak / 6.f, 0x1p-24f)));
        for (int i = g; i < g+16; ++i) {
            const float x = std::fabs(float(input[i]));
            float expected;
            if constexpr (Bits == 4) {
                int best = 0;
                for (int q = 1; q < 8; ++q) {
                    const float a = std::fabs(x - e2m1[q]*scale);
                    const float b = std::fabs(x - e2m1[best]*scale);
                    if (a < b || (a == b && !(q & 1))) best = q;
                }
                expected = float(half(e2m1[best]*scale));
            } else {
                const float step = std::ldexp(1.f, std::max(-14, std::ilogb(std::max(x, 0x1p-14f))) - 3);
                expected = std::nearbyint(x / step) * step;
            }
            assert(float(draft[i]) == std::copysign(expected, float(input[i])));
        }
    }
    if constexpr (Bits == 8) {
        input.back() = half(2.f); // Exceeds E4M3 with this implicit scale.
    } else {
        input[count - 16] = half(1.f);
        input.back() = __ushort_as_half(0x1401); // Off the BF16 grid in the zero bin.
    }
    assert(!valid());
    if constexpr (Bits == 4) {
        std::fill(input.end() - 16, input.end(), half(65504.f));
        assert(!valid());
    }
    input.back() = __ushort_as_half(0x7e00);
    assert(!valid());
    check(cudaFree(weights)); check(cudaFree(scales)); check(cudaFree(norm));
    check(cudaFree(bad)); check(cudaFree(restored)); check(cudaFree(predicted));
}
}
}

int main() {
    using q4core::qwen4::VoltaDraftBits;
    assert(VoltaDraftBits(nullptr) == 4);
    assert(VoltaDraftBits("auto") == 4);
    assert(VoltaDraftBits("fp4") == 4);
    assert(VoltaDraftBits("fp8") == 8);
    assert(VoltaDraftBits("off") == 0);
    assert(VoltaDraftBits("nvfp4_head") == 0);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7 || prop.minor != 0)
        return 77;
    q4core::qwen4::test<8>();
    q4core::qwen4::test<4>();
    std::puts("Volta FP8/FP4 draft and exact FP16 vocabulary passed");
}
