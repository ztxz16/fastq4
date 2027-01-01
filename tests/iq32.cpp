#include "ggml-iq32.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Compare each production dot with scalar FP64 accumulation of the
// dequantized GGUF record and the same quantized activation. Include
// several input rows and non-contiguous output to exercise the MoE path.
extern float GGML_FP16_TO_FP32(ggml_half f);

static bool replay(ggml_type type, int n, std::mt19937 &rng) {
    constexpr int nx = 16, stride = nx + 4;
    const auto *pack = get_repack_info(type);
    const auto layout = pack ? pack->new_type : type;
    const size_t row = ggml_row_size(type, n);
    const auto decode = ggml_type_to_float(type);
    const bool q80 = type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q8_0;
    const auto dot = q80 ? GetMulMatFunction : GetIQ32Function;
    if (!decode || !dot(layout, 1)) return false;
    std::vector<uint8_t> weights(nx * row), packed(nx * row);
    for (auto &v : weights) v = rng();
    // Only the scale fields require finite, bounded values. Leave all
    // codebook indices, signs, local scales and IQ1_M offsets random.
    for (size_t i = 0; i < weights.size(); i += ggml_type_size(type)) {
        const uint16_t d = uint16_t(0x2000 + (rng() & 0x7ff));
        if (type == GGML_TYPE_IQ1_M) {
            auto &b = *reinterpret_cast<block_iq1_m *>(&weights[i]);
            for (int j = 0; j < 4; ++j)
                b.scales[2*j+1] = (b.scales[2*j+1] & 15) | (((d >> (4*j)) & 15) << 4);
        } else std::memcpy(&weights[i], &d, sizeof(d));
    }
    if (pack) pack->repack(nx, n, (const char *)weights.data(), (char *)packed.data(), false);
    else packed = weights;
    const int rows = type == GGML_TYPE_Q8_0 ? 8 : 4;
    std::vector<float> x(n * nx), y(n * rows), result(stride * rows, -1.f);
    for (int r = 0; r < nx; ++r) decode(weights.data()+r*row, x.data()+r*n, n);
    for (auto &v : y) v = float(int(rng()%255) - 127) * (1 + (rng()%11)) / 256.f;
    std::fill_n(y.data(), 32, 0.f);
    const auto activation = q80 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_1;
    const auto pitch = ggml_row_size(activation, n);
    std::vector<uint8_t> act(pitch * rows);
    iqk_quantize_row_q8_K(y.data(), act.data(), y.size(), activation, type);
    auto unpack = [&](const auto *a) {
        for (int i = 0; i < int(y.size()); ++i)
            y[i] = float(a[i/32].qs[i%32]) * GGML_FP16_TO_FP32(a[i/32].d);
    };
    if (q80) unpack(reinterpret_cast<const block_q8_0 *>(act.data()));
    else unpack(reinterpret_cast<const block_q8_1 *>(act.data()));
    for (int count = 1; count <= rows; ++count) {
        auto kernel = dot(layout, count);
        if (!kernel) return false;
        DataInfo info{result.data(), (const char *)act.data(), stride, pitch, 0, 1, nullptr, 0};
        kernel(n, packed.data(), row, info, nx);
        double error = 0, energy = 0;
        for (int r = 0; r < count; ++r) {
            for (int j = 0; j < nx; ++j) {
                double expected = 0;
                for (int i = 0; i < n; ++i) expected += double(x[j*n+i]) * y[r*n+i];
                const double diff = result[r*stride+j] - expected;
                energy += expected * expected;
                error += diff * diff;
            }
            if (result[r*stride+nx] != -1.f) return false;
        }
        double relative = std::sqrt(error / energy);
        if (!(relative < 2.e-6)) {
            std::fprintf(stderr, "%s rows=%d relative L2 %g\n", ggml_type_name(type), count, relative);
            return false;
        }
    }
    return true;
}

int main() {
    if (!GetIQ32Function(GGML_TYPE_IQ3_S, 1)) return 77;
    std::mt19937 rng(17);
    bool ok = true;
    for (auto type : {GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                      GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
                      GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0, GGML_TYPE_Q8_0}) {
        for (int n : {512, 2048, 4096, 4352}) {
            // IQ4_XS covers the last cached group and the direct scale fallback.
            if (n > 2048 && type != GGML_TYPE_IQ4_XS) continue;
            if (!replay(type, n, rng)) {
                std::fprintf(stderr, "IQ32 replay failed for %s K=%d\n", ggml_type_name(type), n);
                ok = false;
            }
        }
    }
    return ok ? 0 : 1;
}
