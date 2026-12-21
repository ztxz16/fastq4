#pragma once
#include <cstdint>
#include <cstddef>

namespace q4core { class Data; }

// Producer/consumer layout: row-major E4M3 values and one UE8M0 per K32.
// Four consecutive exponents form a word at [column / 128, row] with stride pitch.
// Quantize the rounded BF16 values with ceil(log2(max(abs(x)) / 448));
// clamp the stored biased exponent to [1, 254], including zero groups.
struct Q4Mxfp8Activation {
    uint8_t *values = nullptr, *scales = nullptr;
    int rows = 0, width = 0, pitch = 0;
    // Nonnegative for SM120 128x4 scale tiles. Slices share the parent scale base.
    int swizzledRowOffset = -1;
    bool Matches(int actualRows, int actualWidth) const {
        return values && scales && rows > 0 && rows == actualRows && width == actualWidth &&
               width > 0 && width % 128 == 0 && pitch == (rows + 3) / 4 * 4;
    }
};

// Each request writes at the parent matrix pitch. Only producers that enqueue
// all their packed rows contribute to the count. A BF16 fallback leaves it unchanged.
struct Q4Mxfp8PrefillOutput {
    Q4Mxfp8Activation slice{};
    int *completedRows = nullptr;

    static Q4Mxfp8PrefillOutput ForRows(Q4Mxfp8Activation matrix, int first, int count, int &completed) {
        if (!matrix.values || !matrix.scales || first < 0 || count <= 0 || first > matrix.rows - count) return {};
        matrix.values += std::size_t(first) * matrix.width;
        if (matrix.swizzledRowOffset >= 0) matrix.swizzledRowOffset += first;
        else matrix.scales += std::size_t(first) * 4;
        matrix.rows = count;
        return {matrix, &completed};
    }
    bool Accepts(int rows, int width) const {
        return completedRows && slice.rows == rows && slice.width == width;
    }
    void Complete() const { *completedRows += slice.rows; }
};

// Each CUDA backend opts in to the shared activation layout independently of
// its weight layout. prepareWeight runs on the final shard before capture.
struct Q4Mxfp8ProjectionBackend {
    void (*prepareWeight)(q4core::Data &weight);
    // Zero declines this weight/phase. A positive limit bounds the shared arena.
    int (*maxRows)(const q4core::Data &weight, bool verifying);
    // Called on the shard's device. False must leave the output untouched.
    bool (*project)(Q4Mxfp8Activation input, const q4core::Data &weight, void *output);

    // Prefill producers can outlive a single request and borrow a much larger
    // arena. A backend must admit its full matrix before any request packs rows.
    bool (*canPackPrefill)(const q4core::Data &weight, int rows) = nullptr;
    bool sm120ScaleTiles = false;
    bool packOnlineDsaDecode = true;
    int minPrefillNormRows = 2048;

    // A short-row projection may overlap independent work in adjacent PDL kernels.
    bool (*projectPdl)(Q4Mxfp8Activation, const q4core::Data &, void *) = nullptr;
    // Split-K=4 FP32 partial projection for narrow-N deep-K outputs (e.g. O-proj 4096x8192).
    bool (*projectSplitK4)(Q4Mxfp8Activation, const q4core::Data &, float *) = nullptr;

    Q4Mxfp8Activation Bind(const q4core::Data &weight, int rows, bool verifying,
                                int maxWidth, q4core::Data &storage) const;
    // Borrow existing storage only between the producer and its projection.
    Q4Mxfp8Activation Borrow(const q4core::Data &weight, int rows, const q4core::Data &scratch,
                                  bool prefill = false) const;
    bool TryProject(Q4Mxfp8Activation prepared, const q4core::Data &input,
                    const q4core::Data &weight, const q4core::Data &bias, q4core::Data &output) const;
    bool TryProject(Q4Mxfp8Activation prepared, const q4core::Data &input,
                    const q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, bool pdl) const;
};
// Null when no compiled consumer supports the current device. Producers keep
// their BF16 output so the existing Linear is always available.
const Q4Mxfp8ProjectionBackend *Q4CudaGetMxfp8ProjectionBackend();
