#include "fp8-scaled-sm120.cuh"
#include "native-lowbit-prefill.cuh"

namespace q4_native_prefill {
bool Fp8ScaledHalfSm120(const uint8_t *input, const uint8_t *weight, const float *xs, const float *ws,
                        half *output, int m, int n, int k, int device, int sms, cudaStream_t stream) {
    // Match ScaleOutput's FP32 multiply order before rounding to FP16.
    using Gemm = q4core::cuda_scaled_fp8::Config<128, 128, 128, cutlass::half_t, true>;
    return q4core::cuda_scaled_fp8::launch<Gemm, true>(
        input, weight, xs, ws, output, m, n, k, device, sms, nullptr, 0, stream);
}

bool Fp8ScaledLogitsSm120(const uint8_t *input, const uint8_t *weight, const float *xs, const float *ws,
                          float *logits, int m, int n, int k, int device, int sms, cudaStream_t stream) {
    // The verifier consumes FP32 logits rounded as an FP16 projection.
    using Gemm = q4core::cuda_scaled_fp8::Config<128, 128, 128, float, true, cutlass::half_t>;
    return q4core::cuda_scaled_fp8::launch<Gemm, true>(
        input, weight, xs, ws, logits, m, n, k, device, sms, nullptr, 0, stream);
}
} // namespace q4_native_prefill
