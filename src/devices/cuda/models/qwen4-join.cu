#include <cuda_bf16.h>
__global__ void V41MoeJoinBFloat16Kernel(const float *routed, const float *shared,
                                        __nv_bfloat16 *output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        // Match BF16 branch outputs and the subsequent BF16 tensor addition.
        // Rounding only the FP32 combined sum would have different semantics.
        const float a = __bfloat162float(__float2bfloat16_rn(routed[i]));
        const float b = __bfloat162float(__float2bfloat16_rn(shared[i]));
        output[i] = __float2bfloat16_rn(a + b);
    }
}

extern "C" bool FastllmCudaDeepSeekV41MoeJoinBFloat16(
        const float *routed, const float *shared, void *output, int count) {
    if (!routed || !shared || !output || count <= 0 ||
        output == routed || output == shared) return false;
    V41MoeJoinBFloat16Kernel<<<(count + 255) / 256, 256>>>(
        routed, shared, static_cast<__nv_bfloat16 *>(output), count);
    return cudaPeekAtLastError() == cudaSuccess;
}

