#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "json11.hpp"
#include "models/qwen4_prefill_capture.h"
#include "qwen4-device.cuh"
#include "qwen4-prefill-l2.cuh"
namespace {
    template <typename T, int THREADS>
    __global__ void Qwen4GroupedRMSNormKernel(
            const T *input, const float *weight, T *output,
            int rows, int groups, int groupChannels, float eps) {
        const int item = blockIdx.x;
        if (item >= rows * groups) {
            return;
        }
        const int group = item % groups;
        const int row = item / groups;
        const int channels = groups * groupChannels;
        const uint64_t base = (uint64_t)row * channels +
                              (uint64_t)group * groupChannels;

        const T *groupInput = input + base;
        T *groupOutput = output + base;
        const float *groupWeight = weight +
                                   (uint64_t)group * groupChannels;

        // Match the vector mapping used by Q4CudaRMSNorm.  Besides being
        // faster than scalar loads, keeping the same reduction tree preserves
        // the legacy path's floating-point result when the per-stream width is
        // vector aligned (as it is for Qwen4-Exp).
        float sum = 0.0f;
        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float4 *packedInput =
                    reinterpret_cast<const float4 *>(groupInput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float4 value = packedInput[index];
                    sum += value.x * value.x + value.y * value.y +
                           value.z * value.z + value.w * value.w;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value = groupInput[channel];
                    sum += value * value;
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const half2 *packedInput =
                    reinterpret_cast<const half2 *>(groupInput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float2 value = __half22float2(packedInput[index]);
                    sum += value.x * value.x + value.y * value.y;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value = __half2float(groupInput[channel]);
                    sum += value * value;
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const __nv_bfloat162 *packedInput =
                    reinterpret_cast<const __nv_bfloat162 *>(groupInput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const __nv_bfloat162 value = packedInput[index];
                    const float low = __bfloat162float(value.x);
                    const float high = __bfloat162float(value.y);
                    sum += low * low + high * high;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value =
                        __bfloat162float(groupInput[channel]);
                    sum += value * value;
                }
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        __shared__ float warpSums[THREADS / 32];
        __shared__ float scale;
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            warpSums[warp] = sum;
        }
        __syncthreads();
        if (warp == 0) {
            float total = lane < THREADS / 32 ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffff, total, offset);
            }
            if (lane == 0) {
                scale = rsqrtf(total / groupChannels + eps);
            }
        }
        __syncthreads();

        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float4 *packedInput =
                    reinterpret_cast<const float4 *>(groupInput);
                float4 *packedOutput =
                    reinterpret_cast<float4 *>(groupOutput);
                const float4 *packedWeight =
                    reinterpret_cast<const float4 *>(groupWeight);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float4 value = packedInput[index];
                    const float4 currentWeight = packedWeight[index];
                    packedOutput[index] = {
                        value.x * scale * currentWeight.x,
                        value.y * scale * currentWeight.y,
                        value.z * scale * currentWeight.z,
                        value.w * scale * currentWeight.w};
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupOutput[channel] = groupInput[channel] * scale *
                                           groupWeight[channel];
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const half2 *packedInput =
                    reinterpret_cast<const half2 *>(groupInput);
                half2 *packedOutput = reinterpret_cast<half2 *>(groupOutput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float2 value = __half22float2(packedInput[index]);
                    packedOutput[index] = __floats2half2_rn(
                        value.x * scale * groupWeight[index * 2],
                        value.y * scale * groupWeight[index * 2 + 1]);
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupOutput[channel] = __float2half_rn(
                        __half2float(groupInput[channel]) * scale *
                        groupWeight[channel]);
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const __nv_bfloat162 *packedInput =
                    reinterpret_cast<const __nv_bfloat162 *>(groupInput);
                __nv_bfloat162 *packedOutput =
                    reinterpret_cast<__nv_bfloat162 *>(groupOutput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const __nv_bfloat162 value = packedInput[index];
                    __nv_bfloat162 result;
                    result.x = __float2bfloat16_rn(
                        __bfloat162float(value.x) * scale *
                        groupWeight[index * 2]);
                    result.y = __float2bfloat16_rn(
                        __bfloat162float(value.y) * scale *
                        groupWeight[index * 2 + 1]);
                    packedOutput[index] = result;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupOutput[channel] = __float2bfloat16_rn(
                        __bfloat162float(groupInput[channel]) * scale *
                        groupWeight[channel]);
                }
            }
        }
    }

    template <typename T, typename LogitT>
    __global__ void Qwen4HyperMixKernel(
            const T *normalized, const LogitT *mixLogits, T *output,
            uint64_t count, int groups, int outputChannels) {
        const uint64_t outputIndex = (uint64_t)blockIdx.x * blockDim.x +
                                     threadIdx.x;
        if (outputIndex >= count) {
            return;
        }
        const uint64_t row = outputIndex / outputChannels;
        const int channel = (int)(outputIndex % outputChannels);
        const uint64_t inputBase = row * groups * outputChannels;
        float sum = 0.0f;
        for (int group = 0; group < groups; group++) {
            const uint64_t inputIndex = inputBase +
                (uint64_t)group * outputChannels + channel;
            const float nativeGate = Qwen4CudaSigmoidRounded<LogitT>(
                mixLogits[inputIndex]);
            const float gate = Qwen4CudaRound<T>(nativeGate);
            const float product = Qwen4CudaRound<T>(
                Qwen4CudaToFloat(normalized[inputIndex]) * gate);
            sum = group == 0 ? product : Qwen4CudaRound<T>(sum + product);
        }
        output[outputIndex] = Qwen4CudaFromFloat<T>(
            Qwen4CudaRound<T>(sum / groups));
    }

    __global__ void Qwen4HyperMixFourGroupFloatKernel(
            const float *normalized, const float *mixLogits, float *output,
            uint64_t count, int outputChannels) {
        constexpr int groups = 4;
        const int group = threadIdx.x & (groups - 1);
        const int itemInBlock = threadIdx.x / groups;
        const int itemsPerBlock = blockDim.x / groups;
        const uint64_t outputIndex =
            (uint64_t)blockIdx.x * itemsPerBlock + itemInBlock;
        float inputValue = 0.0f;
        float gate = 0.0f;
        if (outputIndex < count) {
            const uint64_t row = outputIndex / outputChannels;
            const int channel = (int)(outputIndex % outputChannels);
            const uint64_t inputIndex =
                row * groups * outputChannels +
                (uint64_t)group * outputChannels + channel;
            inputValue = normalized[inputIndex];
            gate = Qwen4CudaSigmoidRounded<float>(mixLogits[inputIndex]);
        }

        // Evaluate the expensive sigmoid for all four groups in parallel.
        // The first lane performs the products and additions in the original
        // expression order, allowing the compiler to retain the reference
        // kernel's multiply-add contraction instead of introducing a new
        // float rounding boundary before the shuffle.
        const unsigned int mask = __activemask();
        const float input0 = __shfl_sync(mask, inputValue, 0, groups);
        const float input1 = __shfl_sync(mask, inputValue, 1, groups);
        const float input2 = __shfl_sync(mask, inputValue, 2, groups);
        const float input3 = __shfl_sync(mask, inputValue, 3, groups);
        const float gate0 = __shfl_sync(mask, gate, 0, groups);
        const float gate1 = __shfl_sync(mask, gate, 1, groups);
        const float gate2 = __shfl_sync(mask, gate, 2, groups);
        const float gate3 = __shfl_sync(mask, gate, 3, groups);
        if (group == 0 && outputIndex < count) {
            // The generic float kernel contracts groups 1..3 into the
            // running sum. Spell that sequence explicitly so nvcc cannot
            // swap which group's product receives the standalone round.
            float sum = __fmul_rn(input0, gate0);
            sum = __fmaf_rn(input1, gate1, sum);
            sum = __fmaf_rn(input2, gate2, sum);
            sum = __fmaf_rn(input3, gate3, sum);
            output[outputIndex] = sum / groups;
        }
    }

    template <typename Out>
    __device__ __forceinline__ Out Qwen4StoreMixed(float value) {
        if constexpr (std::is_same_v<Out, half>) return __float2half_rz(value);
        else return value;
    }

    template <typename LogitT, typename Out>
    __global__ void Qwen4HyperMixPromotedFloatKernel(
            const float *normalized, const LogitT *mixLogits, Out *output,
            uint64_t count, int groups, int outputChannels) {
        const uint64_t outputIndex = (uint64_t)blockIdx.x * blockDim.x +
                                     threadIdx.x;
        if (outputIndex >= count) {
            return;
        }
        const uint64_t row = outputIndex / outputChannels;
        const int channel = (int)(outputIndex % outputChannels);
        const uint64_t inputBase = row * groups * outputChannels;
        float sum = 0.0f;
        for (int group = 0; group < groups; group++) {
            const uint64_t inputIndex = inputBase +
                (uint64_t)group * outputChannels + channel;
            const float gate = Qwen4CudaSigmoidRounded<float>(
                Qwen4CudaToFloat(mixLogits[inputIndex]));
            const float product = normalized[inputIndex] * gate;
            sum = group == 0 ? product : sum + product;
        }
        output[outputIndex] = Qwen4StoreMixed<Out>(sum / groups);
    }

    template <typename LogitT, typename Out>
    __global__ void Qwen4HyperMixFourGroupPromotedFloatKernel(
            const float *normalized, const LogitT *mixLogits, Out *output,
            uint64_t count, int outputChannels) {
        constexpr int groups = 4;
        const int group = threadIdx.x & (groups - 1);
        const int itemInBlock = threadIdx.x / groups;
        const int itemsPerBlock = blockDim.x / groups;
        const uint64_t outputIndex =
            (uint64_t)blockIdx.x * itemsPerBlock + itemInBlock;
        float inputValue = 0.0f;
        float gate = 0.0f;
        if (outputIndex < count) {
            const uint64_t row = outputIndex / outputChannels;
            const int channel = (int)(outputIndex % outputChannels);
            const uint64_t inputIndex =
                row * groups * outputChannels +
                (uint64_t)group * outputChannels + channel;
            inputValue = normalized[inputIndex];
            gate = Qwen4CudaSigmoidRounded<float>(
                Qwen4CudaToFloat(mixLogits[inputIndex]));
        }
        const unsigned int mask = __activemask();
        const float input0 = __shfl_sync(mask, inputValue, 0, groups);
        const float input1 = __shfl_sync(mask, inputValue, 1, groups);
        const float input2 = __shfl_sync(mask, inputValue, 2, groups);
        const float input3 = __shfl_sync(mask, inputValue, 3, groups);
        const float gate0 = __shfl_sync(mask, gate, 0, groups);
        const float gate1 = __shfl_sync(mask, gate, 1, groups);
        const float gate2 = __shfl_sync(mask, gate, 2, groups);
        const float gate3 = __shfl_sync(mask, gate, 3, groups);
        if (group == 0 && outputIndex < count) {
            float sum = __fmul_rn(input0, gate0);
            sum = __fmaf_rn(input1, gate1, sum);
            sum = __fmaf_rn(input2, gate2, sum);
            sum = __fmaf_rn(input3, gate3, sum);
            output[outputIndex] = Qwen4StoreMixed<Out>(sum / groups);
        }
    }

    // FastTwoSum retains the low part of 1 + exp(-x). Correct the
    // approximate reciprocal using both parts before rounding to float.
    __device__ __forceinline__ float Qwen4FastGate(float x) {
        const float e = expf(-x), d = __fadd_rn(1.f, e);
        const float low = e >= 1.f ? __fsub_rn(1.f, __fsub_rn(d, e))
                                  : __fsub_rn(e, __fsub_rn(d, 1.f));
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
        const float error = __fmaf_rn(-y, low, __fmaf_rn(-y, d, 1.f));
        return __fmaf_rn(y, error, y);
    }

    __global__ void Qwen4InitPromotedSigmoid(float *table, unsigned *mismatch) {
        const unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
        const float x = __half2float(__ushort_as_half(bits)), reference = Qwen4CudaSigmoidRounded<float>(x);
        table[bits] = reference;
        if (fabsf(x) <= 16.f && __float_as_uint(Qwen4FastGate(x)) != __float_as_uint(reference))
            atomicOr(mismatch, 1U);
    }

    const float *Qwen4PromotedSigmoidTable(bool *exactFastGate = nullptr) {
        struct Entry { float *table; bool exact; };
        static std::mutex mutex;
        static std::map<int, Entry> tables;
        std::lock_guard<std::mutex> lock(mutex);
        const int device = Q4CudaGetDevice();
        if (exactFastGate) *exactFastGate = false;
        const auto it = tables.find(device);
        if (it != tables.end()) {
            if (exactFastGate) *exactFastGate = it->second.exact;
            return it->second.table;
        }
        // On first use the caller can be inside an externally captured graph.
        if (Q4CudaGraphIsCapturing()) return nullptr;
        // A device without room for the lookup can use the arithmetic
        // kernel. Remember that choice so sealed inference never retries.
        auto unavailable = [&]() -> const float * {
            tables.emplace(device, Entry{nullptr, false});
            return nullptr;
        };
        float *table = nullptr;
        if ((cudaMalloc)((void **)&table, 65536 * sizeof(float) + sizeof(unsigned)) != cudaSuccess) {
            cudaGetLastError();
            return unavailable();
        }
        unsigned *mismatch = reinterpret_cast<unsigned *>(table + 65536), hostMismatch = 1;
        const auto stream = cudaStreamPerThread;
        auto status = cudaMemsetAsync(mismatch, 0, sizeof(unsigned), stream);
        if (status == cudaSuccess) {
            Qwen4InitPromotedSigmoid<<<256, 256, 0, stream>>>(table, mismatch);
            status = cudaGetLastError();
        }
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(&hostMismatch, mismatch, sizeof(unsigned), cudaMemcpyDeviceToHost, stream);
        if (status != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaFree(table);
            return unavailable();
        }
        tables.emplace(device, Entry{table, hostMismatch == 0});
        if (exactFastGate) *exactFastGate = hostMismatch == 0;
        return table;
    }

    enum class Qwen4Gate { Table, Arithmetic, Promoted };

    template<Qwen4Gate Mode>
    __device__ __forceinline__ float Qwen4GateValue(const float *table, unsigned short bits) {
        if constexpr (Mode == Qwen4Gate::Promoted)
            return Qwen4CudaSigmoidRounded<float>(__half2float(__ushort_as_half(bits)));
        if constexpr (Mode == Qwen4Gate::Arithmetic) {
            const float x = __half2float(__ushort_as_half(bits));
            if (fabsf(x) <= 16.f) return Qwen4FastGate(x);
        }
        return __ldg(table + bits);
    }

    template <typename Out>
    __global__ void Qwen4HyperMixTable(const float *normalized, const half *mixLogits,
                                       Out *output, const float *table, uint64_t count,
                                       int channels) {
        const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const uint64_t at = (i / channels) * 4 * channels + i % channels;
        float sum = __fmul_rn(normalized[at], __ldg(table + __half_as_ushort(mixLogits[at])));
#pragma unroll
        for (int g = 1; g < 4; ++g) {
            const uint64_t k = at + uint64_t(g) * channels;
            sum = __fmaf_rn(normalized[k], __ldg(table + __half_as_ushort(mixLogits[k])), sum);
        }
        output[i] = Qwen4StoreMixed<Out>(sum / 4);
    }

    // Assign a warp contiguous channels in one row. Four-wide loads reuse the
    // row address without changing either the sigmoid table or the FMA order.
    template <bool Factored>
    __device__ __forceinline__ float4 Qwen4ReadMixInput(const float4 *input, uint64_t at, const float *scales,
            const float4 *weight, uint64_t item, int channel) {
        float4 x = input[at];
        if constexpr (Factored) {
            const float s = scales[item];
            const float4 w = weight[channel];
            x = {x.x * s * w.x, x.y * s * w.y, x.z * s * w.z, x.w * s * w.w};
        }
        return x;
    }

    template <class Out, bool Factored = false, Qwen4Gate Gate = Qwen4Gate::Table>
    __global__ void Qwen4HyperMixVector(const float4 *normalized, const ushort4 *logits,
            Out *output, const float *table, int vectors, uint64_t rows,
            const float *scales = nullptr, const float4 *weight = nullptr) {
        const int col = int(blockIdx.x) * blockDim.x + threadIdx.x;
        if (col >= vectors) return;
        for (uint64_t row = blockIdx.y; row < rows; row += gridDim.y) {
            const uint64_t item = row * 4 * vectors + col;
            const float4 x = Qwen4ReadMixInput<Factored>(normalized, item, scales, weight, row * 4, col);
            const ushort4 g = logits[item];
            float4 sum = make_float4(__fmul_rn(x.x, Qwen4GateValue<Gate>(table, g.x)), __fmul_rn(x.y, Qwen4GateValue<Gate>(table, g.y)),
                                     __fmul_rn(x.z, Qwen4GateValue<Gate>(table, g.z)), __fmul_rn(x.w, Qwen4GateValue<Gate>(table, g.w)));
#pragma unroll
            for (int group = 1; group < 4; ++group) {
                const uint64_t next = item + uint64_t(group) * vectors;
                const float4 v = Qwen4ReadMixInput<Factored>(normalized, next, scales, weight, row * 4 + group, group * vectors + col);
                const ushort4 gate = logits[next];
                sum.x = __fmaf_rn(v.x, Qwen4GateValue<Gate>(table, gate.x), sum.x);
                sum.y = __fmaf_rn(v.y, Qwen4GateValue<Gate>(table, gate.y), sum.y);
                sum.z = __fmaf_rn(v.z, Qwen4GateValue<Gate>(table, gate.z), sum.z);
                sum.w = __fmaf_rn(v.w, Qwen4GateValue<Gate>(table, gate.w), sum.w);
            }
            const uint64_t dst = row * vectors + col;
            if constexpr (std::is_same_v<Out, float>) {
                reinterpret_cast<float4 *>(output)[dst] =
                    make_float4(sum.x / 4, sum.y / 4, sum.z / 4, sum.w / 4);
            } else {
                reinterpret_cast<ushort4 *>(output)[dst] = make_ushort4(
                    __half_as_ushort(Qwen4StoreMixed<Out>(sum.x / 4)), __half_as_ushort(Qwen4StoreMixed<Out>(sum.y / 4)),
                    __half_as_ushort(Qwen4StoreMixed<Out>(sum.z / 4)), __half_as_ushort(Qwen4StoreMixed<Out>(sum.w / 4)));
            }
        }
    }


    template <typename T, typename LogitT>
    void Qwen4LaunchHyperMix(const void *normalized, const void *mixLogits,
                             void *output, int blocks, int threads,
                             uint64_t count, int groups,
                             int outputChannels) {
        if constexpr (std::is_same_v<T, float> &&
                      std::is_same_v<LogitT, float>) {
            if (groups == 4) {
                const int itemsPerBlock = threads / groups;
                const int fourGroupBlocks = (int)(
                    (count + itemsPerBlock - 1) / itemsPerBlock);
                Qwen4HyperMixFourGroupFloatKernel<<<
                    fourGroupBlocks, threads, 0, cudaStreamPerThread>>>(
                    (const float*)normalized, (const float*)mixLogits,
                    (float*)output, count, outputChannels);
                return;
            }
        }
        Qwen4HyperMixKernel<T, LogitT><<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)normalized, (const LogitT*)mixLogits, (T*)output,
            count, groups, outputChannels);
    }

    template <typename T>
    __global__ void Qwen4HyperInjectKernel(
            const T *input, T *output, uint64_t count, int groups) {
        const uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                               threadIdx.x;
        if (index >= count) {
            return;
        }
        const float scaled = Qwen4CudaRound<T>(
            Qwen4CudaToFloat(input[index]) / groups);
        const float gate = Qwen4CudaSigmoidRounded<T>(
            Qwen4CudaFromFloat<T>(scaled));
        output[index] = Qwen4CudaFromFloat<T>(
            Qwen4CudaRound<T>(gate * 2.0f));
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4HyperActivatedValue(
            T input, int groups) {
        const T scale = Qwen4CudaFromFloat<T>(1.0f / groups);
        const float scaled = Qwen4CudaRound<T>(
            Qwen4CudaToFloat(input) * Qwen4CudaToFloat(scale));
        if constexpr (std::is_same_v<T, float>) {
            return scaled / (1.0 + expf(-scaled));
        } else {
            return Qwen4CudaFromFloat<T>(
                scaled / (1.0f + expf(-scaled)));
        }
    }

    template <>
    __device__ __forceinline__ half Qwen4HyperActivatedValue<half>(
            half input, int groups) {
#ifdef CUDA_NO_TENSOR_CORE
        const half scale = __float2half_rn(1.0f / groups);
        const half rounded = __float2half_rn(
            __half2float(input) * __half2float(scale));
        const float value = __half2float(rounded);
        return __float2half_rn(value / (1.0 + expf(-value)));
#else
        const half scaled = __hmul(input, __float2half_rn(1.0f / groups));
        return __hdiv(
            scaled, __hadd(__float2half_rn(1.0f), hexp(-scaled)));
#endif
    }

    template <typename T>
    __global__ void Qwen4HyperPrepareKernel(
            const T *input, T *activated,
            uint64_t count, int groups) {
        const uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                               threadIdx.x;
        if (index >= count) {
            return;
        }
        activated[index] = Qwen4HyperActivatedValue(input[index], groups);
    }

    template <typename T, int THREADS, bool PARALLEL = false, bool Norm2048 = false>
    __global__ void Qwen4PLEGateKernel(
            const T *key, const T *query, const T *value,
            float *output, int rows, int groups, int groupChannels,
            const float *normWeight = nullptr, float *normalized = nullptr, float eps = 0.f) {
        const int item = blockIdx.x;
        if (item >= rows * groups) {
            return;
        }
        const int row = item / groups;
        const int group = item % groups;
        const int channels = groups * groupChannels;
        const uint64_t base = (uint64_t)row * channels +
                              (uint64_t)group * groupChannels;

        __shared__ float probability;
        float dot = 0.0f;
        if constexpr (PARALLEL) {
            for (int channel = threadIdx.x; channel < groupChannels; channel += THREADS)
                dot += Qwen4CudaToFloat(key[base + channel]) * Qwen4CudaToFloat(query[base + channel]);
            for (int shift = 16; shift; shift >>= 1)
                dot += __shfl_down_sync(0xffffffffu, dot, shift);
            __shared__ float sums[THREADS / 32];
            const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
            if (!lane) sums[warp] = dot;
            __syncthreads();
            if (!warp) {
                dot = lane < THREADS / 32 ? sums[lane] : 0.0f;
                for (int shift = 16; shift; shift >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, shift);
            }
        } else if (threadIdx.x == 0) {
            // The original left-to-right reduction remains selectable when
            // exact legacy routing/rounding is required.
            for (int channel = 0; channel < groupChannels; ++channel)
                dot += Qwen4CudaToFloat(key[base + channel]) * Qwen4CudaToFloat(query[base + channel]);
        }
        if (threadIdx.x == 0) {
            // Match RunPLE's host expression exactly.  rsqrtf differs by one
            // ULP on this model and that is enough to perturb a later MoE tie.
            const float inverseSqrt = 1.0f / sqrtf((float)groupChannels);
            float gate = dot * inverseSqrt;
            if (gate != 0.0f) {
                gate = copysignf(
                    sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
            }
            probability = Qwen4CudaSigmoid(gate);
        }
        __syncthreads();

        const uint64_t valueBase = (uint64_t)row * groupChannels;
        if constexpr (Norm2048) {
            // Map two float4 vectors per thread to the same 512 virtual lanes as
            // GroupedRMSNorm. The convolution consumes both the gated and normalized values.
            static_assert(THREADS == 256 && std::is_same_v<T, float>);
            __shared__ float warpSquares[16], normScale;
            float4 gated[2];
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int i = threadIdx.x + part * THREADS;
                const float4 v = reinterpret_cast<const float4 *>(value + valueBase)[i];
                const float4 g = {probability * v.x, probability * v.y, probability * v.z, probability * v.w};
                gated[part] = g;
                reinterpret_cast<float4 *>(output + base)[i] = g;
                float sum = g.x * g.x + g.y * g.y + g.z * g.z + g.w * g.w;
                for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
                if (!(threadIdx.x & 31)) warpSquares[i >> 5] = sum;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float sum = threadIdx.x < 16 ? warpSquares[threadIdx.x] : 0.f;
                for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
                if (!threadIdx.x) normScale = rsqrtf(sum / 2048.f + eps);
            }
            __syncthreads();
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int i = threadIdx.x + part * THREADS;
                const float4 w = reinterpret_cast<const float4 *>(normWeight + group * 2048)[i];
                const float4 g = gated[part];
                reinterpret_cast<float4 *>(normalized + base)[i] = {
                    g.x * normScale * w.x, g.y * normScale * w.y,
                    g.z * normScale * w.z, g.w * normScale * w.w};
            }
            return;
        }
        for (int channel = threadIdx.x; channel < groupChannels;
             channel += THREADS) {
            output[base + channel] = probability *
                Qwen4CudaToFloat(value[valueBase + channel]);
        }
    }

    struct PLEHistoryRows { float *row[128]; };
    __global__ void Qwen4PLEDecodeBatchKernel(const float *input, const float *gated, const float *weight,
            PLEHistoryRows histories, float *residual, int channels, int taps, int dilation) {
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel >= channels) return;
        const size_t item = size_t(blockIdx.y) * channels + channel;
        float *history = histories.row[blockIdx.y] + channel;
        const int length = (taps - 1) * dilation;
        float sum = 0.0f;
        for (int tap = 0; tap < taps; ++tap) {
            const float sample = tap == taps - 1 ? input[item] : history[size_t(tap) * dilation * channels];
            sum += sample * weight[size_t(channel) * taps + tap];
        }
        residual[item] += gated[item] + sum / (1.0f + expf(-sum));
        // One lane owns this request/channel across all taps, including the shift.
        for (int row = 1; row < length; ++row) history[size_t(row-1)*channels] = history[size_t(row)*channels];
        history[size_t(length-1)*channels] = input[item];
    }

    // Reuse each normalized sample across four taps in a dilated time chain.
    // Keep the reference tap order and emit the PLE delta for TP broadcast.
    __global__ void Qwen4PLEPrefillConv4Kernel(const float *input, const float *gated,
            const float4 *weight, const float *history, float *output, int rows, int channels, int dilation) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        const int first = (blockIdx.y / dilation) * 8 * dilation + blockIdx.y % dilation;
        if (c >= channels || first >= rows) return;
        const float4 w = weight[c];
        auto sample = [&](int r) {
            return r < 0 ? history[size_t(r + 3 * dilation) * channels + c] : input[size_t(r) * channels + c];
        };
        float a = sample(first - 3 * dilation), b = sample(first - 2 * dilation), d = sample(first - dilation);
        for (int i = 0, row = first; i < 8 && row < rows; ++i, row += dilation) {
            const size_t offset = size_t(row) * channels + c;
            const float e = input[offset];
            const float sum = fmaf(e, w.w, fmaf(d, w.z, fmaf(b, w.y, a * w.x)));
            output[offset] = gated[offset] + sum / (1.f + expf(-sum));
            a = b; b = d; d = e;
        }
    }

    __global__ void Qwen4PLECausalConvKernel(
            const float *input, const float *gated, const float *weight,
            const float *history, float *output, uint64_t total,
            int sequence, int channels, int kernel, int dilation,
            int historyLength) {
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int token = (int)(item / channels);
            const int channel = (int)(item % channels);
            float sum = 0.0f;
            for (int tap = 0; tap < kernel; tap++) {
                const int relative =
                    token - historyLength + tap * dilation;
                const float sample = relative >= 0
                    ? input[(uint64_t)relative * channels + channel]
                    : history[(uint64_t)(historyLength + relative) *
                                  channels + channel];
                sum += sample * weight[(uint64_t)channel * kernel + tap];
            }
            output[item] = gated[item] + sum / (1.0f + expf(-sum));
        }
    }

    __global__ void Qwen4PLEUpdateHistoryKernel(
            const float *input, const float *history, float *newHistory,
            uint64_t total, int sequence, int channels,
            int historyLength) {
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int historyIndex = (int)(item / channels);
            const int channel = (int)(item % channels);
            const int sourceToken =
                sequence - historyLength + historyIndex;
            newHistory[item] = sourceToken >= 0
                ? input[(uint64_t)sourceToken * channels + channel]
                : history[(uint64_t)(historyLength + sourceToken) *
                              channels + channel];
        }
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4HyperCombinedValue(
            const T *hyperInput, const void *blockOutput, int blockType,
            const void *injection, int injectionType,
            uint64_t hyperIndex, uint64_t blockIndex,
            uint64_t injectionIndex) {
        const float blockValue = Qwen4CudaRound<T>(
            Qwen4CudaLoadActivation(blockOutput, blockType, blockIndex));
        const float injectionScale = Qwen4CudaRound<T>(
            Qwen4CudaLoadActivation(
                injection, injectionType, injectionIndex));
        const float injected = Qwen4CudaRound<T>(
            blockValue * injectionScale);
        return Qwen4CudaFromFloat<T>(Qwen4CudaRound<T>(
            Qwen4CudaToFloat(hyperInput[hyperIndex]) + injected));
    }

    template <typename T>
    __global__ void Qwen4HyperCombineKernel(
            const T *hyperInput, const void *blockOutput, int blockType,
            const void *injection, int injectionType,
            T *output, uint64_t count, int groups, int blockChannels) {
        const uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                               threadIdx.x;
        if (index >= count) {
            return;
        }
        const int channels = groups * blockChannels;
        const uint64_t row = index / channels;
        const int withinRow = (int)(index % channels);
        const int group = withinRow / blockChannels;
        const int channel = withinRow % blockChannels;
        output[index] = Qwen4HyperCombinedValue(
            hyperInput, blockOutput, blockType, injection, injectionType,
            index, row * blockChannels + channel, row * groups + group);
    }

#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
    __global__ void Qwen4MoeHyperCombineKernel(q4_moe_soa_sm75::SliceInput input,
            const float *hyper, const float *injection, float *output) {
        const int row = blockIdx.y, route = threadIdx.y, lane = threadIdx.x;
        const int col = blockIdx.x * 32 + lane;
        __shared__ float sums[8][32];
        sums[route][lane] = input.routeSum(row * 8 + route, col);
        __syncthreads();
        if (!route) {
            const float block = input.finish(row * 2048 + col, sums, lane);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int idx = (row * 4 + g) * 2048 + col;
                output[idx] = hyper[idx] + block * injection[row * 4 + g];
            }
        }
    }
#endif

    __global__ void Qwen4HyperCombineFp32Vec4Kernel(
            const float4 *hyperInput,
            const void * __restrict__ blockOutput, int blockType,
            const float * __restrict__ injection,
            float4 *output,
            uint64_t rows, int groups, int blockChannels4) {
        const uint64_t totalVecs = rows * uint64_t(blockChannels4);
        const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= totalVecs) return;
        const uint64_t row = idx / uint64_t(blockChannels4);
        const int ch4 = int(idx - row * uint64_t(blockChannels4));
        float4 b;
        if (blockType == (int)q4core::DataType::FLOAT32) {
            b = reinterpret_cast<const float4 *>(blockOutput)[idx];
        } else {
            const uint2 raw = reinterpret_cast<const uint2 *>(blockOutput)[idx];
            const float2 b01 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
            const float2 b23 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
            b = make_float4(b01.x, b01.y, b23.x, b23.y);
        }
        const float *injRow = injection + row * uint64_t(groups);
        const uint64_t rowBase = row * uint64_t(groups) * uint64_t(blockChannels4) + uint64_t(ch4);
        for (int g = 0; g < groups; ++g) {
            const float s = injRow[g];
            const uint64_t off = rowBase + uint64_t(g) * uint64_t(blockChannels4);
            const float4 h = hyperInput[off];
            output[off] = make_float4(h.x + b.x * s, h.y + b.y * s, h.z + b.z * s, h.w + b.w * s);
        }
    }

    // Fold TP2 reduce-scatter into HC. The peer slice is read only once,
    // shared by all four channels, and rounded exactly as the FP16 collective.
    // One CTA retains the four residual stripes and uses the ordinary
    // 512-thread reduction tree independently for each normalization.
    __global__ void Qwen4PeerPrefillNorm(const float4 *input, const half2 *block, const half2 *peer,
            const float *injection, const float4 *weight, float4 *residual, float *scales,
            ushort4 *projection, float eps) {
        const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
        const int first = blockIdx.x * 4, offset = first * 512 + tid;
        const int k = blockIdx.x * 512 + tid;
        const uint2 p = reinterpret_cast<const uint2 *>(peer)[k];
        const uint2 q = reinterpret_cast<const uint2 *>(block)[k];
        float4 x[4], w[4];
        float gate[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            x[g] = input[offset + g * 512];
            w[g] = weight[tid + g * 512];
            gate[g] = injection[first + g];
        }
        auto add = [](unsigned a, unsigned b) {
            return __half22float2(__hadd2(*reinterpret_cast<const half2 *>(&a),
                                          *reinterpret_cast<const half2 *>(&b)));
        };
        const float2 lo = add(q.x, p.x), hi = add(q.y, p.y);
        __shared__ float sums[4][16], norms[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 old = x[g];
            const float a = gate[g];
            const float4 y = {old.x + lo.x * a, old.y + lo.y * a,
                              old.z + hi.x * a, old.w + hi.y * a};
            residual[offset + g * 512] = x[g] = y;
            float s = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
#pragma unroll
            for (int i = 16; i > 0; i /= 2) s += __shfl_down_sync(0xffffffff, s, i);
            if (lane == 0) sums[g][warp] = s;
        }
        __syncthreads();
        if (warp < 4) {
            float s = lane < 16 ? sums[warp][lane] : 0.f;
#pragma unroll
            for (int i = 16; i > 0; i /= 2) s += __shfl_down_sync(0xffffffff, s, i);
            if (lane == 0) scales[first + warp] = norms[warp] = rsqrtf(s / 2048 + eps);
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 y = x[g], v = w[g];
            const float s = norms[g];
            projection[offset + g * 512] = make_ushort4(
                __half_as_ushort(__float2half_rz(y.x * s * v.x)), __half_as_ushort(__float2half_rz(y.y * s * v.y)),
                __half_as_ushort(__float2half_rz(y.z * s * v.z)), __half_as_ushort(__float2half_rz(y.w * s * v.w)));
        }
    }

    // Match the ordinary 512-thread RMS reduction. Retain the combined residual
    // until its scale is known, then write the already-rounded projection input.
    // The grouped gate reads the FP32 residual again after the HC projections.
    __device__ __forceinline__ void Qwen4StorePrefillResidual(float4 *dst, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
        asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(policy) : "memory");
#else
        *dst = v;
#endif
    }
    template<int Threads, int Tiles, class Block>
    __global__ void Qwen4FactoredPrefillNorm(const float4 *input, const Block *block,
            const void *injection, int injectionType, const float4 *weight, float4 *residual,
            float *scales, ushort4 *projection, int vectors, int groups, float eps) {
        const int item = blockIdx.x, group = item % groups;
        const uint64_t base = uint64_t(item) * vectors, blockBase = uint64_t(item / groups) * vectors;
        const float gate = Qwen4CudaLoadActivation(injection, injectionType, item);
        float4 retained[Tiles];
        float sum = 0;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int i = threadIdx.x + tile * Threads;
            if (i >= vectors) continue;
            const float4 old = input[base + i], b = Qwen4LoadBlock4(block, blockBase + i);
            const float4 y = {old.x + b.x * gate, old.y + b.y * gate,
                              old.z + b.z * gate, old.w + b.w * gate};
            retained[tile] = y;
            Qwen4StorePrefillResidual(residual + base + i, y);
            sum += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
        }
        __shared__ float warps[Threads / 32], scale;
        const int lane = threadIdx.x % 32;
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) warps[threadIdx.x / 32] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            sum = lane < Threads / 32 ? warps[lane] : 0.f;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
            if (lane == 0) scales[item] = scale = rsqrtf(sum / (vectors * 4) + eps);
        }
        __syncthreads();
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int i = threadIdx.x + tile * Threads;
            if (i >= vectors) continue;
            const float4 x = retained[tile], w = weight[group * vectors + i];
            projection[base + i] = make_ushort4(
                __half_as_ushort(__float2half_rz(x.x * scale * w.x)), __half_as_ushort(__float2half_rz(x.y * scale * w.y)),
                __half_as_ushort(__float2half_rz(x.z * scale * w.z)), __half_as_ushort(__float2half_rz(x.w * scale * w.w)));
        }
    }

    template <typename T, int THREADS, int RegisterTiles = 0, bool PDL = false>
    __global__ void Qwen4HyperCombineRMSNormKernel(
            const T *hyperInput, const void *blockOutput, int blockType,
            const void *injection, int injectionType,
            const float *weight, T *residual, T *normalized,
            void *normalizedStorage, int normalizedStorageType,
            int rows, int groups, int groupChannels, float eps) {
        const int item = blockIdx.x;
        if (item >= rows * groups) {
            return;
        }
        const int group = item % groups;
        const int row = item / groups;
        const int channels = groups * groupChannels;
        const uint64_t hyperBase = (uint64_t)row * channels +
                                   (uint64_t)group * groupChannels;
        const uint64_t blockBase = (uint64_t)row * groupChannels;
        const uint64_t injectionIndex = (uint64_t)row * groups + group;
        T *groupResidual = residual + hyperBase;
        T *groupNormalized = normalized + hyperBase;
        const float *groupWeight = weight +
                                   (uint64_t)group * groupChannels;

        // Keep the same packed channel-to-thread mapping and reduction tree
        // as Qwen4GroupedRMSNormKernel.  The residual is rounded before it
        // contributes to the square sum, matching the unfused operation pair.
        float4 retained[RegisterTiles ? RegisterTiles : 1];
        float4 retainedWeight[RegisterTiles ? RegisterTiles : 1];
        float sum = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
        // Trigger downstream HyperProject immediately so idle SMs begin cp.async
        // weight DRAM fetches while CombineRMSNorm finishes on 4/32 SMs.
        if constexpr (RegisterTiles > 0) {
            if (rows >= 1 && rows <= 32) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
#endif
        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float injScale = Qwen4CudaLoadActivation(injection, injectionType, injectionIndex);
                const float4 *packedHyper = reinterpret_cast<const float4 *>(hyperInput + hyperBase);
                auto stepCombine = [&](int index, int tileIdx) {
                    const float4 h = packedHyper[index];
                    float4 b;
                    if (blockType == (int)q4core::DataType::FLOAT32) {
                        b = reinterpret_cast<const float4 *>(static_cast<const float *>(blockOutput) + blockBase)[index];
                    } else if (blockType == (int)q4core::DataType::FLOAT16) {
                        const ushort4 raw = reinterpret_cast<const ushort4 *>(static_cast<const half *>(blockOutput) + blockBase)[index];
                        b = make_float4(__half2float(__ushort_as_half(raw.x)), __half2float(__ushort_as_half(raw.y)),
                                        __half2float(__ushort_as_half(raw.z)), __half2float(__ushort_as_half(raw.w)));
                    } else {
                        const ushort4 raw = reinterpret_cast<const ushort4 *>(static_cast<const __nv_bfloat16 *>(blockOutput) + blockBase)[index];
                        b = make_float4(__bfloat162float(__ushort_as_bfloat16(raw.x)), __bfloat162float(__ushort_as_bfloat16(raw.y)),
                                        __bfloat162float(__ushort_as_bfloat16(raw.z)), __bfloat162float(__ushort_as_bfloat16(raw.w)));
                    }
                    float4 value;
                    value.x = h.x + b.x * injScale;
                    value.y = h.y + b.y * injScale;
                    value.z = h.z + b.z * injScale;
                    value.w = h.w + b.w * injScale;
                    if constexpr (RegisterTiles > 0) {
                        retained[tileIdx] = value;
                        retainedWeight[tileIdx] = reinterpret_cast<const float4*>(groupWeight)[index];
                    }
                    reinterpret_cast<float4*>(groupResidual)[index] = value;
                    sum += value.x * value.x + value.y * value.y +
                           value.z * value.z + value.w * value.w;
                };
                if constexpr (RegisterTiles > 0) {
#pragma unroll
                    for (int tile = 0; tile < RegisterTiles; ++tile) {
                        const int index = threadIdx.x + tile * THREADS;
                        if (index < packedChannels) stepCombine(index, tile);
                    }
                } else {
                    for (int index = threadIdx.x; index < packedChannels; index += THREADS) {
                        stepCombine(index, 0);
                    }
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    groupResidual[channel] = value;
                    sum += value * value;
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const int channel = index * 2;
                    const half low = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    const half high = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel + 1,
                        blockBase + channel + 1, injectionIndex);
                    reinterpret_cast<half2*>(groupResidual)[index] =
                        __halves2half2(low, high);
                    const float lowValue = __half2float(low);
                    const float highValue = __half2float(high);
                    sum += lowValue * lowValue + highValue * highValue;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const half value = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    groupResidual[channel] = value;
                    const float floatValue = __half2float(value);
                    sum += floatValue * floatValue;
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const int channel = index * 2;
                    __nv_bfloat162 value;
                    value.x = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    value.y = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel + 1,
                        blockBase + channel + 1, injectionIndex);
                    reinterpret_cast<__nv_bfloat162*>(
                        groupResidual)[index] = value;
                    const float lowValue = __bfloat162float(value.x);
                    const float highValue = __bfloat162float(value.y);
                    sum += lowValue * lowValue + highValue * highValue;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const __nv_bfloat16 value = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    groupResidual[channel] = value;
                    const float floatValue = __bfloat162float(value);
                    sum += floatValue * floatValue;
                }
            }
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        __shared__ float warpSums[THREADS / 32];
        __shared__ float normScale;
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            warpSums[warp] = sum;
        }
        __syncthreads();
        if (warp == 0) {
            float total = lane < THREADS / 32 ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffff, total, offset);
            }
            if (lane == 0) {
                normScale = rsqrtf(total / groupChannels + eps);
            }
        }
        __syncthreads();

        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float4 *packedResidual =
                    reinterpret_cast<const float4*>(groupResidual);
                float4 *packedNormalized =
                    reinterpret_cast<float4*>(groupNormalized);
                const float4 *packedWeight =
                    reinterpret_cast<const float4*>(groupWeight);
                auto stepNorm = [&](int index, int tileIdx) {
                    float4 value, currentWeight;
                    if constexpr (RegisterTiles > 0) {
                        value = retained[tileIdx];
                        currentWeight = retainedWeight[tileIdx];
                    } else {
                        value = packedResidual[index];
                        currentWeight = packedWeight[index];
                    }
                    const float4 norm = {
                        value.x * normScale * currentWeight.x,
                        value.y * normScale * currentWeight.y,
                        value.z * normScale * currentWeight.z,
                        value.w * normScale * currentWeight.w};
                    packedNormalized[index] = norm;
                    if constexpr (RegisterTiles) {
                        if (normalizedStorage) {
                            auto *packed = reinterpret_cast<ushort4*>(static_cast<half*>(normalizedStorage) + hyperBase);
                            packed[index] = make_ushort4(__half_as_ushort(__float2half_rz(norm.x)),
                                __half_as_ushort(__float2half_rz(norm.y)), __half_as_ushort(__float2half_rz(norm.z)),
                                __half_as_ushort(__float2half_rz(norm.w)));
                        }
                    }
                };
                if constexpr (RegisterTiles > 0) {
#pragma unroll
                    for (int tile = 0; tile < RegisterTiles; ++tile) {
                        const int index = threadIdx.x + tile * THREADS;
                        if (index < packedChannels) stepNorm(index, tile);
                    }
                } else {
                    for (int index = threadIdx.x; index < packedChannels; index += THREADS) {
                        stepNorm(index, 0);
                    }
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupNormalized[channel] = groupResidual[channel] *
                        normScale * groupWeight[channel];
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const half2 *packedResidual =
                    reinterpret_cast<const half2*>(groupResidual);
                half2 *packedNormalized =
                    reinterpret_cast<half2*>(groupNormalized);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float2 value =
                        __half22float2(packedResidual[index]);
                    packedNormalized[index] = __floats2half2_rn(
                        value.x * normScale * groupWeight[index * 2],
                        value.y * normScale * groupWeight[index * 2 + 1]);
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupNormalized[channel] = __float2half_rn(
                        __half2float(groupResidual[channel]) * normScale *
                        groupWeight[channel]);
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const __nv_bfloat162 *packedResidual =
                    reinterpret_cast<const __nv_bfloat162*>(groupResidual);
                __nv_bfloat162 *packedNormalized =
                    reinterpret_cast<__nv_bfloat162*>(groupNormalized);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const __nv_bfloat162 value = packedResidual[index];
                    __nv_bfloat162 result;
                    result.x = __float2bfloat16_rn(
                        __bfloat162float(value.x) * normScale *
                        groupWeight[index * 2]);
                    result.y = __float2bfloat16_rn(
                        __bfloat162float(value.y) * normScale *
                        groupWeight[index * 2 + 1]);
                    packedNormalized[index] = result;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupNormalized[channel] = __float2bfloat16_rn(
                        __bfloat162float(groupResidual[channel]) *
                        normScale * groupWeight[channel]);
                }
            }
        }

        if (!RegisterTiles && normalizedStorage != nullptr) {
            __syncthreads();
            for (int channel = threadIdx.x; channel < groupChannels;
                 channel += THREADS) {
                const uint64_t index = hyperBase + channel;
                Qwen4CudaStoreCast(
                    normalizedStorage, normalizedStorageType, index,
                    Qwen4CudaToFloat(groupNormalized[channel]));
            }
        }
    }

#include "qwen4-hc-prefill-sm75.cuh"
} // namespace

void FastQ4PrepareHyperMix() {
    Qwen4PromotedSigmoidTable();
}

bool Q4CudaQwen4GroupedRMSNorm(
        const q4core::Data &input, const q4core::Data &weight,
        q4core::Data &output, float eps, int groups) {
    if (input.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        output.cudaData == nullptr || input.dims.empty() || groups <= 0 ||
        input.dims.back() % groups != 0 ||
        !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        weight.Count(0) != (uint64_t)input.dims.back() ||
        output.dataType != input.dataType || output.dims != input.dims) {
        return false;
    }
    const int channels = input.dims.back();
    const int groupChannels = channels / groups;
    const int rows = (int)(input.Count(0) / channels);
    // Qwen4-Exp uses 2560 channels per hyper stream; fastq4's regular
    // RMSNorm maps widths in [512, 4096) to 512 threads.  Use the same launch
    // geometry so the fused grouped form has identical reduction order.
    constexpr int threads = 512;
    if (input.dataType == q4core::DataType::FLOAT32) {
        Qwen4GroupedRMSNormKernel<float, threads><<<
            rows * groups, threads, 0, cudaStreamPerThread>>>(
            (const float*)input.cudaData, (const float*)weight.cudaData,
            (float*)output.cudaData, rows, groups, groupChannels, eps);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Qwen4GroupedRMSNormKernel<half, threads><<<
            rows * groups, threads, 0, cudaStreamPerThread>>>(
            (const half*)input.cudaData, (const float*)weight.cudaData,
            (half*)output.cudaData, rows, groups, groupChannels, eps);
    } else {
        Qwen4GroupedRMSNormKernel<__nv_bfloat16, threads><<<
            rows * groups, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)input.cudaData,
            (const float*)weight.cudaData,
            (__nv_bfloat16*)output.cudaData, rows, groups,
            groupChannels, eps);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
struct PLEGateCase {
    const q4core::Data *key, *query, *value;
    q4core::Data *output;
    int rows, groups, width;
};
const q4core::kernels::Family pleGateFamily{10, "qwen4.ple_gate", "2", {
    {"cuda.ple_gate.serial", json11::Json::object{{"backend","cuda"},{"reduction","reference left-to-right"},{"rows","arbitrary"}}},
    {"cuda.ple_gate.block256", json11::Json::object{{"backend","cuda"},{"reduction","parallel FP32 block/warp"},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}}
}};
const bool pleGateRegistered = [] { q4core::kernels::Register(&pleGateFamily); return true; }();
bool RunPLEGate(void *opaque, int implementation) {
    const auto &c = *static_cast<PLEGateCase *>(opaque);
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        if (implementation == 1)
            Qwen4PLEGateKernel<T, 256, true><<<c.rows*c.groups,256,0,cudaStreamPerThread>>>(
                (const T*)c.key->cudaData,(const T*)c.query->cudaData,(const T*)c.value->cudaData,
                (float*)c.output->cudaData,c.rows,c.groups,c.width);
        else
            Qwen4PLEGateKernel<T, 512, false><<<c.rows*c.groups,512,0,cudaStreamPerThread>>>(
                (const T*)c.key->cudaData,(const T*)c.query->cudaData,(const T*)c.value->cudaData,
                (float*)c.output->cudaData,c.rows,c.groups,c.width);
    };
    if (c.key->dataType == q4core::FLOAT32) launch(float{});
    else if (c.key->dataType == q4core::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    return cudaPeekAtLastError() == cudaSuccess;
}
}

bool Q4CudaQwen4PLEGate(
        const q4core::Data &key, const q4core::Data &query,
        const q4core::Data &value, q4core::Data &output, int groups) {
    const int channels = key.dims.empty() ? 0 : key.dims.back();
    const int groupChannels = groups > 0 ? channels / groups : 0;
    const int rows = channels > 0
        ? (int)(key.Count(0) / channels) : 0;
    if (key.dataDevice != q4core::DataDevice::CUDA ||
        query.dataDevice != q4core::DataDevice::CUDA ||
        value.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        key.cudaData == nullptr || query.cudaData == nullptr ||
        value.cudaData == nullptr || output.cudaData == nullptr ||
        key.dims.empty() || key.dims != query.dims || groups <= 0 ||
        channels % groups != 0 || rows <= 0 ||
        key.dataType != query.dataType || key.dataType != value.dataType ||
        !Qwen4CudaActivationType(key.dataType) ||
        value.Count(0) != (uint64_t)rows * groupChannels ||
        output.dataType != q4core::DataType::FLOAT32 ||
        output.dims != key.dims) {
        return false;
    }
    PLEGateCase operation{&key, &query, &value, &output, rows, groups, groupChannels};
    int selected = 1;
    if (q4core::kernels::Enabled()) {
        q4core::kernels::Signature signature{{10, Q4CudaRuntimeArch(), Q4CudaGetDevice(),
            rows, groups, groupChannels, int(key.dataType)}};
        q4core::kernels::CudaOutputsCase benchmark{{&operation, RunPLEGate, [](void *, int) { return std::string{}; }, nullptr, 0, false},
            {{output.cudaData, output.Count(0), q4core::FLOAT32}}};
        selected = q4core::kernels::SelectCudaOutputs(pleGateFamily, signature, benchmark, 1);
    }
    if (!RunPLEGate(&operation, selected < 0 ? 0 : selected)) return false;
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4PLEDecodeBatch(const q4core::Data &normalized, const q4core::Data &gated,
        const q4core::Data &weight, const std::vector<float*> &histories, q4core::Data &residual,
        int taps, int dilation) {
    using namespace q4core;
    if (histories.empty() || taps < 2 || dilation <= 0 || residual.dims.size() != 3 ||
        residual.dims[0] != 1 || residual.dims[1] != histories.size() || residual.dims[2] <= 0 ||
        normalized.dims != residual.dims || gated.dims != residual.dims) return false;
    for (const Data *v : {&normalized, &gated, &weight, static_cast<const Data*>(&residual)})
        if (v->dataType != FLOAT32 || v->dataDevice != CUDA || !v->cudaData) return false;
    const int channels = residual.dims.back();
    if (weight.Count(0) != size_t(taps) * channels) return false;
    for (size_t first = 0; first < histories.size();) {
        PLEHistoryRows pack{};
        const size_t count = std::min(sizeof(pack.row)/sizeof(pack.row[0]), histories.size()-first);
        std::copy_n(histories.begin()+first, count, pack.row);
        const size_t offset = first * channels;
        Qwen4PLEDecodeBatchKernel<<<dim3((channels+255)/256, count),256,0,cudaStreamPerThread>>>(
            static_cast<const float*>(normalized.cudaData)+offset, static_cast<const float*>(gated.cudaData)+offset,
            static_cast<const float*>(weight.cudaData), pack, static_cast<float*>(residual.cudaData)+offset,
            channels, taps, dilation);
        if (cudaGetLastError() != cudaSuccess) return false;
        first += count;
    }
    return true;
}

bool Q4CudaQwen4PLECausalConv(
        const q4core::Data &normalized, const q4core::Data &gated,
        const q4core::Data &weight, const q4core::Data &history,
        q4core::Data &output, q4core::Data &newHistory,
        int kernel, int dilation) {
    const int channels = normalized.dims.size() == 3
        ? normalized.dims[2] : 0;
    const int sequence = normalized.dims.size() == 3
        ? normalized.dims[1] : 0;
    const int historyLength = (kernel - 1) * dilation;
    if (normalized.dataDevice != q4core::DataDevice::CUDA ||
        gated.dataDevice != q4core::DataDevice::CUDA ||
        weight.dataDevice != q4core::DataDevice::CUDA ||
        history.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        newHistory.dataDevice != q4core::DataDevice::CUDA ||
        normalized.cudaData == nullptr || gated.cudaData == nullptr ||
        weight.cudaData == nullptr || history.cudaData == nullptr ||
        output.cudaData == nullptr || newHistory.cudaData == nullptr ||
        normalized.dims.size() != 3 || normalized.dims[0] != 1 ||
        normalized.dims != gated.dims || sequence <= 0 || channels <= 0 ||
        kernel <= 1 || dilation <= 0 ||
        normalized.dataType != q4core::DataType::FLOAT32 ||
        gated.dataType != q4core::DataType::FLOAT32 ||
        weight.dataType != q4core::DataType::FLOAT32 ||
        history.dataType != q4core::DataType::FLOAT32 ||
        output.dataType != q4core::DataType::FLOAT32 ||
        newHistory.dataType != q4core::DataType::FLOAT32 ||
        weight.Count(0) != (uint64_t)channels * kernel ||
        history.dims != std::vector<int>({historyLength, channels}) ||
        output.dims != normalized.dims ||
        newHistory.dims != history.dims) {
        return false;
    }

    constexpr int threads = 256;
    const uint64_t outputCount = (uint64_t)sequence * channels;
    const uint64_t historyCount = (uint64_t)historyLength * channels;
    const int outputBlocks = std::min<uint64_t>(
        65535, (outputCount + threads - 1) / threads);
    const int historyBlocks = std::min<uint64_t>(
        65535, (historyCount + threads - 1) / threads);
    if (kernel == 4 && sequence >= 128 && dilation <= 32 && sequence <= 65535 &&
        !(uintptr_t(weight.cudaData) & 15) && Q4CudaRuntimeArch() == 75) {
        const int waves = (sequence + 8 * dilation - 1) / (8 * dilation);
        Qwen4PLEPrefillConv4Kernel<<<dim3((channels + threads - 1) / threads, waves * dilation),
            threads, 0, cudaStreamPerThread>>>((const float*)normalized.cudaData, (const float*)gated.cudaData,
                (const float4*)weight.cudaData, (const float*)history.cudaData, (float*)output.cudaData,
                sequence, channels, dilation);
    } else {
        Qwen4PLECausalConvKernel<<<
            outputBlocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)normalized.cudaData,
            (const float*)gated.cudaData,
            (const float*)weight.cudaData,
            (const float*)history.cudaData,
            (float*)output.cudaData, outputCount, sequence, channels,
            kernel, dilation, historyLength);
    }
    Qwen4PLEUpdateHistoryKernel<<<
        historyBlocks, threads, 0, cudaStreamPerThread>>>(
        (const float*)normalized.cudaData,
        (const float*)history.cudaData,
        (float*)newHistory.cudaData, historyCount, sequence, channels,
        historyLength);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
    __global__ void Qwen4PleFloat2HalfVec4Kernel(
            const float * __restrict__ src, half * __restrict__ dst, int totalVec4) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= totalVec4) return;
        const float4 f = reinterpret_cast<const float4 *>(src)[idx];
        const half2 h0 = __floats2half2_rn(f.x, f.y);
        const half2 h1 = __floats2half2_rn(f.z, f.w);
        reinterpret_cast<uint2 *>(dst)[idx] = {
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1)};
    }

    __device__ __forceinline__ float4 ple_ld_cs_f4(const float4 *p) {
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
    }
    __device__ __forceinline__ void ple_st_cs_f4(float4 *p, float4 v) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }

    // Fused RMSNorm(keyHalf) + RMSNorm(hyperQuery) + PLEGate + RMSNorm(gated) for groupChannels==2048.
    // Writes L2-resident normalizedOut [rows, 8192] + scalar probOut [rows, 4];
    // eliminates the [rows, 8192] FP32 gated intermediate completely.
    __global__ __launch_bounds__(256) void Qwen4PleFusedNormGateNorm2048Kernel(
            const half * __restrict__ keyHalf,
            const float * __restrict__ hyperQuery,
            const half * __restrict__ valHalf,
            const float * __restrict__ normKeyW,
            const float * __restrict__ normQueryW,
            const float * __restrict__ normConvW,
            float * __restrict__ probOut,
            float * __restrict__ normalizedOut,
            int rows, int groups, float eps) {
        constexpr int G = 2048;
        const int item = blockIdx.x;
        if (item >= rows * groups) return;
        const int row = item / groups;
        const int group = item - row * groups;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int col = tid * 8;
        const uint64_t rowBase = (uint64_t(row) * groups + group) * G + col;
        const uint64_t wBase = uint64_t(group) * G + col;

        const uint4 kRaw = *reinterpret_cast<const uint4 *>(keyHalf + rowBase);
        const half2 *kH2 = reinterpret_cast<const half2 *>(&kRaw);
        float k[8];
        float2 kf0 = __half22float2(kH2[0]); k[0] = kf0.x; k[1] = kf0.y;
        float2 kf1 = __half22float2(kH2[1]); k[2] = kf1.x; k[3] = kf1.y;
        float2 kf2 = __half22float2(kH2[2]); k[4] = kf2.x; k[5] = kf2.y;
        float2 kf3 = __half22float2(kH2[3]); k[6] = kf3.x; k[7] = kf3.y;

        const float4 q0 = ple_ld_cs_f4(reinterpret_cast<const float4 *>(hyperQuery + rowBase));
        const float4 q1 = ple_ld_cs_f4(reinterpret_cast<const float4 *>(hyperQuery + rowBase + 4));
        const float q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

        float sumK = 0.0f, sumQ = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumK = fmaf(k[i], k[i], sumK);
            sumQ = fmaf(q[i], q[i], sumQ);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sumK += __shfl_down_sync(0xffffffffu, sumK, off);
            sumQ += __shfl_down_sync(0xffffffffu, sumQ, off);
        }
        __shared__ float shK[8], shQ[8], shDot[8], shG[8];
        __shared__ float shScaleK, shScaleQ, shProb, shScaleG;
        if (lane == 0) { shK[warp] = sumK; shQ[warp] = sumQ; }
        __syncthreads();
        if (warp == 0) {
            float sk = (lane < 8) ? shK[lane] : 0.0f;
            float sq = (lane < 8) ? shQ[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sk += __shfl_down_sync(0xffffffffu, sk, off);
                sq += __shfl_down_sync(0xffffffffu, sq, off);
            }
            if (lane == 0) {
                shScaleK = rsqrtf(sk / float(G) + eps);
                shScaleQ = rsqrtf(sq / float(G) + eps);
            }
        }
        __syncthreads();

        const float scK = shScaleK, scQ = shScaleQ;
        const float4 wk0 = __ldg(reinterpret_cast<const float4 *>(normKeyW + wBase));
        const float4 wk1 = __ldg(reinterpret_cast<const float4 *>(normKeyW + wBase + 4));
        const float4 wq0 = __ldg(reinterpret_cast<const float4 *>(normQueryW + wBase));
        const float4 wq1 = __ldg(reinterpret_cast<const float4 *>(normQueryW + wBase + 4));
        const float wk[8] = {wk0.x, wk0.y, wk0.z, wk0.w, wk1.x, wk1.y, wk1.z, wk1.w};
        const float wq[8] = {wq0.x, wq0.y, wq0.z, wq0.w, wq1.x, wq1.y, wq1.z, wq1.w};

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(k[i] * scK * wk[i], q[i] * scQ * wq[i], dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) shDot[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float d = (lane < 8) ? shDot[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                d += __shfl_down_sync(0xffffffffu, d, off);
            }
            if (lane == 0) {
                const float invSqrt = 1.0f / sqrtf(float(G));
                float gate = d * invSqrt;
                if (gate != 0.0f) {
                    gate = copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
                }
                const float p = 1.0f / (1.0f + expf(-gate));
                shProb = p;
                probOut[item] = p;
            }
        }
        __syncthreads();

        const float prob = shProb;
        const uint4 vRaw = __ldg(reinterpret_cast<const uint4 *>(valHalf + uint64_t(row) * G + col));
        const half2 *vH2 = reinterpret_cast<const half2 *>(&vRaw);
        float g[8];
        float2 vf0 = __half22float2(vH2[0]); g[0] = prob * vf0.x; g[1] = prob * vf0.y;
        float2 vf1 = __half22float2(vH2[1]); g[2] = prob * vf1.x; g[3] = prob * vf1.y;
        float2 vf2 = __half22float2(vH2[2]); g[4] = prob * vf2.x; g[5] = prob * vf2.y;
        float2 vf3 = __half22float2(vH2[3]); g[6] = prob * vf3.x; g[7] = prob * vf3.y;

        float sumG = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sumG = fmaf(g[i], g[i], sumG);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sumG += __shfl_down_sync(0xffffffffu, sumG, off);
        }
        if (lane == 0) shG[warp] = sumG;
        __syncthreads();
        if (warp == 0) {
            float sg = (lane < 8) ? shG[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sg += __shfl_down_sync(0xffffffffu, sg, off);
            }
            if (lane == 0) shScaleG = rsqrtf(sg / float(G) + eps);
        }
        __syncthreads();

        const float scG = shScaleG;
        const float4 wc0 = __ldg(reinterpret_cast<const float4 *>(normConvW + wBase));
        const float4 wc1 = __ldg(reinterpret_cast<const float4 *>(normConvW + wBase + 4));
        *reinterpret_cast<float4 *>(normalizedOut + rowBase) = make_float4(
            g[0] * scG * wc0.x, g[1] * scG * wc0.y, g[2] * scG * wc0.z, g[3] * scG * wc0.w);
        *reinterpret_cast<float4 *>(normalizedOut + rowBase + 4) = make_float4(
            g[4] * scG * wc1.x, g[5] * scG * wc1.y, g[6] * scG * wc1.z, g[7] * scG * wc1.w);
    }

    // Vectorized float4 dilated causal conv1d (kernel==4) along stride-dilation sliding windows
    // + on-the-fly prob*valHalf gated term + SiLU + streaming in-place residual add into hyperResidual.
    __global__ __launch_bounds__(256) void Qwen4PleCausalConv4AddInplaceVec4Kernel(
            const float * __restrict__ normalized,
            const half * __restrict__ valHalf,
            const float * __restrict__ probOut,
            const float * __restrict__ convWeight,
            const float * __restrict__ history,
            float * __restrict__ hyperResidual,
            int sequence, int channels, int groupChannels, int groups, int dilation, int historyLength) {
        constexpr int K = 8;
        const int C4 = channels >> 2;
        const int G4 = groupChannels >> 2;
        const int c4 = blockIdx.x * 256 + threadIdx.x;
        if (c4 >= C4) return;
        const int group = c4 / G4;
        const int localC4 = c4 - group * G4;

        const int laneD = blockIdx.y % dilation;
        const int chunk = blockIdx.y / dilation;
        const int t0 = laneD + chunk * K * dilation;
        if (t0 >= sequence) return;

        const float4 *cw4 = reinterpret_cast<const float4 *>(convWeight);
        const float4 w0 = __ldg(cw4 + c4 * 4 + 0);
        const float4 w1 = __ldg(cw4 + c4 * 4 + 1);
        const float4 w2 = __ldg(cw4 + c4 * 4 + 2);
        const float4 w3 = __ldg(cw4 + c4 * 4 + 3);

        const float4 *norm4 = reinterpret_cast<const float4 *>(normalized);
        const float4 *hist4 = reinterpret_cast<const float4 *>(history);
        const uint2 *val2 = reinterpret_cast<const uint2 *>(valHalf);
        float4 *hyper4 = reinterpret_cast<float4 *>(hyperResidual);

        auto loadNorm = [&](int r) -> float4 {
            return (r >= 0) ? norm4[uint64_t(r) * C4 + c4]
                            : hist4[uint64_t(historyLength + r) * C4 + c4];
        };
        float4 s0 = loadNorm(t0 - historyLength);
        float4 s1 = loadNorm(t0 - historyLength + dilation);
        float4 s2 = loadNorm(t0 - historyLength + 2 * dilation);

#pragma unroll 1
        for (int step = 0; step < K; ++step) {
            const int tok = t0 + step * dilation;
            if (tok >= sequence) break;
            const float4 s3 = norm4[uint64_t(tok) * C4 + c4];
            const float sum0 = fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, s3.x * w0.w)));
            const float sum1 = fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, s3.y * w1.w)));
            const float sum2 = fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, s3.z * w2.w)));
            const float sum3 = fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, s3.w * w3.w)));

            const float prob = __ldg(probOut + tok * groups + group);
            const uint2 vRaw = val2[uint64_t(tok) * G4 + localC4];
            const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vRaw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vRaw.y));

            const uint64_t off4 = uint64_t(tok) * C4 + c4;
            float4 hr = ple_ld_cs_f4(hyper4 + off4);
            hr.x += fmaf(prob, vf0.x, sum0 / (1.0f + expf(-sum0)));
            hr.y += fmaf(prob, vf0.y, sum1 / (1.0f + expf(-sum1)));
            hr.z += fmaf(prob, vf1.x, sum2 / (1.0f + expf(-sum2)));
            hr.w += fmaf(prob, vf1.y, sum3 / (1.0f + expf(-sum3)));
            ple_st_cs_f4(hyper4 + off4, hr);

            s0 = s1; s1 = s2; s2 = s3;
        }
    }

    struct PleLtPlanKey {
        int m, n, k;
        bool operator<(const PleLtPlanKey &o) const {
            if (m != o.m) return m < o.m;
            if (n != o.n) return n < o.n;
            return k < o.k;
        }
    };
    struct PleLtPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    struct PleDeviceState {
        cublasLtHandle_t lt = nullptr;
        std::map<PleLtPlanKey, PleLtPlan> plans;
    };
    std::mutex gPleLtMutex;
    PleDeviceState gPleLtStates[64];

    bool RunPleLtHalf(int device, int outCols, int rows, int inCols,
                      const half *weight, const half *input, half *output,
                      void *ws, size_t wsBytes, cudaStream_t stream) {
        if (device < 0 || device >= 64) return false;
        cublasLtHandle_t lt = nullptr;
        PleLtPlan plan{};
        {
            std::lock_guard<std::mutex> lock(gPleLtMutex);
            auto &st = gPleLtStates[device];
            if (!st.lt && cublasLtCreate(&st.lt) != CUBLAS_STATUS_SUCCESS) return false;
            lt = st.lt;
            PleLtPlanKey key{outCols, rows, inCols};
            auto it = st.plans.find(key);
            if (it == st.plans.end()) {
                PleLtPlan p{};
                cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_16F, CUDA_R_16F) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_16F, inCols, outCols, inCols) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_16F, inCols, rows, inCols) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_16F, outCols, rows, outCols) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes));
                        cublasLtMatmulHeuristicResult_t res[12]{};
                        int found = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(lt, p.desc, p.lA, p.lB, p.lC, p.lC, pref, 12, res, &found) == CUBLAS_STATUS_SUCCESS &&
                            found > 0) {
                            const half a1 = __float2half_rn(1.0f), b0 = __float2half_rn(0.0f);
                            float bestMs = 1e30f;
                            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                            const bool canTime = (found > 1) && (rows >= 2048) &&
                                                 !Q4CudaGraphIsCapturingFast() &&
                                                 cudaEventCreate(&ev0) == cudaSuccess &&
                                                 cudaEventCreate(&ev1) == cudaSuccess;
                            for (int i = 0; i < found; ++i) {
                                if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsBytes) continue;
                                if (!p.valid) { p.algo = res[i].algo; p.valid = true; }
                                if (!canTime) break;
                                if (cublasLtMatmul(lt, p.desc, &a1, weight, p.lA, input, p.lB, &b0,
                                                   output, p.lC, output, p.lC, &res[i].algo, ws, wsBytes, stream) != CUBLAS_STATUS_SUCCESS)
                                    continue;
                                cudaEventRecord(ev0, stream);
                                for (int r = 0; r < 3; ++r) {
                                    cublasLtMatmul(lt, p.desc, &a1, weight, p.lA, input, p.lB, &b0,
                                                   output, p.lC, output, p.lC, &res[i].algo, ws, wsBytes, stream);
                                }
                                cudaEventRecord(ev1, stream);
                                if (cudaEventSynchronize(ev1) == cudaSuccess) {
                                    float ms = 0.0f;
                                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < bestMs) {
                                        bestMs = ms;
                                        p.algo = res[i].algo;
                                        p.valid = true;
                                    }
                                }
                            }
                            if (ev0) cudaEventDestroy(ev0);
                            if (ev1) cudaEventDestroy(ev1);
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
                if (!p.valid) {
                    if (p.desc) cublasLtMatmulDescDestroy(p.desc);
                    if (p.lA) cublasLtMatrixLayoutDestroy(p.lA);
                    if (p.lB) cublasLtMatrixLayoutDestroy(p.lB);
                    if (p.lC) cublasLtMatrixLayoutDestroy(p.lC);
                    return false;
                }
                it = st.plans.emplace(key, p).first;
            }
            plan = it->second;
        }
        const half alpha = __float2half_rn(1.0f), beta = __float2half_rn(0.0f);
        return cublasLtMatmul(lt, plan.desc, &alpha, weight, plan.lA, input, plan.lB, &beta,
                              output, plan.lC, output, plan.lC, &plan.algo, ws, wsBytes, stream) == CUBLAS_STATUS_SUCCESS;
    }
}

bool q4core::qwen4::TryFusedPlePrefillInplace(
        const Data &embedding, Data &hyperResidual,
        Data &keyProjWeight, Data &valueProjWeight,
        const Data &normKeyWeight, const Data &normQueryWeight, const Data &normConvWeight,
        const Data &convWeight, const Data &historyIn, Data &historyOut,
        int hcCount, int convKernel, int dilation, float eps) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    if (!q4core::FastQ4FixedPrefillCapture() && Q4CudaGraphIsCapturingFast()) return false;
    if (hcCount != 4 || convKernel != 4 || dilation <= 0) return false;
    if (embedding.dataDevice != DataDevice::CUDA || hyperResidual.dataDevice != DataDevice::CUDA ||
        keyProjWeight.dataDevice != DataDevice::CUDA || valueProjWeight.dataDevice != DataDevice::CUDA ||
        normKeyWeight.dataDevice != DataDevice::CUDA || normQueryWeight.dataDevice != DataDevice::CUDA ||
        normConvWeight.dataDevice != DataDevice::CUDA || convWeight.dataDevice != DataDevice::CUDA ||
        historyIn.dataDevice != DataDevice::CUDA || historyOut.dataDevice != DataDevice::CUDA)
        return false;
    const bool embIsHalf = (embedding.dataType == DataType::FLOAT16);
    const bool fp8 = embIsHalf && Q4CudaCanUnpackBlockFp8LinearWeight(keyProjWeight) &&
                     Q4CudaCanUnpackBlockFp8LinearWeight(valueProjWeight);
    if ((!embIsHalf && embedding.dataType != DataType::FLOAT32) || hyperResidual.dataType != DataType::FLOAT32 ||
        (!fp8 && (keyProjWeight.dataType != DataType::FLOAT16 || valueProjWeight.dataType != DataType::FLOAT16)) ||
        normKeyWeight.dataType != DataType::FLOAT32 || normQueryWeight.dataType != DataType::FLOAT32 ||
        normConvWeight.dataType != DataType::FLOAT32 || convWeight.dataType != DataType::FLOAT32 ||
        historyIn.dataType != DataType::FLOAT32 || historyOut.dataType != DataType::FLOAT32)
        return false;
    if (embedding.dims.size() != 3 || hyperResidual.dims.size() != 3 ||
        embedding.dims[0] != 1 || hyperResidual.dims[0] != 1 ||
        embedding.dims[1] < 2 || embedding.dims[1] != hyperResidual.dims[1])
        return false;

    const int rows = embedding.dims[1];
    const int embedDim = embedding.dims[2];
    const int channels = hyperResidual.dims[2];
    const int groupChannels = channels / hcCount;
    const int historyLength = (convKernel - 1) * dilation;
    const int tailRows = rows % HyperPrefillTileRows;
    if (fp8 && tailRows > 0 && tailRows < 16) return false; // Keep the small-row FP32 projection.
    if (groupChannels != 2048 || channels != hcCount * groupChannels || embedDim <= 0 || (embedDim & 7) != 0)
        return false;
    if (keyProjWeight.dims != std::vector<int>({channels, embedDim}) ||
        valueProjWeight.dims != std::vector<int>({groupChannels, embedDim}) ||
        normKeyWeight.Count(0) != (uint64_t)channels ||
        normQueryWeight.Count(0) != (uint64_t)channels ||
        normConvWeight.Count(0) != (uint64_t)channels ||
        convWeight.Count(0) != (uint64_t)channels * convKernel ||
        historyIn.dims != std::vector<int>({historyLength, channels}) ||
        historyOut.dims != std::vector<int>({historyLength, channels}))
        return false;

    auto aligned16 = [](const void *p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (!aligned16(embedding.cudaData) || !aligned16(hyperResidual.cudaData) ||
        !aligned16(keyProjWeight.cudaData) || !aligned16(valueProjWeight.cudaData) ||
        !aligned16(normKeyWeight.cudaData) || !aligned16(normQueryWeight.cudaData) ||
        !aligned16(normConvWeight.cudaData) || !aligned16(convWeight.cudaData) ||
        !aligned16(historyIn.cudaData) || !aligned16(historyOut.cudaData))
        return false;

    const int device = Q4CudaGetDevice();
    constexpr int kGemmTile = 4096;
    constexpr int kFuseSubTile = 512;
    const int maxGemmTile = std::min(rows, kGemmTile);
    const int maxSubTile = std::min(rows, kFuseSubTile);
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    const size_t embHalfBytes = embIsHalf ? 0 : align256(size_t(maxGemmTile) * embedDim * sizeof(half));
    const size_t keyHalfBytes = align256(size_t(maxGemmTile) * channels * sizeof(half));
    const size_t valHalfBytes = align256(size_t(maxGemmTile) * groupChannels * sizeof(half));
    const size_t probBytes = align256(size_t(maxSubTile) * hcCount * sizeof(float));
    const size_t normBytes = align256(size_t(maxSubTile) * channels * sizeof(float));
    const size_t histBytes = align256(size_t(historyLength) * channels * sizeof(float));
    constexpr size_t ltWsBytes = 16 * 1024 * 1024;
    // Reuse the Lt workspace for one block-aligned FP8 weight panel.
    const int panelRows = (ltWsBytes / (sizeof(half) * size_t(embedDim))) / 128 * 128;
    if (fp8 && panelRows == 0) return false;
    const int numGemmTiles = (rows + kGemmTile - 1) / kGemmTile;
    int totalSubTiles = 0;
    for (int t = 0; t < numGemmTiles; ++t) {
        const int cnt = std::min(kGemmTile, rows - t * kGemmTile);
        totalSubTiles += (cnt + kFuseSubTile - 1) / kFuseSubTile;
    }
    const size_t tmpHistCount = (totalSubTiles > 1) ? 2 : 0;
    const size_t totalBytes = embHalfBytes + keyHalfBytes + valHalfBytes +
                              probBytes + normBytes + tmpHistCount * histBytes + ltWsBytes;

    void *wsRaw = nullptr;
    if (Q4CudaTryMalloc(&wsRaw, totalBytes) != FASTQ4_CUDA_TRY_MALLOC_SUCCESS || wsRaw == nullptr)
        return false;
    struct WsGuard {
        void *p;
        ~WsGuard() { if (p) Q4CudaFree(p); }
    } wsGuard{wsRaw};

    uint8_t *cur = static_cast<uint8_t *>(wsRaw);
    half *embHalfScratch = embIsHalf ? nullptr : reinterpret_cast<half *>(cur); cur += embHalfBytes;
    half *keyHalf = reinterpret_cast<half *>(cur); cur += keyHalfBytes;
    half *valHalf = reinterpret_cast<half *>(cur); cur += valHalfBytes;
    float *probBuf = reinterpret_cast<float *>(cur); cur += probBytes;
    float *normalized = reinterpret_cast<float *>(cur); cur += normBytes;
    float *histTmp[2] = {nullptr, nullptr};
    for (size_t i = 0; i < tmpHistCount; ++i) {
        histTmp[i] = reinterpret_cast<float *>(cur);
        cur += histBytes;
    }
    void *ltWs = cur;

    cudaStream_t stream = cudaStreamPerThread;
    const float *embBaseF32 = embIsHalf ? nullptr : static_cast<const float *>(embedding.cudaData);
    const half *embBaseF16 = embIsHalf ? static_cast<const half *>(embedding.cudaData) : nullptr;
    float *hyperBase = static_cast<float *>(hyperResidual.cudaData);
    const half *keyW = static_cast<const half *>(keyProjWeight.cudaData);
    const half *valW = static_cast<const half *>(valueProjWeight.cudaData);
    const float *nkW = static_cast<const float *>(normKeyWeight.cudaData);
    const float *nqW = static_cast<const float *>(normQueryWeight.cudaData);
    const float *ncW = static_cast<const float *>(normConvWeight.cudaData);
    const float *convW = static_cast<const float *>(convWeight.cudaData);
    const float *origHist = static_cast<const float *>(historyIn.cudaData);
    float *finalHist = static_cast<float *>(historyOut.cudaData);

    int subIdx = 0;
    for (int t = 0; t < numGemmTiles; ++t) {
        const int first = t * kGemmTile;
        const int cnt = std::min(kGemmTile, rows - first);

        const half *embTileHalf = nullptr;
        if (embIsHalf) {
            embTileHalf = embBaseF16 + size_t(first) * embedDim;
        } else {
            const int totalVec4 = (cnt * embedDim) >> 2;
            Qwen4PleFloat2HalfVec4Kernel<<<(totalVec4 + 255) / 256, 256, 0, stream>>>(
                embBaseF32 + size_t(first) * embedDim, embHalfScratch, totalVec4);
            embTileHalf = embHalfScratch;
        }

        if (fp8) {
            auto project = [&](Data &weight, half *dst) {
                const int cols = weight.dims[0];
                const half alpha = __float2half_rn(256.f), beta = __float2half_rn(0.f);
                for (int col = 0; col < cols; col += panelRows) {
                    const int panel = std::min(panelRows, cols - col);
                    Q4CudaUnpackBlockFp8LinearWeight(weight, col, panel, ltWs);
                    const auto status = cublasGemmEx(getQ4CublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                        panel, cnt, embedDim, &alpha, ltWs, CUDA_R_16F, embedDim, embTileHalf, CUDA_R_16F,
                        embedDim, &beta, dst + col, CUDA_R_16F, cols, CUDA_R_16F, CUBLAS_GEMM_DEFAULT);
                    Q4Check(status == CUBLAS_STATUS_SUCCESS, "Qwen FP8 PLE prefill GEMM failed.");
                }
            };
            project(keyProjWeight, keyHalf);
            project(valueProjWeight, valHalf);
        } else if (!RunPleLtHalf(device, channels, cnt, embedDim, keyW, embTileHalf, keyHalf, ltWs, ltWsBytes, stream) ||
            !RunPleLtHalf(device, groupChannels, cnt, embedDim, valW, embTileHalf, valHalf, ltWs, ltWsBytes, stream)) {
            Q4Check(t == 0, "Fused PLE cuBLASLt failed mid-sequence.");
            return false;
        }

        for (int subOff = 0; subOff < cnt; subOff += kFuseSubTile) {
            const int sub = std::min(kFuseSubTile, cnt - subOff);
            const float *curHist = (subIdx == 0) ? origHist : histTmp[(subIdx - 1) & 1];
            float *nxtHist = (subIdx + 1 == totalSubTiles) ? finalHist : histTmp[subIdx & 1];

            const half *kSub = keyHalf + size_t(subOff) * channels;
            const half *vSub = valHalf + size_t(subOff) * groupChannels;
            float *hyperSub = hyperBase + size_t(first + subOff) * channels;

            Qwen4PleFusedNormGateNorm2048Kernel<<<sub * hcCount, 256, 0, stream>>>(
                kSub, hyperSub, vSub, nkW, nqW, ncW, probBuf, normalized, sub, hcCount, eps);

            const int C4 = channels >> 2;
            const int chainsPerD = (sub + dilation - 1) / dilation;
            const int chunksPerD = (chainsPerD + 7) / 8;
            dim3 convGrid((C4 + 255) / 256, dilation * chunksPerD);
            Qwen4PleCausalConv4AddInplaceVec4Kernel<<<convGrid, 256, 0, stream>>>(
                normalized, vSub, probBuf, convW, curHist, hyperSub,
                sub, channels, groupChannels, hcCount, dilation, historyLength);

            const uint64_t histTotal = uint64_t(historyLength) * channels;
            const int histBlocks = std::min<uint64_t>(1024, (histTotal + 255) / 256);
            Qwen4PLEUpdateHistoryKernel<<<histBlocks, 256, 0, stream>>>(
                normalized, curHist, nxtHist, histTotal, sub, channels, historyLength);
            ++subIdx;
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool Q4CudaQwen4HyperMix(
        const q4core::Data &normalized,
        const q4core::Data &mixLogits,
        q4core::Data &output, int groups) {
    if (normalized.dataDevice != q4core::DataDevice::CUDA ||
        mixLogits.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        normalized.cudaData == nullptr || mixLogits.cudaData == nullptr ||
        output.cudaData == nullptr || normalized.dims.empty() || groups <= 0 ||
        normalized.dims != mixLogits.dims ||
        normalized.dims.back() % groups != 0 ||
        output.dataType != normalized.dataType ||
        !Qwen4CudaActivationType(normalized.dataType) ||
        !Qwen4CudaActivationType(mixLogits.dataType)) {
        return false;
    }
    const int outputChannels = normalized.dims.back() / groups;
    const uint64_t count = normalized.Count(0) / groups;
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (normalized.dataType == q4core::DataType::FLOAT32) {
        if (mixLogits.dataType == q4core::DataType::FLOAT32) {
            Qwen4LaunchHyperMix<float, float>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else if (mixLogits.dataType == q4core::DataType::FLOAT16) {
            Qwen4LaunchHyperMix<float, half>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else {
            Qwen4LaunchHyperMix<float, __nv_bfloat16>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        }
    } else if (normalized.dataType == q4core::DataType::FLOAT16) {
        if (mixLogits.dataType == q4core::DataType::FLOAT32) {
            Qwen4LaunchHyperMix<half, float>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else if (mixLogits.dataType == q4core::DataType::FLOAT16) {
            Qwen4LaunchHyperMix<half, half>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else {
            Qwen4LaunchHyperMix<half, __nv_bfloat16>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        }
    } else {
        if (mixLogits.dataType == q4core::DataType::FLOAT32) {
            Qwen4LaunchHyperMix<__nv_bfloat16, float>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else if (mixLogits.dataType == q4core::DataType::FLOAT16) {
            Qwen4LaunchHyperMix<__nv_bfloat16, half>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else {
            Qwen4LaunchHyperMix<__nv_bfloat16, __nv_bfloat16>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4HyperMixPromotedFloatLogits(
        const q4core::Data &normalized,
        const q4core::Data &mixLogits,
        q4core::Data &output, int groups) {
    if (normalized.dataDevice != q4core::DataDevice::CUDA ||
        mixLogits.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        normalized.dataType != q4core::DataType::FLOAT32 ||
        mixLogits.dataType != q4core::DataType::FLOAT16 ||
        (output.dataType != q4core::FLOAT32 && output.dataType != q4core::FLOAT16) ||
        normalized.cudaData == nullptr || mixLogits.cudaData == nullptr ||
        output.cudaData == nullptr || normalized.dims.empty() || groups <= 0 ||
        normalized.dims != mixLogits.dims ||
        normalized.dims.back() % groups != 0 || output.Count(0) != normalized.Count(0) / groups) {
        return false;
    }
    const int outputChannels = normalized.dims.back() / groups;
    const uint64_t count = normalized.Count(0) / groups;
    constexpr int threads = 256;
    auto launch = [&](auto *dst) {
        if (groups == 4 && count >= 65536) {
            if (const float *table = Qwen4PromotedSigmoidTable()) {
                const uint64_t rows = count / outputChannels;
                if (rows >= 32 && outputChannels % 4 == 0 &&
                    (reinterpret_cast<uintptr_t>(normalized.cudaData) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(mixLogits.cudaData) & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(dst) & (4 * sizeof(*dst) - 1)) == 0) {
                    constexpr int blockSize = 128;
                    const int vectors = outputChannels / 4;
                    const dim3 grid((vectors + blockSize - 1) / blockSize, std::min<uint64_t>(rows, 65535));
                    Qwen4HyperMixVector<<<grid, blockSize, 0, cudaStreamPerThread>>>(
                        static_cast<const float4 *>(normalized.cudaData), static_cast<const ushort4 *>(mixLogits.cudaData),
                        dst, table, vectors, rows);
                    return;
                }
                Qwen4HyperMixTable<<<(count + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const half*)mixLogits.cudaData,
                    dst, table, count, outputChannels);
                return;
            }
        }
        if (groups == 4) {
            const int itemsPerBlock = threads / groups;
            const int blocks = (int)((count + itemsPerBlock - 1) /
                                     itemsPerBlock);
            Qwen4HyperMixFourGroupPromotedFloatKernel<half><<<
                blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)normalized.cudaData,
                (const half*)mixLogits.cudaData,
                dst, count, outputChannels);
        } else {
            const int blocks = (int)((count + threads - 1) / threads);
            Qwen4HyperMixPromotedFloatKernel<half><<<
                blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)normalized.cudaData,
                (const half*)mixLogits.cudaData,
                dst, count, groups, outputChannels);
        }
    };
    if (output.dataType == q4core::FLOAT16) launch(static_cast<half *>(output.cudaData));
    else launch(static_cast<float *>(output.cudaData));
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4HyperPrepare(
        const q4core::Data &input,
        q4core::Data &activated, int groups) {
    if (input.dataDevice != q4core::DataDevice::CUDA ||
        activated.dataDevice != q4core::DataDevice::CUDA ||
        input.cudaData == nullptr || activated.cudaData == nullptr ||
        input.dims.empty() || groups <= 0 ||
        input.dataType != activated.dataType ||
        !Qwen4CudaActivationType(input.dataType)) {
        return false;
    }
    const uint64_t count = input.Count(0);
    if (activated.Count(0) != count) {
        return false;
    }
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Qwen4HyperPrepareKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)input.cudaData, (float*)activated.cudaData,
            count, groups);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Qwen4HyperPrepareKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)input.cudaData, (half*)activated.cudaData,
            count, groups);
    } else {
        Qwen4HyperPrepareKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)input.cudaData,
            (__nv_bfloat16*)activated.cudaData,
            count, groups);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4HyperInject(
        const q4core::Data &input, q4core::Data &output, int groups) {
    if (input.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        input.dims.empty() || groups <= 0 || input.dims.back() != groups ||
        input.dataType != output.dataType ||
        !Qwen4CudaActivationType(input.dataType)) {
        return false;
    }
    const uint64_t count = input.Count(0);
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (input.dataType == q4core::DataType::FLOAT32) {
        Qwen4HyperInjectKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)input.cudaData, (float*)output.cudaData,
            count, groups);
    } else if (input.dataType == q4core::DataType::FLOAT16) {
        Qwen4HyperInjectKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)input.cudaData, (half*)output.cudaData,
            count, groups);
    } else {
        Qwen4HyperInjectKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)input.cudaData,
            (__nv_bfloat16*)output.cudaData, count, groups);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4HyperCombine(
        const q4core::Data &hyperInput,
        const q4core::Data &blockOutput,
        const q4core::Data &injection,
        q4core::Data &output, int groups) {
    if (hyperInput.dataDevice != q4core::DataDevice::CUDA ||
        blockOutput.dataDevice != q4core::DataDevice::CUDA ||
        injection.dataDevice != q4core::DataDevice::CUDA ||
        output.dataDevice != q4core::DataDevice::CUDA ||
        hyperInput.cudaData == nullptr || blockOutput.cudaData == nullptr ||
        injection.cudaData == nullptr || output.cudaData == nullptr ||
        hyperInput.dims.empty() || groups <= 0 ||
        hyperInput.dims.back() % groups != 0 ||
        hyperInput.dataType != output.dataType ||
        !Qwen4CudaActivationType(hyperInput.dataType) ||
        !Qwen4CudaActivationType(blockOutput.dataType) ||
        !Qwen4CudaActivationType(injection.dataType)) {
        return false;
    }
    const int blockChannels = hyperInput.dims.back() / groups;
    const int rows = (int)(hyperInput.Count(0) / hyperInput.dims.back());
    if (blockOutput.Count(0) != (uint64_t)rows * blockChannels ||
        injection.Count(0) != (uint64_t)rows * groups) {
        return false;
    }
    const uint64_t count = hyperInput.Count(0);
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (hyperInput.dataType == q4core::DataType::FLOAT32) {
        const bool canVec4 =
            (blockChannels % 4 == 0) &&
            injection.dataType == q4core::DataType::FLOAT32 &&
            (blockOutput.dataType == q4core::DataType::FLOAT32 ||
             blockOutput.dataType == q4core::DataType::FLOAT16) &&
            ((reinterpret_cast<uintptr_t>(hyperInput.cudaData) |
              reinterpret_cast<uintptr_t>(output.cudaData) |
              reinterpret_cast<uintptr_t>(blockOutput.cudaData)) & 15u) == 0u;
        if (canVec4) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
            q4_moe_soa_sm75::CapturedReduction reduction;
            if (groups == 4 && blockChannels == 2048 && blockOutput.dataType == q4core::FLOAT32 &&
                Q4CudaRuntimeArch() == 75 && reduction.match(blockOutput.cudaData, rows)) {
                // The temporary slice buffer may have been recycled for the residual.
                auto overlaps = [&](const void *ptr, size_t bytes) {
                    const auto dst = uintptr_t(output.cudaData), src = uintptr_t(ptr);
                    return dst < src + bytes && src < dst + count * sizeof(float);
                };
                if (!overlaps(reduction.input.partials, rows * 64 * 2048 * sizeof(float)) &&
                    !overlaps(reduction.input.indices, rows * 8 * sizeof(int32_t)) &&
                    reduction.replace(Qwen4MoeHyperCombineKernel, dim3(64, rows), dim3(32, 8),
                        reduction.input, hyperInput.cudaData, injection.cudaData, output.cudaData)) return true;
            }
#endif
            const int blockChannels4 = blockChannels / 4;
            const uint64_t totalVecs = (uint64_t)rows * (uint64_t)blockChannels4;
            const int vecBlocks = (int)((totalVecs + threads - 1) / threads);
            Qwen4HyperCombineFp32Vec4Kernel<<<vecBlocks, threads, 0, cudaStreamPerThread>>>(
                (const float4*)hyperInput.cudaData,
                blockOutput.cudaData, (int)blockOutput.dataType,
                (const float*)injection.cudaData,
                (float4*)output.cudaData, (uint64_t)rows, groups, blockChannels4);
        } else {
            Qwen4HyperCombineKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)hyperInput.cudaData,
                blockOutput.cudaData, (int)blockOutput.dataType,
                injection.cudaData, (int)injection.dataType,
                (float*)output.cudaData, count, groups, blockChannels);
        }
    } else if (hyperInput.dataType == q4core::DataType::FLOAT16) {
        Qwen4HyperCombineKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (half*)output.cudaData, count, groups, blockChannels);
    } else {
        Qwen4HyperCombineKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (__nv_bfloat16*)output.cudaData, count, groups,
            blockChannels);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4HyperCombineRMSNorm(
        const q4core::Data &hyperInput,
        const q4core::Data &blockOutput,
        const q4core::Data &injection,
        const q4core::Data &normWeight,
        q4core::Data &residual,
        q4core::Data &normalized,
        float eps, int groups,
        q4core::Data *normalizedStorage) {
    if (hyperInput.dataDevice != q4core::DataDevice::CUDA ||
        blockOutput.dataDevice != q4core::DataDevice::CUDA ||
        injection.dataDevice != q4core::DataDevice::CUDA ||
        normWeight.dataDevice != q4core::DataDevice::CUDA ||
        residual.dataDevice != q4core::DataDevice::CUDA ||
        normalized.dataDevice != q4core::DataDevice::CUDA ||
        hyperInput.cudaData == nullptr || blockOutput.cudaData == nullptr ||
        injection.cudaData == nullptr || normWeight.cudaData == nullptr ||
        residual.cudaData == nullptr || normalized.cudaData == nullptr ||
        hyperInput.dims.empty() || groups <= 0 ||
        hyperInput.dims.back() % groups != 0 ||
        hyperInput.dataType != residual.dataType ||
        hyperInput.dataType != normalized.dataType ||
        residual.dims != hyperInput.dims ||
        normalized.dims != hyperInput.dims ||
        (normalizedStorage != nullptr &&
         (normalizedStorage->dataDevice != q4core::DataDevice::CUDA ||
          normalizedStorage->cudaData == nullptr ||
          normalizedStorage->dims != hyperInput.dims ||
          !Qwen4CudaActivationType(normalizedStorage->dataType))) ||
        normWeight.dataType != q4core::DataType::FLOAT32 ||
        !Qwen4CudaActivationType(hyperInput.dataType) ||
        !Qwen4CudaActivationType(blockOutput.dataType) ||
        !Qwen4CudaActivationType(injection.dataType)) {
        return false;
    }
    const int groupChannels = hyperInput.dims.back() / groups;
    const int rows = (int)(hyperInput.Count(0) / hyperInput.dims.back());
    if (blockOutput.Count(0) != (uint64_t)rows * groupChannels ||
        injection.Count(0) != (uint64_t)rows * groups ||
        normWeight.Count(0) != (uint64_t)hyperInput.dims.back()) {
        return false;
    }

    constexpr int threads = 512;
    const int blocks = rows * groups;
    void *storageData = normalizedStorage == nullptr
        ? nullptr : normalizedStorage->cudaData;
    const int storageType = normalizedStorage == nullptr
        ? (int)q4core::DataType::FLOAT16
        : (int)normalizedStorage->dataType;
    if (hyperInput.dataType == q4core::DataType::FLOAT32) {
        auto launch = [&](auto tiles) {
            constexpr int TILES = decltype(tiles)::value;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if constexpr (TILES > 0) {
                if (rows >= 1 && rows <= 8 && Q4CudaRuntimeArch() >= 90) {
                    static thread_local int prevDev = -1;
                    static thread_local bool pdlOk = false;
                    const int dev = Q4CudaGetDevice();
                    if (dev != prevDev) {
                        cudaFuncAttributes attr{};
                        auto rc = cudaFuncGetAttributes(&attr, Qwen4HyperCombineRMSNormKernel<float, threads, TILES, true>);
                        pdlOk = (rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90);
                        if (rc != cudaSuccess) cudaGetLastError();
                        prevDev = dev;
                    }
                    if (pdlOk) {
                        cudaLaunchAttribute attr{};
                        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                        attr.val.programmaticStreamSerializationAllowed = 1;
                        cudaLaunchConfig_t cfg{};
                        cfg.gridDim = dim3(blocks);
                        cfg.blockDim = dim3(threads);
                        cfg.dynamicSmemBytes = 0;
                        cfg.stream = cudaStreamPerThread;
                        cfg.attrs = &attr;
                        cfg.numAttrs = 1;
                        if (cudaLaunchKernelEx(&cfg, Qwen4HyperCombineRMSNormKernel<float, threads, TILES, true>,
                                (const float*)hyperInput.cudaData,
                                blockOutput.cudaData, (int)blockOutput.dataType,
                                injection.cudaData, (int)injection.dataType,
                                (const float*)normWeight.cudaData,
                                (float*)residual.cudaData, (float*)normalized.cudaData,
                                storageData, storageType,
                                rows, groups, groupChannels, eps) == cudaSuccess) {
                            return;
                        }
                    }
                }
            }
#endif
            Qwen4HyperCombineRMSNormKernel<float, threads, TILES, false><<<
                blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)hyperInput.cudaData,
                blockOutput.cudaData, (int)blockOutput.dataType,
                injection.cudaData, (int)injection.dataType,
                (const float*)normWeight.cudaData,
                (float*)residual.cudaData, (float*)normalized.cudaData,
                storageData, storageType,
                rows, groups, groupChannels, eps);
        };
        // Keep each thread's residual in registers through the RMS reduction.
        // Emit its FP16 projection view from the same FP32 normalized values.
        if (rows >= 1 && groupChannels % 4 == 0 && groupChannels <= 2 * 4 * threads &&
            (!storageData || storageType == int(q4core::FLOAT16)))
            launch(std::integral_constant<int, 2>{});
        else launch(std::integral_constant<int, 0>{});
    } else if (hyperInput.dataType == q4core::DataType::FLOAT16) {
        Qwen4HyperCombineRMSNormKernel<half, threads><<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (const float*)normWeight.cudaData,
            (half*)residual.cudaData, (half*)normalized.cudaData,
            storageData, storageType,
            rows, groups, groupChannels, eps);
    } else {
        Qwen4HyperCombineRMSNormKernel<__nv_bfloat16, threads><<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (const float*)normWeight.cudaData,
            (__nv_bfloat16*)residual.cudaData,
            (__nv_bfloat16*)normalized.cudaData,
            storageData, storageType,
            rows, groups, groupChannels, eps);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace q4core::qwen4 {
bool TryFactoredNorm(const Data &input, const Data &block, const Data &injection, const Data &weight,
                     int groups, float eps, Data &residual, Data &scales, Data &projection, const void *peerBlock) {
    constexpr int threads = 512, tiles = 2;
    if (&input == &residual && (input.isFake || input.cudaDataBorrowed || !input.cudaData ||
        input.expansionBytes < input.GetBytes())) return false;
    if (groups != 4 || input.dims.empty() || input.dims.back() <= 0 ||
        input.dims.back() % (4 * groups) || input.dataType != FLOAT32 || weight.dataType != FLOAT32 ||
        !Qwen4CudaActivationType(block.dataType) || !Qwen4CudaActivationType(injection.dataType) ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds.front() != Q4CudaGetDevice()) return false;
    const int width = input.dims.back() / groups;
    const auto n = input.Count(0) / input.dims.back();
    if (n < 32 || n > INT_MAX / groups || width > tiles * threads * 4 ||
        block.Count(0) != n * width || injection.Count(0) != n * groups ||
        weight.Count(0) != size_t(input.dims.back())) return false;
    for (const Data *tensor : {&input, &block, &injection, &weight})
        if (!DenseOn(*tensor, input.dataDeviceIds) || uintptr_t(tensor->cudaData) % 16) return false;
    const int device = input.dataDeviceIds.front(), rows = int(n);
    if (!PrepareOutput(residual, FLOAT32, input.dims, device) ||
        !PrepareOutput(scales, FLOAT32, {rows, groups}, device) ||
        !PrepareOutput(projection, FLOAT16, input.dims, device)) return false;
    if (peerBlock) {
        if (width != 2048 || block.dataType != FLOAT16 || injection.dataType != FLOAT32) return false;
        Qwen4PeerPrefillNorm<<<rows, threads, 0, cudaStreamPerThread>>>(
            static_cast<const float4 *>(input.cudaData), static_cast<const half2 *>(block.cudaData),
            static_cast<const half2 *>(peerBlock), static_cast<const float *>(injection.cudaData),
            static_cast<const float4 *>(weight.cudaData), static_cast<float4 *>(residual.cudaData),
            static_cast<float *>(scales.cudaData), static_cast<ushort4 *>(projection.cudaData), eps);
        return cudaGetLastError() == cudaSuccess;
    }
    auto launch = [&](auto *values) {
        Qwen4FactoredPrefillNorm<threads, tiles><<<rows * groups, threads, 0, cudaStreamPerThread>>>(
            static_cast<const float4 *>(input.cudaData), values, injection.cudaData, int(injection.dataType),
            static_cast<const float4 *>(weight.cudaData), static_cast<float4 *>(residual.cudaData),
            static_cast<float *>(scales.cudaData), static_cast<ushort4 *>(projection.cudaData), width / 4, groups, eps);
    };
    if (block.dataType == FLOAT32) launch(static_cast<const float *>(block.cudaData));
    else if (block.dataType == FLOAT16) launch(static_cast<const half *>(block.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(block.cudaData));
    Q4Check(cudaGetLastError() == cudaSuccess, "Qwen HC prefill normalization failed.");
    return true;
}

// Called after RunHyperMix has checked the shapes, layouts and output aliases.
bool TrySm75UpMix(const Data &residual, const Data &scales, const Data &weight,
                  const Data &lowRank, const Data &up, Data &mixed, void *peer) {
#if !defined(CUDA_NO_TENSOR_CORE)
    const int rows = scales.dims[0];
    if (rows < 512 || mixed.dataType != FLOAT16 ||
        lowRank.dims.back() != 256 || residual.dims.back() != 8192 ||
        (uintptr_t(residual.cudaData) | uintptr_t(weight.cudaData) | uintptr_t(lowRank.cudaData) |
         uintptr_t(up.cudaData) | uintptr_t(mixed.cudaData)) % 16 ||
        Q4CudaRuntimeArch() != 75) return false;
    const auto kind = GetSm75HcKind(up.cudaData, Q4CudaGetDevice());
    const bool packed = kind == Sm75HcKind::Up8192x256;
    if (!packed && (kind != Sm75HcKind::None || up.dataType != FLOAT16)) return false;
    bool arithmetic;
    const float *table = Qwen4PromotedSigmoidTable(&arithmetic);
    if (!table || !arithmetic) return false;
    auto launch = [&](auto q8, auto tiled) {
        constexpr bool quant = decltype(q8)::value, repacked = decltype(tiled)::value;
        if (!Qwen4HasKernelImage<qwen4_sm75::UpMix<quant, repacked>, 75>()) return false;
        qwen4_sm75::UpMix<quant, repacked><<<dim3(64, ((rows + 511) / 512) * 8), 128, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(lowRank.cudaData), static_cast<const uint4 *>(up.cudaData),
            static_cast<const float4 *>(residual.cudaData), static_cast<const float *>(scales.cudaData),
            static_cast<const float4 *>(weight.cudaData), table, static_cast<ushort4 *>(mixed.cudaData), rows,
            static_cast<ushort4 *>(peer));
        return true;
    };
    if (!(up.dataType == DATA_GGUF_FORMAT ? launch(std::true_type{}, std::true_type{})
        : packed ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{}))) return false;
    Q4Check(cudaGetLastError() == cudaSuccess, "Qwen HC up projection and mix failed.");
    return true;
#else
    return false;
#endif
}

bool FinishFactoredMix(const Data &residual, const Data &scales, const Data &weight, const Data &logits,
                       int groups, Data &mixed) {
    bool arithmetic;
    const float *table = Qwen4PromotedSigmoidTable(&arithmetic);
    const int vectors = residual.dims.back() / (4 * groups), rows = scales.dims[0];
    constexpr int threads = 128;
    auto launch = [&](auto fast, auto *out) {
        using Out = std::remove_pointer_t<decltype(out)>;
        Qwen4HyperMixVector<Out, true, decltype(fast)::value><<<
            dim3((vectors + threads - 1) / threads, std::min(rows, 65535)), threads, 0, cudaStreamPerThread>>>(
            static_cast<const float4 *>(residual.cudaData), static_cast<const ushort4 *>(logits.cudaData),
            out, table, vectors, rows, static_cast<const float *>(scales.cudaData),
            static_cast<const float4 *>(weight.cudaData));
    };
    auto dispatch = [&](auto *out) {
        if (!table) launch(std::integral_constant<Qwen4Gate, Qwen4Gate::Promoted>{}, out);
        else if (arithmetic) launch(std::integral_constant<Qwen4Gate, Qwen4Gate::Arithmetic>{}, out);
        else launch(std::integral_constant<Qwen4Gate, Qwen4Gate::Table>{}, out);
    };
    if (mixed.dataType == FLOAT16) dispatch(static_cast<half *>(mixed.cudaData));
    else if (mixed.dataType == FLOAT32) dispatch(static_cast<float *>(mixed.cudaData));
    else return false;
    return cudaGetLastError() == cudaSuccess;
}
}

bool q4core::qwen4::TryPlePrefillGateNorm(const Data &key, const Data &query, const Data &value,
        Data &normWeight, Data &gated, Data &normalized, int groups, float eps) {
    if (groups != 4 || key.dims.size() != 3 || key.dims[0] != 1 || key.dims[1] < 128 ||
        key.dims[1] > 65535 || key.dims[2] != groups * 2048 || query.dims != key.dims ||
        value.dims.size() != 3 || value.dims[0] != 1 || value.dims[1] != key.dims[1] || value.dims[2] != 2048 ||
        normWeight.Count(0) != size_t(groups * 2048) ||
        normWeight.dataType != FLOAT32 || key.dataType != FLOAT32 || query.dataType != FLOAT32 || value.dataType != FLOAT32 ||
        q4core::kernels::Enabled() || Q4CudaRuntimeArch() != 75 ||
        (!q4core::FastQ4FixedPrefillCapture() && Q4CudaGraphIsCapturingFast())) return false;
    const int device = Q4CudaGetDevice();
    for (const Data *t : {&key, &query, &value}) {
        if (!Qwen4AttentionCudaData(*t, device) || (uintptr_t(t->cudaData) & 15)) return false;
    }
    normWeight.ToDevice(CUDA, key.dataDeviceIds);
    if (!Qwen4AttentionCudaData(normWeight, device) || (uintptr_t(normWeight.cudaData) & 15)) return false;
    Qwen4AttentionAllocate(gated, key, key.dims, false);
    Qwen4AttentionAllocate(normalized, key, key.dims, false);
    Qwen4PLEGateKernel<float, 256, true, true><<<key.dims[1] * groups, 256, 0, cudaStreamPerThread>>>(
        (const float*)key.cudaData, (const float*)query.cudaData, (const float*)value.cudaData,
        (float*)gated.cudaData, key.dims[1], groups, 2048, (const float*)normWeight.cudaData,
        (float*)normalized.cudaData, eps);
    return cudaGetLastError() == cudaSuccess;
}

#include "strata-hyper-read.cuh"
#include "qwen4-hyper-read.cuh"

#include "qwen4-hc-prefill-sm89.cuh"

