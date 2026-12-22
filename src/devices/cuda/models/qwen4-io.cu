#include "devices/cuda/qwen4_ops.cuh"
#include "qwen4-device.cuh"
#include "devices/cuda/tensor_ops.cuh"

namespace {
    struct Fp8Lookup { float values[256]; };
    __global__ void DecodeFp8Lookup(const uint8_t *input, float *output, int count, Fp8Lookup lookup) {
        __shared__ float table[256];
        table[threadIdx.x] = lookup.values[threadIdx.x];
        __syncthreads();
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) output[i] = table[input[i]];
    }

    struct PageTableTile {
        static constexpr int capacity = 192;
        Q4PageTableEntry entries[capacity];
    };
    __global__ void WritePageTableEntries(PageTableTile tile, int count) {
        const int i = threadIdx.x;
        if (i < count) *tile.entries[i].destination = tile.entries[i].value;
    }
    template <typename IdT>
    __device__ __forceinline__ int Qwen4LoadTokenId(const IdT *ids, int row) {
        if constexpr (std::is_same_v<IdT, float>) {
            return (int)(ids[row] + 1e-9f);
        } else {
            return (int)ids[row];
        }
    }

    template <typename IdT = int32_t>
    __global__ __launch_bounds__(256)
    void Qwen4EmbedRepeatBf16ToFp32Kernel(
            const IdT * __restrict__ tokenIds,
            const uint16_t * __restrict__ embedTable,
            float * __restrict__ outHidden,
            int hiddenDim, int hcCount, int vocabSize) {
        const int row = blockIdx.x;
        const int tok = Qwen4LoadTokenId(tokenIds, row);
        const bool valid = tok >= 0 && tok < vocabSize;
        const uint16_t *src = valid ? (embedTable + (size_t)tok * hiddenDim) : nullptr;
        float *rowOut = outHidden + (size_t)row * hcCount * hiddenDim;
        if ((hiddenDim & 3) == 0 && (reinterpret_cast<uintptr_t>(embedTable) & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(outHidden) & 15) == 0) {
            for (int d = threadIdx.x * 4; d < hiddenDim; d += blockDim.x * 4) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src) {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(src + d);
                    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    v = make_float4(f0.x, f0.y, f1.x, f1.y);
                }
                for (int g = 0; g < hcCount; ++g) {
                    *reinterpret_cast<float4 *>(rowOut + (size_t)g * hiddenDim + d) = v;
                }
            }
        } else {
            for (int d = threadIdx.x; d < hiddenDim; d += blockDim.x) {
                float v = 0.0f;
                if (src) {
                    const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16 *>(src + d);
                    v = __bfloat162float(b);
                }
                for (int g = 0; g < hcCount; ++g) {
                    rowOut[(size_t)g * hiddenDim + d] = v;
                }
            }
        }
    }
}

namespace {
    template <typename IdT = int32_t>
    __global__ __launch_bounds__(256)
    void Qwen4EmbedRepeatFp32ToFp32Kernel(
            const IdT * __restrict__ tokenIds,
            const float * __restrict__ embedTable,
            float * __restrict__ outHidden,
            int hiddenDim, int hcCount, int vocabSize) {
        const int row = blockIdx.x;
        const int tok = Qwen4LoadTokenId(tokenIds, row);
        const bool valid = tok >= 0 && tok < vocabSize;
        const float *src = valid ? (embedTable + (size_t)tok * hiddenDim) : nullptr;
        float *rowOut = outHidden + (size_t)row * hcCount * hiddenDim;
        if ((hiddenDim & 3) == 0 && (reinterpret_cast<uintptr_t>(embedTable) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(outHidden) & 15) == 0) {
            for (int d = threadIdx.x * 4; d < hiddenDim; d += blockDim.x * 4) {
                float4 v = src ? *reinterpret_cast<const float4 *>(src + d)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int g = 0; g < hcCount; ++g) {
                    *reinterpret_cast<float4 *>(rowOut + (size_t)g * hiddenDim + d) = v;
                }
            }
        } else {
            for (int d = threadIdx.x; d < hiddenDim; d += blockDim.x) {
                float v = src ? src[d] : 0.0f;
                for (int g = 0; g < hcCount; ++g) {
                    rowOut[(size_t)g * hiddenDim + d] = v;
                }
            }
        }
    }

    template <typename IdT = int32_t>
    __global__ __launch_bounds__(256)
    void Qwen4EmbedRepeatFp16ToFp32Kernel(
            const IdT * __restrict__ tokenIds,
            const uint16_t * __restrict__ embedTable,
            float * __restrict__ outHidden,
            int hiddenDim, int hcCount, int vocabSize) {
        const int row = blockIdx.x;
        const int tok = Qwen4LoadTokenId(tokenIds, row);
        const bool valid = tok >= 0 && tok < vocabSize;
        const uint16_t *src = valid ? (embedTable + (size_t)tok * hiddenDim) : nullptr;
        float *rowOut = outHidden + (size_t)row * hcCount * hiddenDim;
        if ((hiddenDim & 3) == 0 && (reinterpret_cast<uintptr_t>(embedTable) & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(outHidden) & 15) == 0) {
            for (int d = threadIdx.x * 4; d < hiddenDim; d += blockDim.x * 4) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src) {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(src + d);
                    const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
                    const float2 f0 = __half22float2(h2[0]);
                    const float2 f1 = __half22float2(h2[1]);
                    v = make_float4(f0.x, f0.y, f1.x, f1.y);
                }
                for (int g = 0; g < hcCount; ++g) {
                    *reinterpret_cast<float4 *>(rowOut + (size_t)g * hiddenDim + d) = v;
                }
            }
        } else {
            for (int d = threadIdx.x; d < hiddenDim; d += blockDim.x) {
                float v = 0.0f;
                if (src) {
                    const __half h = *reinterpret_cast<const __half *>(src + d);
                    v = __half2float(h);
                }
                for (int g = 0; g < hcCount; ++g) {
                    rowOut[(size_t)g * hiddenDim + d] = v;
                }
            }
        }
    }
}

bool q4core::qwen4::RepeatDecodeEmbedding(const Data &ids, const Data &table, Data &hidden, int groups) {
    if (table.dataType == DATA_GGUF_FORMAT) return Q4CudaGGUFEmbeddingRepeat(ids, table, hidden, groups);
    const int rows = ids.Count(0), hiddenDim = table.dims[1];
    auto dispatch = [&](auto idTag) -> bool {
        using IdT = decltype(idTag);
        if (table.dataType == DataType::BFLOAT16) {
            Qwen4EmbedRepeatBf16ToFp32Kernel<IdT><<<rows, 256, 0, cudaStreamPerThread>>>(
                static_cast<const IdT *>(ids.cudaData), static_cast<const uint16_t *>(table.cudaData),
                static_cast<float *>(hidden.cudaData), hiddenDim, groups, table.dims[0]);
        } else if (table.dataType == DataType::FLOAT32) {
            Qwen4EmbedRepeatFp32ToFp32Kernel<IdT><<<rows, 256, 0, cudaStreamPerThread>>>(
                static_cast<const IdT *>(ids.cudaData), static_cast<const float *>(table.cudaData),
                static_cast<float *>(hidden.cudaData), hiddenDim, groups, table.dims[0]);
        } else if (table.dataType == DataType::FLOAT16) {
            Qwen4EmbedRepeatFp16ToFp32Kernel<IdT><<<rows, 256, 0, cudaStreamPerThread>>>(
                static_cast<const IdT *>(ids.cudaData), static_cast<const uint16_t *>(table.cudaData),
                static_cast<float *>(hidden.cudaData), hiddenDim, groups, table.dims[0]);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    if (ids.dataType == DataType::INT32) return dispatch(int32_t{});
    if (ids.dataType == DataType::FLOAT32) return dispatch(float{});
    return false;
}


namespace {
    struct Qwen4EosMaskRows {
        int ids[16];
        int count;
        uint32_t rowMask;
    };
    __global__ void Qwen4MaskEosLogitsKernel(
            float * __restrict__ logits, int rows, int vocab, Qwen4EosMaskRows spec) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = rows * spec.count;
        if (idx >= total) return;
        const int row = idx / spec.count;
        if (((spec.rowMask >> row) & 1u) == 0u) return;
        const int id = spec.ids[idx - row * spec.count];
        if (id >= 0 && id < vocab) {
            logits[(size_t)row * vocab + id] = -1.0e9f;
        }
    }
}

bool Q4CudaQwen4MaskEosLogits(
        float *logits, int rows, int vocab, const int *eosIds, int count, uint32_t rowMask) {
    if (!logits || rows <= 0 || vocab <= 0 || count <= 0 || rowMask == 0u) return true;
    if (!eosIds || count > 16 || rows > 32) return false;
    Qwen4EosMaskRows spec{};
    spec.count = count;
    spec.rowMask = rowMask;
    for (int i = 0; i < count; ++i) spec.ids[i] = eosIds[i];
    const int total = rows * count;
    Qwen4MaskEosLogitsKernel<<<(total + 31) / 32, 32, 0, cudaStreamPerThread>>>(logits, rows, vocab, spec);
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaDecodeFp8Lookup(const uint8_t *input, float *output, int count, const float *lookup) {
    if (!input || !output || count <= 0 || !lookup) return false;
    Fp8Lookup table;
    std::copy_n(lookup, 256, table.values);
    DecodeFp8Lookup<<<(count-1)/256+1,256,0,cudaStreamPerThread>>>(input, output, count, table);
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaWritePageTableEntries(const Q4PageTableEntry *entries, int count) {
    for (int first = 0; first < count; first += PageTableTile::capacity) {
        const int n = std::min(count-first, PageTableTile::capacity);
        PageTableTile tile{};
        std::copy_n(entries+first, n, tile.entries);
        WritePageTableEntries<<<1, PageTableTile::capacity, 0, cudaStreamPerThread>>>(tile, n);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}


namespace {
    template<bool DeviceTop>
    __global__ void Qwen4TopProbabilityKernel(
            const float *logits, float *output, int vocabulary, float maximum,
            const float *top) {
        if constexpr (DeviceTop) maximum = top[1];
        __shared__ float partial[32];
        float sum = 0.0f;
        float correction = 0.0f;
        // A large vocabulary can put hundreds of tiny terms after the
        // maximum's exp(0). Compensate the per-thread sum so its rounding
        // does not decide whether a draft passes the confidence threshold.
        for (int i = threadIdx.x; i < vocabulary; i += blockDim.x) {
            const float value = expf(logits[i] - maximum) - correction;
            const float next = sum + value;
            correction = (next - sum) - value;
            sum = next;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            sum = partial[threadIdx.x];
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            if (threadIdx.x == 0) {
                const float probability = 1.0f / sum;
                if constexpr (DeviceTop) output[0] = top[0];
                output[DeviceTop ? 1 : 0] =
                    isfinite(maximum) && isfinite(probability) ? probability : 0.0f;
            }
        }
    }

    __global__ void Qwen4MergeTpGreedyKernel(
            const float *candidates, int *output, float *floatOutput,
            int vocabulary, int ranks) {
        int bestId = 0;
        float bestScore = candidates[1];
        for (int rank = 0; rank < ranks; ++rank) {
            const int offset = (int)((int64_t)(vocabulary / 256) * rank / ranks) * 256;
            const int id = (int)(candidates[rank * 2] + 1e-3f) + offset;
            const float score = candidates[rank * 2 + 1];
            const unsigned order = __brev((unsigned)id & 255);
            const unsigned bestOrder = __brev((unsigned)bestId & 255);
            // CUDA TopK keeps the left side of equal-score reductions:
            // bit-reversed lane order, then the first row in that lane.
            if (rank == 0 || score > bestScore ||
                (score == bestScore &&
                 (order < bestOrder || (order == bestOrder && id < bestId)))) {
                bestId = id;
                bestScore = score;
            }
        }
        *output = bestId;
        *floatOutput = (float)bestId;
    }

} // namespace


bool Q4CudaQwen4TopProbability(const float *logits, float *output,
                                   int vocabulary, float maxLogit) {
    if (logits == nullptr || output == nullptr || vocabulary <= 0) return false;
    Qwen4TopProbabilityKernel<false><<<1, 1024, 0, cudaStreamPerThread>>>(
        logits, output, vocabulary, maxLogit, nullptr);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4TopProbabilityFromTopK(const float *logits, float *output,
                                           int vocabulary, const float *top) {
    if (logits == nullptr || output == nullptr || top == nullptr || vocabulary <= 0)
        return false;
    Qwen4TopProbabilityKernel<true><<<1, 1024, 0, cudaStreamPerThread>>>(
        logits, output, vocabulary, 0.0f, top);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool Q4CudaQwen4MergeTpGreedy(const float *candidates, int *output,
                                 float *floatOutput, int vocabulary, int ranks) {
    if (candidates == nullptr || output == nullptr || floatOutput == nullptr ||
        ranks <= 0 || vocabulary / 256 < ranks) {
        return false;
    }
    Qwen4MergeTpGreedyKernel<<<1, 1, 0, cudaStreamPerThread>>>(
        candidates, output, floatOutput, vocabulary, ranks);
    return cudaGetLastError() == cudaSuccess;
}

namespace q4core::qwen4 {
struct BatchZero64 {
    void *ptrs[64];
    size_t bytes[64];
    int count;
};

__global__ void Qwen4BatchZeroKernel(BatchZero64 args) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (int i = 0; i < args.count; ++i) {
        uint8_t *p = static_cast<uint8_t *>(args.ptrs[i]);
        const size_t n = args.bytes[i];
        if (!p || n == 0) continue;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const size_t n16 = n >> 4;
            uint4 *p4 = reinterpret_cast<uint4 *>(p);
            for (size_t j = tid; j < n16; j += stride) {
                p4[j] = make_uint4(0u, 0u, 0u, 0u);
            }
            const size_t rem = n16 << 4;
            for (size_t j = rem + tid; j < n; j += stride) {
                p[j] = 0;
            }
        } else {
            for (size_t j = tid; j < n; j += stride) {
                p[j] = 0;
            }
        }
    }
}

void Memset0BatchAsync(void *const *ptrs, const size_t *bytes, int count) {
    if (!ptrs || !bytes || count <= 0) return;
    if (count == 1) {
        Q4CudaMemset0AsyncCurrentThread(ptrs[0], bytes[0]);
        return;
    }
    int offset = 0;
    while (offset < count) {
        BatchZero64 args{};
        const int n = std::min(64, count - offset);
        size_t totalBytes = 0;
        for (int i = 0; i < n; ++i) {
            args.ptrs[i] = ptrs[offset + i];
            args.bytes[i] = bytes[offset + i];
            totalBytes += bytes[offset + i];
        }
        args.count = n;
        if (totalBytes > 0) {
            const int blocks = std::max(1, std::min(110, int((totalBytes + 4095) / 4096)));
            Qwen4BatchZeroKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(args);
        }
        offset += n;
    }
}
}  // namespace q4core::qwen4

namespace {
__global__ void Qwen4LastValidRowKernel(const uint8_t *input, uint8_t *output,
        const int32_t *validRows, size_t rowBytes) {
    const size_t offset = size_t(*validRows - 1) * rowBytes;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rowBytes;
         i += size_t(blockDim.x) * gridDim.x) output[i] = input[offset + i];
}
}
bool Q4CudaQwen4LastValidRow(const q4core::Data &input,
        const int32_t *validRows, q4core::Data &output) {
    if (!validRows || input.dataDevice != q4core::CUDA || !input.cudaData ||
        input.dims.size() != 3 || input.strides.size() != 3 || input.dims[0] != 1 ||
        input.dims[1] <= 0 || input.dims[2] <= 0 ||
        !Qwen4CudaActivationType(input.dataType) ||
        input.strides[1] != (uint64_t)input.dims[2]) return false;
    output.dataType = input.dataType; output.UpdateUnitSize();
    output.Resize({1, 1, input.dims[2]});
    output.ToDevice(q4core::CUDA, input.dataDeviceIds, false); output.Allocate(false);
    const size_t bytes = size_t(input.dims[2]) * input.unitSize;
    Qwen4LastValidRowKernel<<<std::min<size_t>(1024, (bytes + 255) / 256), 256, 0, cudaStreamPerThread>>>(
        (const uint8_t*)input.cudaData, (uint8_t*)output.cudaData, validRows, bytes);
    return cudaGetLastError() == cudaSuccess;
}


namespace {
__global__ void Qwen4MoeJoinFloat16VecKernel(const float4 *__restrict__ routed,
                                             const float4 *__restrict__ shared,
                                             uint2 *__restrict__ output, int vectors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vectors) {
        const float4 a = routed[i];
        const float4 b = shared[i];
        const half2 lo = __floats2half2_rn(a.x + b.x, a.y + b.y);
        const half2 hi = __floats2half2_rn(a.z + b.z, a.w + b.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int *>(&lo);
        packed.y = *reinterpret_cast<const unsigned int *>(&hi);
        output[i] = packed;
    }
}

__global__ void Qwen4MoeJoinFloat16Kernel(const float *__restrict__ routed,
                                          const float *__restrict__ shared,
                                          half *__restrict__ output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = __float2half_rn(routed[i] + shared[i]);
    }
}
} // namespace

bool Q4CudaQwen4MoeJoinFloat16(const float *routed, const float *shared,
                                    void *output, int count) {
    if (!routed || !shared || !output || count <= 0 ||
        output == routed || output == shared) return false;
    if ((count & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(routed) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(shared) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(output) & 7) == 0) {
        const int vectors = count >> 2;
        Qwen4MoeJoinFloat16VecKernel<<<(vectors + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const float4 *>(routed),
            reinterpret_cast<const float4 *>(shared),
            reinterpret_cast<uint2 *>(output), vectors);
    } else {
        Qwen4MoeJoinFloat16Kernel<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            routed, shared, static_cast<half *>(output), count);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}
