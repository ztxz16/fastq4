#pragma once
#include "qwen4-device.cuh"
namespace {
    template<bool Shifted = false, bool HighPair = false>
    __device__ __forceinline__ unsigned Qwen4Fp8Pair(unsigned word) {
#if !defined(__CUDA_ARCH__) || defined(USE_ROCM) || __CUDA_ARCH__ < 530 || __CUDA_ARCH__ >= 890
        const __half2_raw pair = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<unsigned short>(HighPair ? word >> 16 : word), __NV_E4M3);
        return unsigned(pair.x) | (unsigned(pair.y) << 16);
#else
        // Widen two E4M3 bytes to FP16 at 1/256 scale. Preserve the sign and
        // map the reserved E4M3 NaN codes to FP16 NaNs before restoring scale.
        const unsigned lanes = __byte_perm(word, 0u, HighPair ? 0x3424u : 0x1404u);
        const unsigned magnitude = (lanes >> 1) & 0x3f803f80u;
        const unsigned nan = (magnitude + 0x00800080u) & 0x40004000u;
        const unsigned bits = (lanes & 0x80008000u) | magnitude | nan;
        if constexpr (Shifted) return bits;
        const half2 v = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
        const __half2_raw pair = __hmul2(v, __float2half2_rn(256.0f));
        return unsigned(pair.x) | (unsigned(pair.y) << 16);
#endif
    }

    template<bool Shifted = false>
    __device__ __forceinline__ uint4 Qwen4Fp8Unpack8(uint2 bits) {
        return make_uint4(Qwen4Fp8Pair<Shifted>(bits.x), Qwen4Fp8Pair<Shifted, true>(bits.x),
                          Qwen4Fp8Pair<Shifted>(bits.y), Qwen4Fp8Pair<Shifted, true>(bits.y));
    }

    __device__ __forceinline__ uint4 Qwen4Fp8Load8(const void *base, uint64_t offset) {
        return Qwen4Fp8Unpack8(*reinterpret_cast<const uint2 *>(static_cast<const uint8_t *>(base) + offset));
    }

    inline bool Qwen4IsQuantizedKV(fastllm::DataType type) {
        return type == fastllm::FP8_E4M3 || type == fastllm::FP4_E2M1;
    }

    struct Qwen4CacheAddress {
        const int32_t *keyPages = nullptr;
        const int32_t *valuePages = nullptr;
        int pageLen = 0, heads = 0, headDim = 0;
        bool fp8 = false, contiguousTokenMajor = false;
        __device__ __forceinline__ bool TokenMajorRows() const { return pageLen > 0 || contiguousTokenMajor; }
        // Number of 16-element quantization blocks in one physical FP4 page.
        unsigned fp4Blocks = 0;
        const int *residentSlots = nullptr;
        void *hostKey = nullptr, *hostValue = nullptr;

        struct PackedRow {
            const uint8_t *data, *scales;
            __device__ __forceinline__ float Load(int col) const {
                __nv_fp8_e4m3 scale;
                scale.__x = __ldg(scales + col / 16);
                return FastllmFP4KVDecode(__ldg(data + col / 2) >> ((col & 1) * 4)) * float(scale);
            }
            __device__ __forceinline__ uint4 Load8(int col) const {
                return FastllmReadFP4KVHalf8(data + col / 2, scales + col / 16);
            }
        };
        __device__ __forceinline__ PackedRow Fp4Row(const void *base, uint64_t offset) const {
            const uint64_t block = offset >> 4;
            const unsigned inPage = (fp4Blocks & (fp4Blocks - 1)) == 0
                ? unsigned(block) & (fp4Blocks - 1) : unsigned(block % fp4Blocks);
            const auto *page = static_cast<const uint8_t *>(base) + (block - inPage) * 9;
            return {page + inPage * 8 + ((offset & 15) >> 1), page + fp4Blocks * 8 + inPage};
        }
        template<bool Quantized>
        __device__ __forceinline__ uint4 LoadVector8(const void *base, uint64_t offset) const {
            if constexpr (Quantized) {
                if (fp4Blocks) return Fp4Row(base, offset).Load8(0);
                return Qwen4Fp8Load8(base, offset);
            } else {
                return *reinterpret_cast<const uint4 *>(static_cast<const half *>(base) + offset);
            }
        }
        __device__ __forceinline__ PackedRow Fp4TokenRow(const void *base, int head, uint64_t token) const {
            const auto *data = static_cast<const uint8_t *>(base) + (token * heads + head) * (fp4Blocks * 9u);
            return {data, data + fp4Blocks * 8};
        }
        // The page table already gives the physical page. Build both row pointers
        // directly so the attention tile does not divide the physical offset a second time.
        __device__ __forceinline__ PackedRow ReadFp4Row(bool value, const void *base, int head,
                                                         int token, uint64_t stride) const {
            if (residentSlots) {
                const int slot = residentSlots[token / 4];
                const uint64_t row = slot < 0 ? token : uint64_t(slot) * 4 + token % 4;
                return Fp4TokenRow(slot < 0 ? (value ? hostValue : hostKey) : base, head, row);
            }
            if (contiguousTokenMajor) return Fp4TokenRow(base, head, token);
            if (!pageLen) return Fp4Row(base, uint64_t(head) * stride + uint64_t(token) * headDim);
            const unsigned logical = unsigned(token) / unsigned(pageLen);
            const unsigned local = unsigned(token) - logical * unsigned(pageLen);
            const unsigned physical = (value ? valuePages : keyPages)[logical];
            const auto *page = static_cast<const uint8_t *>(base) + uint64_t(physical) * fp4Blocks * 9;
            const unsigned block = (local * heads + head) * (headDim / 16);
            return {page + block * 8, page + fp4Blocks * 8 + block};
        }
        // Lanes in a warp own adjacent pairs (decode) or eight values (prefill).
        // Cooperatively choose the same rounded block16 scale as the scalar writer.
        template<int N>
        __device__ __forceinline__ void StoreFp4Vector(void *base, uint64_t offset, const half *values) const {
            static_assert(N == 2 || N == 8);
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < N; ++i) amax = fmaxf(amax, fabsf(__half2float(values[i])));
#pragma unroll
            for (int d = 1; d < 16 / N; d *= 2)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
            const __nv_fp8_e4m3 scale(amax / 6.0f);
            const float s = float(scale), inv = s > 0 ? 1.0f / s : 0.0f;
            const auto row = Fp4Row(base, offset);
            if (!(offset & 15)) *const_cast<uint8_t *>(row.scales) = scale.__x;
            unsigned codes = 0;
#pragma unroll
            for (int i = 0; i < N; i += 2) {
                const float lo = __half2float(values[i]) * inv, hi = __half2float(values[i + 1]) * inv;
                unsigned pair;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q,%2,%1; cvt.u32.u8 %0,q; }"
                    : "=r"(pair) : "f"(lo), "f"(hi));
#else
                pair = FastllmFP4KVEncode(lo) | (unsigned(FastllmFP4KVEncode(hi)) << 4);
#endif
                codes |= pair << (4 * i);
            }
            if constexpr (N == 8) *reinterpret_cast<unsigned *>(const_cast<uint8_t *>(row.data)) = codes;
            else *const_cast<uint8_t *>(row.data) = codes;
        }

        template<typename T>
        __device__ __forceinline__ void StoreBlock(bool value, void *base, int head, int token,
                                                   uint64_t stride, int col, const T *input) const {
            if (residentSlots) {
                // Each token/head row stores its codes followed by its block scales.
                // Keep the host authoritative even for recently restored hot slots.
                const size_t rowBytes = size_t(fp4Blocks) * 9;
                const int slot = residentSlots[token / 4];
                uint8_t *mirror = slot < 0 ? nullptr : static_cast<uint8_t *>(base) +
                    ((uint64_t(slot) * 4 + token % 4) * heads + head) * rowBytes;
                auto *host = static_cast<uint8_t *>(value ? hostValue : hostKey) +
                    (uint64_t(token) * heads + head) * rowBytes;
                FastllmWriteFP4KVBlock(host, input, col, headDim, mirror);
                return;
            }
            FastllmWriteFP4KVBlock(static_cast<uint8_t *>(base), input,
                Offset(value, head, token, stride) + col, uint64_t(fp4Blocks) * 16);
        }

        template <typename T>
        __device__ __forceinline__ const T *Read(
                bool value, const T *base, int head, int token, uint64_t stride) const {
            if (!residentSlots) return base + Offset(value, head, token, stride);
            const int slot = residentSlots[token / 4];
            const uint64_t row = slot < 0 ? token : slot * 4 + token % 4;
            const T *data = slot < 0 ? (const T *)(value ? hostValue : hostKey) : base;
            return data + (row * heads + head) * headDim;
        }

        template <typename T>
        __device__ __forceinline__ float LoadFloat(const T *base, uint64_t offset) const {
            if (fp4Blocks) return Fp4Row(base, offset).Load(offset & 1);
            return fp8 ? float(reinterpret_cast<const __nv_fp8_e4m3 *>(base)[offset])
                       : FastllmAttentionValueToFloat(base[offset]);
        }

        template <typename T>
        __device__ __forceinline__ T Load(bool value, const T *base, int head, int token,
                                          uint64_t stride, int col) const {
            if (fp4Blocks) {
                return FastllmAttentionFloatToValue<T>(ReadFp4Row(value, base, head, token, stride).Load(col));
            }
            if (fp8) {
                const auto *row = Read(value, reinterpret_cast<const __nv_fp8_e4m3 *>(base), head, token, stride);
                return FastllmAttentionFloatToValue<T>(float(row[col]));
            }
            return Read(value, base, head, token, stride)[col];
        }

        template <typename T>
        __device__ __forceinline__ void StoreEncoded(
                bool value, T *base, int head, int token, uint64_t stride, int col, T v) const {
            if (!residentSlots) {
                base[Offset(value, head, token, stride) + col] = v;
                return;
            }
            ((T *)(value ? hostValue : hostKey))[(uint64_t(token) * heads + head) * headDim + col] = v;
            const int slot = residentSlots[token / 4];
            if (slot >= 0)
                base[((uint64_t(slot) * 4 + token % 4) * heads + head) * headDim + col] = v;
        }

        template <typename T>
        __device__ __forceinline__ void Store(
                bool value, T *base, int head, int token, uint64_t stride, int col, T v) const {
            if (fp8) StoreEncoded(value, reinterpret_cast<__nv_fp8_e4m3 *>(base), head, token, stride, col,
                                  __nv_fp8_e4m3(FastllmAttentionValueToFloat(v)));
            else StoreEncoded(value, base, head, token, stride, col, v);
        }

        template<class Element, class Pack>
        __device__ __forceinline__ void StorePrefillPack(bool value, void *base, int head,
                int token, uint64_t stride, int col, Pack packed) const {
            if (!residentSlots) {
                const uint64_t offset = Offset(value, head, token, stride) + col;
                *reinterpret_cast<Pack *>(static_cast<Element *>(base) + offset) = packed;
                return;
            }
            const uint64_t row = (uint64_t(token) * heads + head) * headDim;
            auto *host = static_cast<Element *>(value ? hostValue : hostKey);
            *reinterpret_cast<Pack *>(host + row + col) = packed;
            const int slot = residentSlots[token / 4];
            if (slot >= 0) {
                const uint64_t hot = ((uint64_t(slot) * 4 + token % 4) * heads + head) * headDim;
                *reinterpret_cast<Pack *>(static_cast<Element *>(base) + hot + col) = packed;
            }
        }

        // Staged and physically resolved rows are token-major. Logical rows may
        // reside in a paged pool, a hot slot, or directly in mapped host memory.
        template<bool TokenMajor = false>
        __device__ __forceinline__ uint4 LoadHalf8(bool value, const void *base, int head,
                                                   int token, uint64_t stride, int col) const {
            const uint64_t offset = (uint64_t(token) * heads + head) * headDim + col;
            if (fp4Blocks) {
                if constexpr (TokenMajor) return Fp4TokenRow(base, head, token).Load8(col);
                return ReadFp4Row(value, base, head, token, stride).Load8(col);
            }
            if (fp8) {
                const auto *bytes = static_cast<const uint8_t *>(base);
                if constexpr (TokenMajor) return Qwen4Fp8Load8(bytes, offset);
                return Qwen4Fp8Load8(Read(value, bytes, head, token, stride), col);
            }
            const auto *data = static_cast<const half *>(base);
            const half *ptr = TokenMajor ? data + offset : Read(value, data, head, token, stride) + col;
            return *reinterpret_cast<const uint4 *>(ptr);
        }

        __device__ __forceinline__ uint64_t Offset(
                bool value, int head, int token, uint64_t stride) const {
            if (pageLen == 0) {
                if (contiguousTokenMajor) return (uint64_t(token) * heads + head) * headDim;
                return uint64_t(head) * stride + uint64_t(token) * headDim;
            }
            const int page = (value ? valuePages : keyPages)[token / pageLen];
            return (((uint64_t)page * pageLen + token % pageLen) * heads + head) * headDim;
        }

        __device__ __forceinline__ uint64_t OffsetFast256(
                bool value, int head, int token, uint64_t stride,
                int pageShift, int pageMask) const {
            if (pageLen == 0) return (uint64_t)head * stride + (uint64_t)token * 256ULL;
            const int page = __ldg((value ? valuePages : keyPages) + (token >> pageShift));
            return (((uint64_t)page << pageShift) + uint64_t(token & pageMask)) *
                       uint64_t(heads) * 256ULL + uint64_t(head) * 256ULL;
        }
    };

    void *Qwen4CachePayload(const fastllm::Data &cache) {
        return cache.isPagedKVCache ? cache.pagedKVCacheData->cudaData : cache.cudaData;
    }

    static void *Qwen4BorrowSparsePlan(const fastllm::Data &value, size_t bytes, bool &own) {
        size_t available = 0;
        void *plan = FastllmBorrowCudaTempBuffer(bytes, &available, &own);
        if (plan && (available < bytes || !fastllm::qwen4::QsaPlanFits(plan, bytes, Qwen4CachePayload(value)))) {
            FastllmReleaseCudaTempBuffer(plan, own);
            return nullptr;
        }
        return plan;
    }

    Qwen4CacheAddress Qwen4GetCacheAddress(const fastllm::Data &key,
                                           const fastllm::Data &value) {
        Qwen4CacheAddress address;
        address.fp8 = key.dataType == fastllm::FP8_E4M3;
        address.heads = key.dims.empty() ? key.expansionDims[0] : key.dims[0];
        address.headDim = key.dims.empty() ? key.expansionDims.back() : key.dims.back();
        if (auto *cache = fastllm::Qwen4GetKvMem(key)) {
            fastllm::AssertInFastLLM(key.kvMemCache == value.kvMemCache,
                                   "Qwen4 KVMem key/value owners differ.");
            address.residentSlots = cache->pageSlots;
            address.hostKey = cache->mappedKey;
            address.hostValue = cache->mappedValue;
        } else if (key.isPagedKVCache || value.isPagedKVCache) {
            fastllm::AssertInFastLLM(
                key.isPagedKVCache && value.isPagedKVCache &&
                key.pagedKVCacheData && value.pagedKVCacheData &&
                key.pageLen > 0 && key.pageLen == value.pageLen &&
                key.cudaData && value.cudaData,
                "Qwen4 paged CUDA kernels require prepared device page tables.\n");
            address.keyPages = (const int32_t*)key.cudaData;
            address.valuePages = (const int32_t*)value.cudaData;
            address.pageLen = key.pageLen;
        }
        if (key.dataType == fastllm::FP4_E2M1) {
            const unsigned elements = address.pageLen ? address.pageLen * address.heads * address.headDim : address.headDim;
            address.fp4Blocks = elements / 16;
        }
        return address;
    }
    struct Qwen4IndexPages {
        const int *table = nullptr;
        int rowsPerPage = 0;

        __device__ __forceinline__ int Row(int logical) const {
            return table ? table[logical / rowsPerPage] * rowsPerPage + logical % rowsPerPage : logical;
        }
    };

    static bool Qwen4HasIndexPages(const fastllm::Data &index) {
        return index.isFake && !index.isPagedKVCache && index.pagedKVCacheData && index.pagedKVCacheData->auxiliaryPages;
    }

    static Qwen4IndexPages Qwen4IndexMapping(const fastllm::Data &index) {
        if (!Qwen4HasIndexPages(index)) return {};
        return {(const int*)index.cudaData, index.pageLen};
    }

    static float *Qwen4IndexPayload(const fastllm::Data &index) {
        return static_cast<float*>(Qwen4HasIndexPages(index)
            ? index.pagedKVCacheData->auxiliaryPages->cudaData : index.cudaData);
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4AttentionGate(T x, T gate) {
        if constexpr (std::is_same<T, half>::value) {
#ifdef CUDA_NO_TENSOR_CORE
            const half probability = __float2half_rn(1.0 / (1.0 + expf(-__half2float(gate))));
            return __float2half_rn(__half2float(x) * __half2float(probability));
#else
            return __hmul(x, __hdiv(__float2half(1.0f),
                __hadd(__float2half(1.0f), hexp(-gate))));
#endif
        } else if constexpr (std::is_same<T, float>::value) {
            const float probability = 1.0 / (1.0 + expf(-gate));
            return x * probability;
        } else {
            const T probability = Qwen4CudaFromFloat<T>(
                1.0f / (1.0f + expf(-Qwen4CudaToFloat(gate))));
            return Qwen4CudaFromFloat<T>(
                Qwen4CudaToFloat(x) * Qwen4CudaToFloat(probability));
        }
    }

} // namespace

