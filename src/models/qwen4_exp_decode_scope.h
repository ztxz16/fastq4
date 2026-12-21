#pragma once
#include "qwen4_exp.h"
#include "qwen4_exp_execution.h"
#include "cuda_common.cuh"
#include <algorithm>
#include <chrono>

namespace q4core {
    inline bool Qwen4HasDraftEmbedding(const WeightMap &weights, const std::string &prefix, int width) {
        const auto it = weights.weight.find(prefix + "embed_tokens.weight");
        if (it == weights.weight.end()) return false;
        const Data &table = it->second;
        return !table.lockInCPU && table.dataDevice == CUDA && table.cudaData && !table.multiDeviceData &&
            (table.dataType == BFLOAT16 || table.dataType == FLOAT16 || table.dataType == FLOAT32) &&
            table.dims.size() == 2 && table.dims[1] == width;
    }

    struct Qwen4DraftCaptureScope {
        bool previous = Q4CudaGraphSetManagedCaptureOnly(false);
        ~Qwen4DraftCaptureScope() { Q4CudaGraphSetManagedCaptureOnly(previous); }
    };

    struct Qwen4MtpGdnModeGuard {
        bool previous = false;
        bool previousIndependent;
        explicit Qwen4MtpGdnModeGuard(bool enabled, bool independent = false)
            : previous(qwen4MtpDecodeEquivalentTarget), previousIndependent(qwen4IndependentDecode) {
            qwen4IndependentDecode = independent;
            qwen4MtpDecodeEquivalentTarget = enabled;
        }
        ~Qwen4MtpGdnModeGuard() {
            qwen4MtpDecodeEquivalentTarget = previous;
            qwen4IndependentDecode = previousIndependent;
        }
    };

    inline void Qwen4CastLike(Data &value, const Data &reference) {
        if (value.dataType != reference.dataType) {
            ToDataType(value, reference.dataType);
        }
    }

    struct Qwen4ReduceScatterScope {
        bool previous;
        const Data *previousTarget = qwen4DeferredScatter;
        explicit Qwen4ReduceScatterScope(bool enable, const Data *target = nullptr) : previous(qwen4SpReduceScatter) {
            qwen4SpReduceScatter = enable;
            qwen4DeferredScatter = target;
        }
        ~Qwen4ReduceScatterScope() {
            qwen4SpReduceScatter = previous;
            qwen4DeferredScatter = previousTarget;
        }
    };

    inline double Qwen4DraftClock() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    inline bool Qwen4NeedsOrderedDecode(const GenerationConfig &cfg) {
        return cfg.output_logits || !cfg.do_sample || cfg.top_k <= 1 || !(cfg.temperature > 0.f);
    }

    inline thread_local bool strictFlashTail = false;
} // namespace q4core
