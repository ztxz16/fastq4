#include "models/qwen3_5_mtp_shortlist.h"
//
// Created by huangyuyang on 2/19/26.
//

#include "utils/recurrent_prefix_cache.h"
#include "utils.h"

#include "draft.h"
#include "blocks/baseblock.h"
#include "executor.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/qwen4-fusion-kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <thread>
#include <exception>
#include <initializer_list>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include <cctype>
#include <cstring>
#include <cstdlib>
#include <cmath>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif
#include "json11.hpp"

#include "gguf.h"

#include "models/qwen3_cuda_common.h"
#include "devices/cuda/fastllm-cuda-gdn.h"
#include "devices/cuda/fastllm-dflash-graph.h"
#include "devices/cuda/mapped-experts.h"
#include <cuda_runtime_api.h>
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"

#include "devices/cuda/fastllm-cuda-gdn-prepare.h"
#include "devices/cuda/fastllm-cuda-rmsnorm-small-linear.h"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-cuda-vision.h"
#include "devices/cuda/fastllm-cuda-fp8.h"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"


namespace fastllm {
    // Query the existing SM70 backend without including CUDA runtime types in
    // this C++ translation unit. Defined in awq_sm70/fastllm-awq-sm70.cu.
    namespace awq_sm70 {
        bool Nvfp4Supported();
    }

    // The proposal belongs to the request, so cancelling or interleaving requests
    // cannot overwrite IDs or q while a graph is writing them.
    struct Qwen35DFlashDeviceProposal {
        Data verifyIds, tokens, ids, probs;
        int slots = 0, topK = 0;
        int *hostTokens = nullptr;
        int *hostIds = nullptr;
        float *hostProbs = nullptr;
        bool pending = false;
        void *ready = nullptr;
        // Non-owning view into a batched async draft graph output and pinned readback.
        const void *extTokensCuda = nullptr;
        const int *extHostTokens = nullptr;
        const int *extHostIds = nullptr;
        const float *extHostProbs = nullptr;
        void *extReady = nullptr;
        int extSlots = 0, extTopK = 0;
        bool extPending = false;
        std::vector<int> savedTokens, savedIds;
        std::vector<float> savedProbs;

        void RetainBatchResult() {
            if (!extPending || !extTokensCuda) return;
            if (extReady) FastllmCudaEventSynchronize(extReady);
            const size_t candidates = size_t(extSlots) * extTopK;
            savedTokens.assign(extHostTokens, extHostTokens + extSlots);
            savedIds.assign(extHostIds, extHostIds + candidates);
            savedProbs.assign(extHostProbs, extHostProbs + candidates);
            extHostTokens = savedTokens.data();
            extHostIds = savedIds.data();
            extHostProbs = savedProbs.data();
            extTokensCuda = nullptr;
            extReady = nullptr;
        }

        Qwen35DFlashDeviceProposal() = default;
        Qwen35DFlashDeviceProposal(int device, int slots_, int k) : slots(slots_), topK(k) {
            auto init = [&](Data &data, DataType type, int count) {
                Qwen3CudaPrepareLocalOutput(data, device);
                data.dataType = type;
                data.UpdateUnitSize();
                data.Resize({1, count});
                data.Allocate(false);
            };
            init(verifyIds, FLOAT32, slots + 1);
            init(tokens, INT32, slots);
            init(ids, INT32, slots * k);
            init(probs, FLOAT32, slots * k);
            hostTokens = static_cast<int *>(FastllmCudaHostMalloc(size_t(slots) * sizeof(int)));
            hostIds = static_cast<int *>(FastllmCudaHostMalloc(size_t(slots) * k * sizeof(int)));
            hostProbs = static_cast<float *>(FastllmCudaHostMalloc(size_t(slots) * k * sizeof(float)));
            ready = FastllmCudaEventCreate();
        }
        ~Qwen35DFlashDeviceProposal() {
            if (ready) {
                FastllmCudaEventSynchronize(ready);
                FastllmCudaEventDestroy(ready);
            }
            if (hostTokens) FastllmCudaHostFree(hostTokens);
            if (hostIds) FastllmCudaHostFree(hostIds);
            if (hostProbs) FastllmCudaHostFree(hostProbs);
        }
    };

    void DraftWeights::ReserveDFlashProposalSlots(int device, int count) {
        const int slots = dflashRuntimeBlockSize - 1;
        if (slots <= 0 || dflashSelectorTopK <= 0) return;
        std::lock_guard<std::mutex> lock(dflashProposalMutex);
        while (int(dflashProposalSlots.size()) < count)
            dflashProposalSlots.emplace_back(std::make_shared<Qwen35DFlashDeviceProposal>(device, slots, dflashSelectorTopK));
    }

    // A graph keeps one reusable host packet. Unscheduled requests retain
    // their packet until consumption or cancellation; a busy slot uses the
    // ordinary eager result path, so a later replay cannot overwrite it.
    struct Qwen35DFlashBatchReadback {
        int batch, slots, topK;
        int *words = nullptr;
        void *ready = nullptr;
        bool submitted = false;
        Data results, verifyIds;
        std::vector<int> anchors;

        bool IsVerifyInput(const Data &input) const {
            return verifyIds.cudaData && input.cudaData == verifyIds.cudaData;
        }

        size_t WordCount() const { return size_t(batch) * slots * (1 + 2 * topK); }
        Qwen35DFlashBatchReadback(int batch, int slots, int topK) : batch(batch), slots(slots), topK(topK) {
            words = static_cast<int *>(FastllmCudaTryHostMalloc(WordCount() * sizeof(int)));
            if (words) ready = FastllmCudaEventCreate();
        }
        void Wait() {
            if (submitted) FastllmCudaEventSynchronize(ready);
            submitted = false;
        }
        bool Submit(const void *source) {
            if (!words) return false;
            if (!FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(words, source, WordCount() * sizeof(int)))
                return false;
            FastllmCudaEventRecordCurrentThread(ready);
            submitted = true;
            return true;
        }
        void Read(int row, std::vector<int> &tokens, std::vector<int> &ids, std::vector<float> &probs) {
            Wait();
            size_t count = size_t(slots) * topK;
            const int *t = words + size_t(row) * slots;
            const int *c = words + size_t(batch) * slots + row * count;
            tokens.assign(t, t + slots);
            ids.assign(c, c + count);
            probs.resize(count);
            memcpy(probs.data(), c + batch * count, count * sizeof(float));
        }
        ~Qwen35DFlashBatchReadback() {
            Wait();
            if (ready) FastllmCudaEventDestroy(ready);
            if (words) FastllmCudaHostFree(words);
        }
    };

    static bool Qwen35EnvDefaultEnabled(const char *name) {
        const char *env = std::getenv(name);
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "off") != 0 &&
               std::strcmp(env, "OFF") != 0 &&
               std::strcmp(env, "no") != 0 &&
               std::strcmp(env, "NO") != 0;
    }
    static bool Qwen35MoeIsTrueString(const std::string &value) {
        std::string lowered = value;
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return lowered == "true" || lowered == "1" || lowered == "yes" || lowered == "on";
    }

    static bool Qwen35MoeIsTrueString(const char *value) {
        return value != nullptr && Qwen35MoeIsTrueString(std::string(value));
    }

    static bool Qwen35DFlashExactVerifyEnabled() {
        static const bool enabled = Qwen35MoeIsTrueString(
            std::getenv("FASTLLM_CUDA_DFLASH_EXACT_VERIFY"));
        return enabled;
    }

    static bool Qwen35DFlashBackboneTpForced() {
        // "force" keeps an explicit escape hatch for benchmarking other
        // GPU/interconnect topologies.
        const char *value =
            std::getenv("FASTLLM_CUDA_DFLASH_TP_BACKBONE");
        if (value == nullptr) {
            return false;
        }
        std::string lowered = value;
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                       [](unsigned char c) {
                           return (char)std::tolower(c);
                       });
        return lowered == "force";
    }

    static bool Qwen35DFlashBackboneTpRequested() {
        const char *value =
            std::getenv("FASTLLM_CUDA_DFLASH_TP_BACKBONE");
        if (value == nullptr || value[0] == '\0') {
            return true;
        }
        std::string lowered = value;
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                       [](unsigned char c) {
                           return (char)std::tolower(c);
                       });
        return lowered == "auto" || lowered == "force" ||
               Qwen35MoeIsTrueString(lowered);
    }

    static bool Qwen35DFlashFp16LinearWeightsEnabledFor(int device) {
        const char *value =
            std::getenv("FASTLLM_CUDA_DFLASH_FP16_LINEAR_WEIGHTS");
        if (value != nullptr && value[0] != '\0') {
            std::string lowered = value;
            std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                           [](unsigned char c) {
                               return (char)std::tolower(c);
                           });
            if (lowered == "force") {
                return true;
            }
            if (lowered == "0" || lowered == "false" ||
                lowered == "off" || lowered == "no") {
                return false;
            }
        }

        const int previousDevice = FastllmCudaGetDevice();
        FastllmCudaSetDevice(device);
        const int arch = FastllmCudaRuntimeArch();
        if (previousDevice >= 0) {
            FastllmCudaSetDevice(previousDevice);
        }
        // Native BF16 starts at SM80. On valid pre-Ampere devices, storing the
        // linear weights as FP16 selects the existing mixed GEMM path instead
        // of the slow BF16 fallback. SM70-SM75 can use FP16 Tensor Cores for
        // the eight-token DFlash GEMM; older devices use the non-Tensor FP16
        // path, whose throughput remains device-dependent. Keep Ampere+
        // weights in BF16 by default.
        return arch > 0 && arch <= 75;
    }

    static bool Qwen35DFlashTpDefaultTopology(
            const std::vector<int> &devices,
            const std::map<int, int> &ratios) {
        if (devices.size() < 2) return false;
        if (devices.size() > 2 && !std::all_of(devices.begin(), devices.end(), [](int device) {
                CudaDeviceScope selected({device});
                return FastllmCudaRuntimeArch() == 70;
            })) {
            return false;
        }
        auto ratioFor = [&](int device) {
            auto it = ratios.find(device);
            return it == ratios.end() ? 1 : std::max(1, it->second);
        };
        return std::all_of(devices.begin() + 1, devices.end(), [&](int peer) {
            return ratioFor(devices.front()) == ratioFor(peer);
        });
    }

    static bool Qwen35DFlashBackboneTpEnabledFor(
            const std::vector<int> &devices,
            const std::map<int, int> &ratios) {
        return Qwen35DFlashBackboneTpRequested() && devices.size() > 1 &&
               (Qwen35DFlashBackboneTpForced() ||
                Qwen35DFlashTpDefaultTopology(devices, ratios));
    }

    static uint64_t Qwen35DFlashTpMinWeightBytes() {
        const char *value =
            std::getenv("FASTLLM_CUDA_DFLASH_TP_MIN_WEIGHT_MB");
        long megabytes = 32;
        if (value != nullptr && value[0] != '\0') {
            char *end = nullptr;
            long parsed = std::strtol(value, &end, 10);
            if (end != value) {
                megabytes = std::max(0L, parsed);
            }
        }
        return (uint64_t)megabytes * 1024ULL * 1024ULL;
    }

    static bool Qwen35DFlashTpPairedMlpRequested() {
        const char *value =
            std::getenv("FASTLLM_CUDA_DFLASH_TP_MLP");
        if (value == nullptr || value[0] == '\0') {
            return true;
        }
        std::string lowered = value;
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                       [](unsigned char c) {
                           return (char)std::tolower(c);
                       });
        return lowered == "auto" || Qwen35MoeIsTrueString(lowered);
    }

    static bool Qwen35DFlashTpLinearEligible(
            const std::string &name, const Data &data) {
        static const std::string gateupSuffix =
            ".mlp.gateup_proj.weight";
        if (name.rfind("dflash.", 0) != 0 ||
            name.size() < gateupSuffix.size() ||
            name.compare(name.size() - gateupSuffix.size(),
                         gateupSuffix.size(), gateupSuffix) != 0 ||
            data.dims.size() != 2 || data.isFake ||
            data.cudaDataBorrowed ||
            data.GetBytes() < Qwen35DFlashTpMinWeightBytes()) {
            return false;
        }
        // Restrict backbone TP to the five large, repeated fused gate/up
        // projections. They either use output-gather directly or pair with
        // the matching down projection; attention, selector and context
        // projections stay on the root until separately validated.
        return true;
    }

    static std::string Qwen35DFlashTpDownWeightName(
            const std::string &gateupName) {
        static const std::string gateupSuffix =
            "gateup_proj.weight";
        static const std::string downSuffix =
            "down_proj.weight";
        AssertInFastLLM(
            gateupName.size() >= gateupSuffix.size() &&
                gateupName.compare(
                    gateupName.size() - gateupSuffix.size(),
                    gateupSuffix.size(), gateupSuffix) == 0,
            "DFlash TP got an invalid gate/up weight name.\n");
        return gateupName.substr(
                   0, gateupName.size() - gateupSuffix.size()) +
               downSuffix;
    }

    static bool Qwen35DFlashTpPairedMlpEligible(
            const Data &gateup, const Data &down, const std::vector<int> &devices) {
        // Reservation, deferred upload and TP splitting must all agree on the
        // final execution type, including projections already stored in half.
        bool sameType = gateup.dataType == down.dataType;
        if (!sameType && gateup.dataType == BFLOAT16 && down.dataType == FLOAT16) {
            sameType = qwen4::DecodeFusion::NeedsHalfProjections(devices, FP8_E4M3) &&
                       Qwen35DFlashFp16LinearWeightsEnabledFor(devices.front());
        }
        return gateup.dims.size() == 2 && down.dims.size() == 2 &&
               gateup.dims[0] > 0 && gateup.dims[0] % 2 == 0 &&
               gateup.dims[1] == down.dims[0] &&
               gateup.dims[0] / 2 == down.dims[1] &&
               sameType &&
               !down.isFake && !down.cudaDataBorrowed &&
               down.GetBytes() >= Qwen35DFlashTpMinWeightBytes() / 2;
    }

    static std::string Qwen35DFlashTpDeviceSpec(
            const std::vector<int> &devices,
            const std::map<int, int> &ratios) {
        std::ostringstream spec;
        spec << "multicuda:";
        for (int i = 0; i < (int)devices.size(); i++) {
            if (i > 0) {
                spec << ',';
            }
            spec << devices[i];
            auto ratioIt = ratios.find(devices[i]);
            if (ratioIt != ratios.end() && ratioIt->second > 0) {
                spec << ':' << ratioIt->second;
            }
        }
        return spec.str();
    }

    static Executor &Qwen35DFlashTpExecutor(
            const std::vector<int> &devices,
            const std::map<int, int> &ratios) {
        struct ThreadLocalExecutor {
            std::string spec;
            std::unique_ptr<Executor> executor;
        };
        static thread_local ThreadLocalExecutor state;
        const std::string spec =
            Qwen35DFlashTpDeviceSpec(devices, ratios);
        if (state.executor == nullptr || state.spec != spec) {
            state.executor.reset(new Executor());
            state.executor->SetFirstDevice(spec);
            state.spec = spec;
        }
        return *state.executor;
    }

    class Qwen35ScopedMultiCudaAsyncDispatch {
    public:
        Qwen35ScopedMultiCudaAsyncDispatch()
                : previous(MultiCudaSetPersistentAsyncDispatch(true)) {}

        ~Qwen35ScopedMultiCudaAsyncDispatch() {
            MultiCudaSetPersistentAsyncDispatch(previous);
        }

        Qwen35ScopedMultiCudaAsyncDispatch(
                const Qwen35ScopedMultiCudaAsyncDispatch&) = delete;
        Qwen35ScopedMultiCudaAsyncDispatch &operator=(
                const Qwen35ScopedMultiCudaAsyncDispatch&) = delete;

    private:
        bool previous;
    };

    static bool Qwen35DFlashHasTpShards(
            const Data &data, const std::vector<int> &devices) {
        if (!data.multiDeviceData || devices.size() <= 1) {
            return false;
        }
        for (int device : devices) {
            auto it = data.multiDeviceDatas.find(device);
            if (it == data.multiDeviceDatas.end() || it->second == nullptr ||
                it->second->dataDevice != DataDevice::CUDA ||
                it->second->cudaData == nullptr) {
                return false;
            }
        }
        return true;
    }
        struct Qwen35CudaGraphPointerTableScope {
            explicit Qwen35CudaGraphPointerTableScope(const void *owner) {
                FastllmCudaGraphPointerTablesBegin(owner);
            }
            ~Qwen35CudaGraphPointerTableScope() {
                FastllmCudaGraphPointerTablesEnd();
            }
        };
        static std::string Qwen35TrimString(const std::string &s) {
            int l = 0, r = (int)s.size();
            while (l < r && std::isspace((unsigned char)s[l])) {
                l++;
            }
            while (r > l && std::isspace((unsigned char)s[r - 1])) {
                r--;
            }
            return s.substr(l, r - l);
        }

        static bool Qwen35IsDisabledTpSpec(const std::string &value) {
            std::string v = value;
            std::transform(v.begin(), v.end(), v.begin(),
                           [](unsigned char c) { return (char)std::tolower(c); });
            return v.empty() || v == "0" || v == "false" || v == "off" ||
                v == "no" || v == "none" || v == "disable";
        }

        static bool AppendQwen35CudaDevicesFromSpec(const std::string &spec,
                                                    const std::string &type,
                                                    int defaultRatio,
                                                    std::vector<int> &devices,
                                                    std::map<int, int> &ratios) {
            std::map<int, int> parsedRatios;
            std::vector<int> parsed = ParseDeviceIds(spec, type, parsedRatios);
            if (parsed.empty() && (spec == "cuda" || spec == "multicuda")) {
                parsed.push_back(0);
            }
            bool added = false;
            for (int device : parsed) {
                if (device < 0 || device == 99999) {
                    continue;
                }
                int ratio = defaultRatio;
                auto ratioIt = parsedRatios.find(device);
                if (ratioIt != parsedRatios.end() && ratioIt->second > 0) {
                    ratio = ratioIt->second;
                }
                if (ratio <= 0) {
                    ratio = 1;
                }
                if (std::find(devices.begin(), devices.end(), device) == devices.end()) {
                    devices.push_back(device);
                }
                ratios[device] += ratio;
                added = true;
            }
            return added;
        }

        static bool ParseQwen35GPUForwardSpec(const std::string &rawSpec,
                                              std::vector<int> &devices,
                                              std::map<int, int> &ratios) {
            std::string spec = Qwen35TrimString(rawSpec);
            if (Qwen35IsDisabledTpSpec(spec)) {
                return false;
            }

            std::string lower = spec;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return (char)std::tolower(c); });
            if (lower == "1" || lower == "true" || lower == "on" || lower == "auto") {
                int count = FastllmCudaGetDeviceCount();
                for (int i = 0; i < count; i++) {
                    devices.push_back(i);
                    ratios[i] = 1;
                }
                return !devices.empty();
            }

            std::string parseSpec = spec;
            std::string type = "cuda";
            if (StartWith(lower, "multicuda")) {
                type = "multicuda";
            } else if (!StartWith(lower, "cuda")) {
                parseSpec = "cuda:" + spec;
            }
            return AppendQwen35CudaDevicesFromSpec(parseSpec, type, 1, devices, ratios);
        }

        static bool GetQwen35GPUForwardDevices(const std::map<std::string, int> &deviceMap,
                                               std::vector<int> &devices,
                                               std::map<int, int> &ratios) {
            devices.clear();
            ratios.clear();
            const char *env = std::getenv("FASTLLM_TP");
            if (env == nullptr || Qwen35IsDisabledTpSpec(Qwen35TrimString(env))) {
                env = std::getenv("FASTLLM_QWEN35_THREAD_TP");
            }
            if (env != nullptr) {
                ParseQwen35GPUForwardSpec(env, devices, ratios);
            }

            if (devices.empty()) {
                for (auto &it : deviceMap) {
                    std::string lower = it.first;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char c) { return (char)std::tolower(c); });
                    if (StartWith(lower, "multicuda")) {
                        AppendQwen35CudaDevicesFromSpec(it.first, "multicuda", it.second, devices, ratios);
                    }
                }
            }
            if (devices.empty()) {
                for (auto &it : deviceMap) {
                    std::string lower = it.first;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char c) { return (char)std::tolower(c); });
                    if (StartWith(lower, "cuda")) {
                        AppendQwen35CudaDevicesFromSpec(it.first, "cuda", it.second, devices, ratios);
                    }
                }
            }

            std::vector<int> uniqueDevices;
            std::set<int> seen;
            for (int device : devices) {
                if (device >= 0 && seen.insert(device).second) {
                    uniqueDevices.push_back(device);
                    if (ratios.find(device) == ratios.end() || ratios[device] <= 0) {
                        ratios[device] = 1;
                    }
                }
            }
            devices.swap(uniqueDevices);
            return !devices.empty();
        }

        static void PrepareQwen35EmbeddingWeightType(Data &embedWeight,
                                                     DataType outputType,
                                                     bool requireCpu) {
            if (requireCpu || embedWeight.dataType != outputType) {
                if (embedWeight.multiDeviceData) {
                    embedWeight.ResetMultiDeviceState();
                }
                if (embedWeight.dataDevice != DataDevice::CPU) {
                    embedWeight.ToDevice(DataDevice::CPU);
                }
            }
            if (embedWeight.dataType != outputType) {
                ToDataTypeForceCPU(embedWeight, outputType);
            }
        }

        static void Qwen35CpuEmbeddingDirect(Data &inputIds, Data &embedWeight,
                                             Data &hiddenStates, DataType outputType) {
            PrepareQwen35EmbeddingWeightType(embedWeight, outputType, true);
            inputIds.ToDevice(DataDevice::CPU);
            Executor *executor = (Executor*)GetExecutor();
            executor->RunOnDevice("cpu", "EmbeddingDirect",
                                  DataDict{{"input", &inputIds},
                                           {"weight", &embedWeight},
                                           {"output", &hiddenStates}},
                                  FloatDict(), IntDict());
        }

        static Executor &Qwen35ThreadLocalGenericExecutor() {
            static thread_local std::unique_ptr<Executor> executor;
            if (executor == nullptr) {
                executor.reset(new Executor());
            }
            return *executor;
        }

        class Qwen35ScopedGenericExecutor {
        public:
            explicit Qwen35ScopedGenericExecutor(const std::string &firstDevice,
                    Executor &executor = Qwen35ThreadLocalGenericExecutor())
                    : oldExecutor(GetExecutor()) {
                if (!firstDevice.empty()) {
                    executor.SetFirstDevice(firstDevice);
                }
                SetCurrentThreadExecutor(&executor);
            }

            ~Qwen35ScopedGenericExecutor() {
                SetCurrentThreadExecutor(oldExecutor);
            }

            Qwen35ScopedGenericExecutor(const Qwen35ScopedGenericExecutor&) = delete;
            Qwen35ScopedGenericExecutor &operator=(const Qwen35ScopedGenericExecutor&) = delete;

        private:
            void *oldExecutor;
        };

        static DivisionScheme ExtractQwen35PackedRangeScheme(
                const DivisionScheme &scheme, int rangeIndex, int base) {
            AssertInFastLLM(rangeIndex >= 0,
                            "Qwen3.5 TP packed range index should be non-negative.\n");
            DivisionScheme ret;
            for (auto &it : scheme) {
                ret[it.first];
                if (rangeIndex >= (int)it.second.size()) {
                    continue;
                }
                const auto &range = it.second[rangeIndex];
                AssertInFastLLM(range.first >= base && range.second >= range.first,
                                "Qwen3.5 TP packed range has an invalid base.\n");
                ret[it.first].push_back({range.first - base, range.second - base});
            }
            return ret;
        }

        static DivisionScheme ExtractQwen35FirstRangeScheme(const DivisionScheme &scheme) {
            return ExtractQwen35PackedRangeScheme(scheme, 0, 0);
        }

        static bool Qwen35CudaGraphEnabled() {
            return GetFastllmEnv().cudaGraph;
        }
    Data &DraftWeights::GetThreadTensorParallelBias(const std::string &name) {
        auto it = this->weight.weight.find(name);
        if (it != this->weight.weight.end() && !it->second.dims.empty()) {
            return it->second;
        }
        return this->threadTpEmptyBiases[name];
    }
    static constexpr int QWEN35_DFLASH_LONG_PREFILL_CHUNK_SIZE = 2048;

    static int Qwen35DFlashCacheTrimThreshold(int slidingWindow) {
        const int keepTokens = std::max(1, slidingWindow - 1);
        if (Qwen35EnvDefaultEnabled(
                "FASTLLM_CUDA_DFLASH_FUSED_KV_COMPACT")) {
            return keepTokens + std::max(256, slidingWindow / 4);
        }
        return std::max(4096, slidingWindow * 2);
    }

    static int Qwen35DFlashCacheAllocationUnit(
            int slidingWindow, int checkpointBlockSize) {
        if (!Qwen35EnvDefaultEnabled(
                "FASTLLM_CUDA_DFLASH_PREALLOCATE_KV_CACHE")) {
            return 64;
        }
        // Grow in coarse window-relative chunks. This removes most of the
        // repeated copies without reserving the whole sliding window for a
        // short request or every concurrent response up front. One draft
        // block of headroom per chunk also keeps the fifth allocation close
        // to the fused compaction boundary instead of rounding up to a sixth.
        return std::max(256, slidingWindow / 4) +
            std::max(1, checkpointBlockSize);
    }

    static void Qwen35EnsureDraftSequenceCacheCapacity(
            Data &cache, const Data &current, int allocationUnit) {
        AssertInFastLLM(current.dims.size() == 3,
                        "Draft sequence cache input must be [heads, tokens, dim].\n");
        if (cache.dims.empty() && cache.expansionDims.empty()) {
            cache.dataType = current.dataType;
            cache.UpdateUnitSize();
            cache.dataDevice = current.dataDevice;
            cache.dataDeviceIds = current.dataDeviceIds;
        }
        AssertInFastLLM(cache.dataType == current.dataType,
                        "Draft sequence cache dtype mismatch.\n");
        const int required = (cache.dims.empty() ? 0 : cache.dims[1]) + current.dims[1];
        if (cache.expansionDims.size() >= 2 && required <= cache.expansionDims[1]) return;

        // Grow short requests geometrically before using the window-sized
        // increment. The batched draft graph reads refreshed KV views at replay.
        int capacity = std::min(256, allocationUnit);
        if (required < allocationUnit) {
            while (capacity < required) capacity = std::min(capacity * 2, allocationUnit);
        } else {
            capacity = ((required - 1) / allocationUnit + 1) * allocationUnit;
        }
        if (cache.dims.empty() && cache.expansionSize > 0) {
            // Expansion of a reserved but still empty cache allocates fresh storage.
            cache.FreeSpace();
        }
        cache.Expansion({current.dims[0], capacity, current.dims[2]});
    }

    static void Qwen35AppendDraftSequenceCache(Data &cache,
                                                const Data &current,
                                                int allocationUnit) {
        Qwen35EnsureDraftSequenceCacheCapacity(
            cache, current, allocationUnit);
        CatDirect(cache, current, 1);
    }

    static void Qwen35ResizeDraftSequenceCache(Data &cache, int tokens) {
        AssertInFastLLM(cache.dims.size() == 3 && tokens >= 0 &&
                            tokens <= cache.dims[1],
                        "Invalid draft sequence cache resize.\n");
        cache.Resize({cache.dims[0], tokens, cache.dims[2]});
    }
    std::map <std::string, std::vector <std::pair <std::string, DataType> > >
    DraftWeights::GetTensorMap(const std::vector <std::string> &tensorNames) {
        std::map <std::string,
                  std::vector <std::pair <std::string, DataType> > > result;


        static const std::set <std::string> draftRootLinears = {
            "fc.weight",
            "candidate_selector.hidden_projection.weight"
        };
        static const std::set <std::string> draftRootNorms = {
            "hidden_norm.weight", "norm.weight"
        };
        static const std::set <std::string> draftCodebooks = {
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook"
        };
        static const std::set <std::string> draftLayerLinears = {
            "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.o_proj.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.kernel_projection.weight"
        };
        static const std::set <std::string> draftLayerNorms = {
            "input_layernorm.weight", "post_attention_layernorm.weight",
            "self_attn.q_norm.weight", "self_attn.k_norm.weight"
        };
        for (const std::string &name : tensorNames) {
            if (dflashEnabled) {
                const std::string mapped = "dflash." + name;
                if (draftRootLinears.find(name) != draftRootLinears.end()) {
                    result[name].push_back({mapped, DataType::BFLOAT16});
                    continue;
                }
                if (draftRootNorms.find(name) != draftRootNorms.end()) {
                    result[name].push_back({mapped, DataType::FLOAT32});
                    continue;
                }
                if (draftCodebooks.find(name) != draftCodebooks.end()) {
                    result[name].push_back({mapped, DataType::BFLOAT16});
                    continue;
                }
                bool matched = false;
                for (int layerIndex = 0; layerIndex < dflashLayers;
                     layerIndex++) {
                    const std::string prefix =
                        "layers." + std::to_string(layerIndex) + ".";
                    if (name.rfind(prefix, 0) != 0) {
                        continue;
                    }
                    const std::string suffix = name.substr(prefix.size());
                    if (draftLayerLinears.find(suffix) !=
                        draftLayerLinears.end()) {
                        result[name].push_back({mapped, DataType::BFLOAT16});
                        matched = true;
                    } else if (draftLayerNorms.find(suffix) !=
                               draftLayerNorms.end()) {
                        result[name].push_back({mapped, DataType::FLOAT32});
                        matched = true;
                    } else if (suffix == "attention_conv.base_kernel" ||
                               suffix == "mlp_conv.base_kernel") {
                        result[name].push_back({mapped, DataType::BFLOAT16});
                        matched = true;
                    }
                    break;
                }
                if (matched) {
                    continue;
                }
                // DFlash and target MTP are mutually exclusive.  Do not keep
                // the embedded MTP checkpoint resident on the host when the
                // external DFlash backend owns draft generation.
                if (name.rfind("mtp.", 0) == 0) {
                    continue;
                }
            }

        }


        return result;
    }
    long long DraftWeights::DFlashCacheBytes(int chunkRows) const {
        if (dflashSlidingWindow <= 0) return 0;
        const int appendTokens = std::max(chunkRows, dflashCheckpointBlockSize);
        const long long unit = Qwen35DFlashCacheAllocationUnit(
            dflashSlidingWindow, dflashCheckpointBlockSize);
        const long long capacity =
            ((Qwen35DFlashCacheTrimThreshold(dflashSlidingWindow) +
              appendTokens + unit - 1) / unit) * unit;
        return capacity * dflashLayers * 2 * dflashKvHeads * dflashHeadDim * sizeof(uint16_t);
    }

    long long DraftWeights::DFlashWindowReserveBytes(int batch, int chunkRows) const {
        if (dflashSlidingWindow <= 0 || batch <= 0) return 0;
        const int prefillTokens = std::max(1, std::min(
            chunkRows,
            QWEN35_DFLASH_LONG_PREFILL_CHUNK_SIZE));
        const long long cacheBytes = batch * DFlashCacheBytes(prefillTokens);
        // One append projects selected target features into all draft KV
        // layers. Its transient buffers are shared, not multiplied by B.
        return cacheBytes + (long long)prefillTokens * sizeof(uint16_t) *
            ((long long)embed_dim * (2 * dflashTargetLayerIds.size() + 4) +
             (long long)4 * dflashLayers * dflashKvHeads * dflashHeadDim);
    }

    void DraftWeights::ConfigureDFlash() {
        auto getDictValue = [&](const std::string &key, const std::string &defaultValue) {
            auto it = this->weight.dicts.find(key);
            if (it != this->weight.dicts.end()) {
                return it->second;
            }
            return defaultValue;
        };
        dflashEnabled = !getDictValue("dflash.model_path", "").empty();
        if (dflashEnabled) {
            auto requireDflashInt = [&](const std::string &key) {
                const std::string value = getDictValue("dflash." + key, "");
                AssertInFastLLM(!value.empty(),
                                "DFlash config is missing " + key + ".");
                return atoi(value.c_str());
            };
            dflashCheckpointBlockSize =
                requireDflashInt("dflash_config.block_size");
            dflashLayers = requireDflashInt("num_hidden_layers");
            dflashHeads = requireDflashInt("num_attention_heads");
            dflashKvHeads = requireDflashInt("num_key_value_heads");
            dflashHeadDim = requireDflashInt("head_dim");
            dflashIntermediateSize = requireDflashInt("intermediate_size");
            dflashMaskTokenId =
                requireDflashInt("dflash_config.mask_token_id");
            dflashConvGroupSize =
                requireDflashInt("dflash_config.conv_group_size");
            dflashConvKernelSize =
                requireDflashInt("dflash_config.conv_kernel_size");
            dflashSelectorRank =
                requireDflashInt("dflash_config.selector_rank");
            dflashSelectorTopK =
                requireDflashInt("dflash_config.selector_top_k");
            dflashSlidingWindow = requireDflashInt("sliding_window");
            dflashRmsNormEps = (float)atof(getDictValue(
                "dflash.rms_norm_eps", "1e-6").c_str());
            dflashRopeTheta = (float)atof(getDictValue(
                "dflash.rope_parameters.rope_theta",
                getDictValue("dflash.rope_theta", "10000000")).c_str());
            dflashRuntimeBlockSize = dflashCheckpointBlockSize;
            const char *runtimeBlock =
                std::getenv("FASTLLM_DFLASH_BLOCK_SIZE");
            if (runtimeBlock != nullptr && runtimeBlock[0] != '\0') {
                dflashRuntimeBlockSize = atoi(runtimeBlock);
            }
            dflashTargetLayerIds.clear();
            const std::string targetLayers = getDictValue(
                "dflash.dflash_config.target_layer_ids", "");
            std::string targetLayerError;
            auto targetLayerJson =
                json11::Json::parse(targetLayers, targetLayerError);
            AssertInFastLLM(targetLayerError.empty() &&
                                targetLayerJson.is_array(),
                            "DFlash target_layer_ids must be an integer array.");
            for (const auto &item : targetLayerJson.array_items()) {
                dflashTargetLayerIds.push_back(item.int_value());
            }
            const int dflashHiddenSize = requireDflashInt("hidden_size");
            const int dflashVocabSize = requireDflashInt("vocab_size");
            const int targetVocabSize =
                atoi(getDictValue("vocab_size", "0").c_str());
            AssertInFastLLM(
                dflashRuntimeBlockSize >= 2 &&
                    dflashRuntimeBlockSize <= dflashCheckpointBlockSize,
                "DFlash runtime block size must be in [2, checkpoint block_size].");
            AssertInFastLLM(
                dflashHiddenSize == embed_dim &&
                    dflashHeads > 0 && dflashKvHeads > 0 &&
                    dflashHeads % dflashKvHeads == 0 &&
                    dflashConvGroupSize > 0 &&
                    dflashHiddenSize % dflashConvGroupSize == 0 &&
                    dflashConvKernelSize == 2 &&
                    dflashLayers > 0 &&
                    (int)dflashTargetLayerIds.size() * dflashHiddenSize ==
                        dflashHiddenSize * dflashLayers &&
                    dflashVocabSize == targetVocabSize,
                "DFlash checkpoint is incompatible with the target model.");
            for (int layer : dflashTargetLayerIds) {
                AssertInFastLLM(layer >= 0 && layer < block_cnt,
                                "DFlash target layer id is out of range.");
            }
            for (const std::string &name : {
                     "dflash.fc.weight",
                     "dflash.candidate_selector.hidden_projection.weight"}) {
                this->weight.linearNames.insert(name);
            }
            const bool fuseDflashLinear = Qwen35EnvDefaultEnabled(
                "FASTLLM_CUDA_DFLASH_FUSED_LINEAR");
            const bool fuseDflashKvProjection = fuseDflashLinear &&
                Qwen35EnvDefaultEnabled(
                    "FASTLLM_CUDA_DFLASH_FUSED_KV_PROJECTION");
            std::vector<std::string> fusedDflashKvQkvInputs;
            if (fuseDflashKvProjection) {
                fusedDflashKvQkvInputs.reserve(5 * dflashLayers);
                for (int layerIndex = 0; layerIndex < dflashLayers;
                     layerIndex++) {
                    const std::string prefix = "dflash.layers." +
                        std::to_string(layerIndex) + ".self_attn.";
                    fusedDflashKvQkvInputs.push_back(
                        prefix + "k_proj.weight");
                    fusedDflashKvQkvInputs.push_back(
                        prefix + "v_proj.weight");
                }
            }
            for (int layerIndex = 0; layerIndex < dflashLayers;
                 layerIndex++) {
                const std::string prefix = "dflash.layers." +
                    std::to_string(layerIndex) + ".";
                for (const std::string &suffix : {
                         "self_attn.q_proj.weight",
                         "self_attn.k_proj.weight",
                         "self_attn.v_proj.weight",
                         "self_attn.o_proj.weight",
                         "mlp.gate_proj.weight",
                         "mlp.up_proj.weight",
                         "mlp.down_proj.weight",
                         "attention_conv.kernel_projection.weight",
                         "mlp_conv.kernel_projection.weight"}) {
                    this->weight.linearNames.insert(prefix + suffix);
                }
                if (fuseDflashLinear) {
                    const std::string qWeightName =
                        prefix + "self_attn.q_proj.weight";
                    const std::string kWeightName =
                        prefix + "self_attn.k_proj.weight";
                    const std::string vWeightName =
                        prefix + "self_attn.v_proj.weight";
                    const std::string mergeQkvWeightName =
                        prefix + "self_attn.mergeqkv.weight";
                    const std::string gateWeightName =
                        prefix + "mlp.gate_proj.weight";
                    const std::string upWeightName =
                        prefix + "mlp.up_proj.weight";
                    const std::string gateupWeightName =
                        prefix + "mlp.gateup_proj.weight";
                    this->weight.linearNames.insert(mergeQkvWeightName);
                    this->weight.linearNames.insert(gateupWeightName);
                    if (fuseDflashKvProjection) {
                        fusedDflashKvQkvInputs.push_back(qWeightName);
                        fusedDflashKvQkvInputs.push_back(kWeightName);
                        fusedDflashKvQkvInputs.push_back(vWeightName);
                    } else {
                        this->weightMergeRules.push_back(WeightMergeRule({
                            WeightMergeRuleSingle(
                                {qWeightName, kWeightName, vWeightName},
                                mergeQkvWeightName,
                                std::string("linear"))}));
                    }
                    this->weightMergeRules.push_back(WeightMergeRule({
                        WeightMergeRuleSingle(
                            {gateWeightName, upWeightName},
                            gateupWeightName, std::string("linear"))}));
                }
            }
            if (fuseDflashKvProjection) {
                const std::string fusedWeightName =
                    "dflash.fused_kv_qkv.weight";
                this->weight.linearNames.insert(fusedWeightName);
                this->weightMergeRules.push_back(WeightMergeRule({
                    WeightMergeRuleSingle(
                        fusedDflashKvQkvInputs, fusedWeightName,
                        std::string("linear"))}));
            }
            // DFlash owns its own draft model; ignore an embedded target MTP
            // even when the Qwen checkpoint contains mtp.safetensors.

        }
    }


    namespace {
        struct Qwen35DFlashComputeWorkspace;
        struct DraftWorkspace {
            std::shared_ptr<Qwen35DFlashComputeWorkspace> dflashCompute, dflashFull, dflashFullSelected, dflashBatchBooks;
            std::map<std::pair<int, int>, std::shared_ptr<Qwen35DFlashComputeWorkspace>> dflashBatches;
        };
        DraftWorkspace &GetQwen35CudaGraphWorkspace(const DraftWeights *owner, int device) {
            static std::mutex lock;
            static std::map<std::pair<const DraftWeights*,int>,DraftWorkspace> pool;
            std::lock_guard<std::mutex> guard(lock);
            return pool[{owner,device}];
        }
    }
    bool DraftWeights::HasDFlashWeights() const {
        if (!dflashEnabled || dflashLayers <= 0 ||
            dflashRuntimeBlockSize < 2) {
            return false;
        }
        if (dflashWeightsPrepared) return true;
        auto has = [&](const std::string &name) {
            auto it = weight.weight.find(name);
            return it != weight.weight.end() && !it->second.dims.empty();
        };
        for (const std::string &name : {
                 "dflash.fc.weight", "dflash.hidden_norm.weight",
                 "dflash.norm.weight",
                 "dflash.candidate_selector.hidden_projection.weight",
                 "dflash.candidate_selector.predecessor_codebook",
                 "dflash.candidate_selector.successor_codebook"}) {
            if (!has(name)) {
                return false;
            }
        }
        const bool hasFusedKvQkv =
            has("dflash.fused_kv_qkv.weight");
        for (int layerIndex = 0; layerIndex < dflashLayers; layerIndex++) {
            const std::string prefix =
                "dflash.layers." + std::to_string(layerIndex) + ".";
            for (const std::string &suffix : {
                     "input_layernorm.weight",
                     "post_attention_layernorm.weight",
                     "self_attn.o_proj.weight",
                     "self_attn.q_norm.weight",
                     "self_attn.k_norm.weight",
                     "mlp.down_proj.weight",
                     "attention_conv.base_kernel",
                     "attention_conv.kernel_projection.weight",
                     "mlp_conv.base_kernel",
                     "mlp_conv.kernel_projection.weight"}) {
                if (!has(prefix + suffix)) {
                    return false;
                }
            }
            const bool hasMergedQkv =
                has(prefix + "self_attn.mergeqkv.weight");
            const bool hasSeparateQkv =
                has(prefix + "self_attn.q_proj.weight") &&
                has(prefix + "self_attn.k_proj.weight") &&
                has(prefix + "self_attn.v_proj.weight");
            const bool hasMergedGateup =
                has(prefix + "mlp.gateup_proj.weight");
            const bool hasSeparateGateup =
                has(prefix + "mlp.gate_proj.weight") &&
                has(prefix + "mlp.up_proj.weight");
            if ((!hasFusedKvQkv && !hasMergedQkv && !hasSeparateQkv) ||
                (!hasMergedGateup && !hasSeparateGateup)) {
                return false;
            }
        }
        return has(language_prefix + "embed_tokens.weight") &&
               (dflashTargetLmHead ? !dflashTargetLmHead->dims.empty() : has("lm_head.weight"));
    }

    int DraftWeights::DFlashDraftsPerStep() const {
        return HasDFlashWeights() ? dflashRuntimeBlockSize - 1 : 0;
    }

    struct Qwen35DraftCudaGraphState {
        int device = -1;
        bool warmed = false, disabled = false;
        void *graph = nullptr, *exec = nullptr;
        std::vector<void *> reserved;
        // Called from each derived destructor while its Data buffers are alive.
        void Release() {
            if (device >= 0 && (graph || exec || !reserved.empty())) {
                FastllmCudaSetDevice(device);
                ForceDeviceSync();
                if (exec) FastllmCudaGraphExecDestroy(exec);
                if (graph) FastllmCudaGraphDestroy(graph);
                if (!reserved.empty()) FastllmCudaGraphMemoryPoolRelease(reserved);
            }
        }
        void Run(const std::function<void()> &body) {
            Qwen35CudaGraphPointerTableScope pointerScope(this);
            if (disabled || !warmed) {
                body();
                warmed = true;
                return;
            }
            if (exec) {
                AssertInFastLLM(FastllmCudaGraphLaunch(exec), "draft compute graph replay failed.\n");
                return;
            }
            FastllmCudaClearThreadError();
            FastllmCudaClearGraphError();
            bool pool = FastllmCudaGraphPrepareCaptureDevice() && FastllmCudaGraphMemoryPoolBegin();
            if (pool && FastllmCudaGraphBeginCapture()) {
                try {
                    body();
                } catch (...) {
                    void *failed = nullptr;
                    FastllmCudaGraphEndCapture(&failed);
                    if (failed)
                        FastllmCudaGraphDestroy(failed);
                    FastllmCudaGraphMemoryPoolAbort();
                    disabled = true;
                    throw;
                }
                if (FastllmCudaGraphEndCapture(&graph) && graph && FastllmCudaGraphMemoryPoolEnd(reserved) &&
                    FastllmCudaGraphInstantiate(graph, &exec)) {
                    AssertInFastLLM(FastllmCudaGraphLaunch(exec), "draft compute graph launch failed.\n");
                    return;
                }
            }
            if (pool)
                FastllmCudaGraphMemoryPoolAbort();
            disabled = true;
            printf("[Qwen3.5] draft compute graph unavailable: %s; using eager execution.\n",
                   FastllmCudaGraphLastError());
            FastllmCudaClearThreadError();
            FastllmCudaClearGraphError();
            body();
        }
    };

    static std::string Qwen35DraftQuantMode() {
        const char *setting = std::getenv("FASTLLM_DRAFT_QUANT");
        // Conversion sites retain their device, model and dtype checks.
        // An explicit off (or empty value) preserves the original draft weights.
        const std::string mode = setting ? setting : "nvfp4";
        AssertInFastLLM(mode.empty() || mode == "off" || mode == "nvfp4_head" || mode == "nvfp4",
                       "FASTLLM_DRAFT_QUANT must be off, nvfp4_head, or nvfp4.\n");
        return mode.empty() ? "off" : mode;
    }

    // Quantized draft projections keep their original BF16 activation boundary.
    // The existing NVFP4 Marlin route consumes FP16; never feed its packed
    // weights to the generic BF16 GEMV implementation.
    static void Qwen35DraftLinear(Data &input, Data &linearWeight, const Data &bias,
                                  Data &output, Data *halfInputScratch = nullptr) {
        if (linearWeight.dataType != DataType::NVFP4_BLOCK_16) {
            Linear(input, linearWeight, bias, output);
            return;
        }
        Data temporaryHalfInput;
        Data &halfInput = halfInputScratch ? *halfInputScratch : temporaryHalfInput;
        Data *source = &input;
        if (input.dataType != DataType::FLOAT16) {
            ToDataType(input, halfInput, DataType::FLOAT16);
            source = &halfInput;
        }
        Linear(*source, linearWeight, bias, output);
        ToDataType(output, input.dataType);
    }

    static bool Qwen35DFlashMlpDown(const Data &weight) {
        constexpr std::string_view suffix = ".mlp.down_proj.weight";
        return weight.name.compare(0, 7, "dflash.") == 0 && weight.name.size() >= suffix.size() &&
               weight.name.compare(weight.name.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    static bool Qwen35DFlashBf16Down(const Data &weight) {
        return weight.dataType == NVFP4_BLOCK_16 && !weight.IsRepacked && Qwen35DFlashMlpDown(weight);
    }

    void DraftWeights::RunDFlashLinear(Data &input, Data &originalWeight, const Data &bias, Data &output, Data *halfInputScratch) {
        const auto it = dflashNvfp4ViewWeights.find(originalWeight.name);
        Data &linearWeight = it == dflashNvfp4ViewWeights.end() ? originalWeight : it->second;
        // The down projection feeds the residual convolution. Its finite
        // output may exceed 65504 before that convolution and the next norm.
        if (Qwen35DFlashBf16Down(linearWeight) ||
            (linearWeight.dataType == FP8_E4M3 && Qwen35DFlashMlpDown(linearWeight))) {
            if (linearWeight.dataType == FP8_E4M3 && FastllmCudaHasFp8MarlinLayout(linearWeight)) {
                AssertInFastLLM(bias.dims.empty() && FastllmCudaMarlinFp8WideLinear(input, linearWeight, output),
                                "Invalid packed DFlash down projection.");
                return;
            }
            if (input.dataType == BFLOAT16) {
                Linear(input, linearWeight, bias, output);
            } else {
                Data wide;
                ToDataType(input, wide, BFLOAT16);
                Linear(wide, linearWeight, bias, output);
            }
            return;
        }
        Qwen35DraftLinear(input, linearWeight, bias, output, halfInputScratch);
    }

    static bool Qwen35DFlashControllerProjection(std::string_view name) {
        constexpr std::string_view suffix = "conv.kernel_projection.weight";
        return name.size() >= suffix.size() &&
               name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    static void Qwen35PrepareDraftNvfp4Layout(Data &weight, int device) {
        const bool sm70 = awq_sm70::Nvfp4Supported();
        if (FastllmCudaHasNVFP4MarlinLayout(weight) || (sm70 && weight.IsRepacked))
            return;
        Data x(DataType::FLOAT16, {1, weight.dims[1]});
        Data y(DataType::FLOAT16, {1, weight.dims[0]});
        for (Data *d : {&x, &y}) {
            d->dataDevice = DataDevice::CUDA;
            d->dataDeviceIds = {device};
            d->Allocate(false);
        }
        FastllmCudaMemset0(x.cudaData, x.GetBytes());
        const bool oldSync = FastllmCudaGetNcclForceSync();
        FastllmCudaSetNcclForceSync(true);
        bool ready = false;
        try {
            if (sm70) {
                // Use normal dispatch so synchronized warmup prepares the
                // TurboMind layout; Marlin is unavailable on Volta.
                FastllmCudaHalfMatMulFloatNVFP4Block16(x, weight, *GetEmptyData(), y, 1,
                                                     weight.dims[1], weight.dims[0]);
                ready = weight.IsRepacked;
            } else {
                ready = FastllmCudaTryMarlinHalfMatMulFloatNVFP4Block16(x, weight, *GetEmptyData(), y, 1,
                                                                        weight.dims[1], weight.dims[0]);
            }
        } catch (...) {
            FastllmCudaSetNcclForceSync(oldSync);
            throw;
        }
        FastllmCudaSetNcclForceSync(oldSync);
        printf("[Qwen3.5 draft NVFP4] %s fast layout: %s\n", weight.name.c_str(),
               ready ? "ready" : "generic fallback");
    }

    static bool Qwen35CopyOrQuantizeDraftHead(const Data &target, Data &draft) {
        if (target.dataType != NVFP4_BLOCK_16)
            return FastllmCudaQuantizeLinearWeightNVFP4Block16(target, draft);
        if (target.IsRepacked) return false;
        // Preparing the fast draft layout modifies the packed bytes in place.
        // Verification still needs the target's original rows and scales.
        draft.CopyFrom(target);
        draft.blockK = target.blockK;
        draft.blockM = target.blockM;
        draft.scales = target.scales;
        return true;
    }

    static bool Qwen35QuantizeDraftWeights(const std::vector<Data*> &weights, bool prepareHalfLayout = true) {
        struct RestoreDevice {
            int previous = FastllmCudaGetDevice();
            ~RestoreDevice() { if (previous >= 0) FastllmCudaSetDevice(previous); }
        } restore;
        std::vector<Data*> locals;
        for (Data *w : weights) {
            if (w->multiDeviceData) {
                if (w->multiDeviceDatas.empty()) return false;
                for (const auto &entry : w->multiDeviceDatas) locals.push_back(entry.second);
            } else {
                locals.push_back(w);
            }
        }
        for (Data *w : locals) {
            if (!w || w->multiDeviceData || w->isFake || w->cudaDataBorrowed ||
                w->dataDevice != DataDevice::CUDA || w->dataDeviceIds.size() != 1 ||
                !w->cudaData || w->dims.size() != 2 ||
                (w->dataType != DataType::FLOAT16 && w->dataType != DataType::BFLOAT16)) return false;
            FastllmCudaSetDevice(w->dataDeviceIds[0]);
            if (!FastllmCudaMarlinNVFP4Supported(w->dims[0], w->dims[1])) return false;
        }
        std::vector<Data> converted(locals.size());
        for (size_t i = 0; i < locals.size(); ++i) {
            if (!FastllmCudaQuantizeLinearWeightNVFP4Block16(*locals[i], converted[i])) return false;
        }
        for (size_t i = 0; i < locals.size(); ++i) {
            Data &w = *locals[i], &q = converted[i];
            const int device = w.dataDeviceIds[0];
            FastllmCudaSetDevice(device);
            q.name = w.name;
            q.tpPackType = w.tpPackType;
            q.tpLinearType = w.tpLinearType;
            const auto scales = q.scales;
            w.CopyFrom(q);
            w.blockK = 1; w.blockM = 16; w.scales = scales;
            w.weightType = WeightType::LINEAR; w.isModelWeight = true;
            if (prepareHalfLayout) Qwen35PrepareDraftNvfp4Layout(w, device);
        }
        for (Data *w : weights) {
            if (w->multiDeviceData) {
                w->dataType = DataType::NVFP4_BLOCK_16;
                w->blockK = 1; w->blockM = 16;
                w->UpdateUnitSize();
            }
        }
        return true;
    }

    // Preserve the original GGUF encoding: shortlist selection changes only
    // the available draft tokens, never the target head or quantization error.
    static bool Qwen35GatherGgufDraftRows(const Data &source, Data &output,
                                        const std::vector<int> &rows, int device) {
        if (source.dataType != DataType::DATA_GGUF_FORMAT || source.IsRepacked ||
            source.ggmlType < 0 || source.ggmlType >= GGML_TYPE_COUNT ||
            source.ggmlTensor == nullptr ||
            source.multiDeviceData || source.dataDevice != DataDevice::CUDA ||
            source.cudaData == nullptr || source.dataDeviceIds != std::vector<int>{device} ||
            source.dims.size() != 2 || source.dims[0] <= 0 || source.dims[1] <= 0 ||
            rows.empty() || rows.size() > (size_t)source.dims[0]) return false;
        for (int row : rows) if (row < 0 || row >= source.dims[0]) return false;
        const auto *tensor = static_cast<const ggml_tensor*>(source.ggmlTensor);
        // GGUF loaders may leave Data::strides as {1}; packed row layout is
        // described by ggml's byte strides, not the logical Data strides.
        if (tensor->type != source.ggmlType || tensor->ne[0] != source.dims[1] ||
            tensor->ne[1] != source.dims[0] || tensor->ne[2] != 1 || tensor->ne[3] != 1)
            return false;
        const int64_t blockSize = ggml_blck_size(tensor->type);
        const size_t typeSize = ggml_type_size(tensor->type);
        if (blockSize <= 0 || typeSize == 0 || tensor->nb[0] != typeSize ||
            source.dims[1] % blockSize != 0) return false;
        const size_t rowBytes = ggml_row_size(tensor->type, source.dims[1]);
        if (tensor->nb[1] != rowBytes || source.GetBytes() != rowBytes * source.dims[0])
            return false;
        output.dataType = source.dataType;
        output.ggmlType = source.ggmlType;
        output.isGGUFData = true;
        output.disableGGUFRepack = source.disableGGUFRepack;
        output.forceGGUFFp32Dequant = source.forceGGUFFp32Dequant;
        output.Resize({(int)rows.size(), source.dims[1]});
        output.ToDevice(DataDevice::CUDA, std::vector<int>{device});
        output.Allocate(false);
        if (output.cudaData == nullptr || output.GetBytes() != rows.size() * rowBytes)
            return false;
        std::vector<void*> destinations;
        std::vector<const void*> sources;
        std::vector<size_t> sizes;
        // Adjacent selected rows form one copy span. The existing bounded
        // batched-copy kernel also handles non-contiguous IDs and padding.
        for (size_t begin = 0; begin < rows.size();) {
            size_t end = begin + 1;
            while (end < rows.size() && rows[end] == rows[begin] + (int)(end - begin)) ++end;
            destinations.push_back((uint8_t*)output.cudaData + begin * rowBytes);
            sources.push_back((const uint8_t*)source.cudaData + (size_t)rows[begin] * rowBytes);
            sizes.push_back((end - begin) * rowBytes);
            begin = end;
        }
        const bool copied = FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
            destinations.data(), sources.data(), sizes.data(), (int)sizes.size());
        // Preparation runs once. Complete all copies before publishing the
        // new head, including the failure path that releases its allocation.
        FastllmCudaSyncCurrentThreadStream();
        return copied && !FastllmCudaGetThreadError();
    }

    bool DraftWeights::PrepareDFlashDraftShortlist(const std::vector<int> &devices) {
        if (!dflashDraftTokenIds.empty()) dflashDraftLmHeads.clear();
        dflashDraftTokenIds.clear();
        const char *path = std::getenv("FASTLLM_DFLASH_DRAFT_TOKEN_IDS");
        if (!path || !*path || std::string(path) == "0") return false;
        const int previousDevice = FastllmCudaGetDevice();
        struct Restore {
            int device;
            ~Restore() { if (device >= 0) FastllmCudaSetDevice(device); }
        } restore{previousDevice};
        Data &head = DFlashLmHead();
        if (devices.size() == 1 && !head.multiDeviceData) {
            std::vector<int> ids;
            mtp_shortlist::Shard plan;
            const auto bias = weight.weight.find("lm_head.bias");
            const bool gguf = head.dataType == DataType::DATA_GGUF_FORMAT;
            bool valid = head.dims.size() == 2 && dflashSelectorTopK > 0 &&
                (bias == weight.weight.end() || bias->second.dims.empty()) &&
                mtp_shortlist::Read(path, head.dims[0], ids) &&
                mtp_shortlist::Project(ids, {{0, head.dims[0]}},
                    head.dims[0], head.dims[0], plan) &&
                plan.logicalSize >= dflashSelectorTopK &&
                (gguf || FastllmCudaMarlinNVFP4Supported((int)plan.rows.size(), head.dims[1]));
            const int device = devices.front();
            std::unordered_map<int, Data> pending;
            if (valid) {
                FastllmCudaSetDevice(device);
                valid = gguf ? Qwen35GatherGgufDraftRows(head, pending[device], plan.rows, device) :
                    FastllmCudaQuantizeLinearWeightNVFP4Block16Rows(head, pending[device], plan.rows);
            }
            if (!valid) {
                printf("[Qwen3.5 DFlash2 shortlist] invalid or unsupported single-GPU shortlist; using full vocabulary.\n");
                return false;
            }
            Data &q = pending.at(device);
            q.name = "dflash.draft_lm_head_shortlist.cuda:" + std::to_string(device);
            q.weightType = WeightType::LINEAR;
            q.isModelWeight = true;
            if (!gguf) Qwen35PrepareDraftNvfp4Layout(q, device);
            const uint64_t bytes = q.GetBytes();
            const size_t paddedRows = plan.rows.size();
            plan.tokenIds.resize(plan.logicalSize);
            dflashDraftLmHeads.swap(pending);
            dflashDraftTokenIds[device] = std::move(plan.tokenIds);
            printf("[Qwen3.5 DFlash2 shortlist] GPU %d: selected=%d padded=%zu source=%d.\n",
                device, plan.logicalSize, paddedRows, head.dims[0]);
            printf("[Qwen3.5 DFlash2 shortlist] ready: %zu/%d tokens, %.3f GB extra; greedy only, full heads retained.\n",
                ids.size(), head.dims[0], bytes / 1.0e9);
            fflush(stdout);
            return true;
        }
        std::vector<int> ids;
        std::map<int, mtp_shortlist::Shard> plans;
        bool valid = devices.size() > 1 && head.multiDeviceData && head.dims.size() == 2 &&
            dflashSelectorTopK > 0 && mtp_shortlist::Read(path, head.dims[0], ids);
        auto bias = weight.weight.find("lm_head.bias");
        valid = valid && (bias == weight.weight.end() || bias->second.dims.empty());
        size_t selected = 0;
        for (int device : devices) {
            if (!valid) break;
            auto local = head.multiDeviceDatas.find(device);
            auto scheme = threadTpLmHeadScheme.find(device);
            valid = local != head.multiDeviceDatas.end() && local->second &&
                local->second->dims.size() == 2 && scheme != threadTpLmHeadScheme.end() &&
                scheme->second.size() == 1 && mtp_shortlist::Project(ids, scheme->second,
                    local->second->dims[0], head.dims[0], plans[device]);
            if (valid) {
                const auto &plan = plans.at(device);
                // Every rank must supply a complete top-k. Unsupported/empty
                // shards fall back together; do not merge sentinel token IDs.
                valid = plan.logicalSize >= dflashSelectorTopK &&
                    FastllmCudaMarlinNVFP4Supported((int)plan.rows.size(), local->second->dims[1]);
                selected += plan.logicalSize;
            }
        }
        valid = valid && selected == ids.size();
        std::unordered_map<int, Data> pending;
        for (int device : devices) {
            if (!valid) break;
            FastllmCudaSetDevice(device);
            Data &q = pending[device];
            valid = FastllmCudaQuantizeLinearWeightNVFP4Block16Rows(
                *head.multiDeviceDatas.at(device), q, plans.at(device).rows);
            if (!valid) break;
            q.name = "dflash.draft_lm_head_nvfp4_shortlist.cuda:" + std::to_string(device);
            q.weightType = WeightType::LINEAR;
            q.isModelWeight = true;
            Qwen35PrepareDraftNvfp4Layout(q, device);
        }
        if (!valid) {
            printf("[Qwen3.5 DFlash2 shortlist] invalid or unsupported TP shortlist; using full vocabulary.\n");
            return false;
        }
        dflashDraftLmHeads.swap(pending);
        size_t bytes = 0;
        for (int device : devices) {
            auto &plan = plans.at(device);
            printf("[Qwen3.5 DFlash2 shortlist] GPU %d: selected=%d padded=%zu source=%d.\n",
                device, plan.logicalSize, plan.rows.size(), head.multiDeviceDatas.at(device)->dims[0]);
            plan.tokenIds.resize(plan.logicalSize);
            dflashDraftTokenIds[device] = std::move(plan.tokenIds);
            bytes += dflashDraftLmHeads.at(device).GetBytes();
        }
        printf("[Qwen3.5 DFlash2 shortlist] ready: %zu/%d tokens, %.3f GB extra; greedy only, target head retained.\n",
            ids.size(), head.dims[0], bytes / 1.0e9);
        fflush(stdout);
        return true;
    }

    void DraftWeights::MapDFlashShortlistCandidates(Data &candidates) const {
        AssertInFastLLM(candidates.dataDevice == DataDevice::CPU &&
            candidates.dataType == DataType::FLOAT32 && candidates.Count(0) % 2 == 0,
            "DFlash shortlist candidates must be host token/score pairs.\n");
        const Data &head = dflashTargetLmHead ? *dflashTargetLmHead : weight.weight.at("lm_head.weight");
        const bool single = !head.multiDeviceData;
        float *pairs = reinterpret_cast<float*>(candidates.cpuData);
        for (uint64_t i = 0; i < candidates.Count(0); i += 2) {
            const int proxy = (int)(pairs[i] + 1.0e-3f);
            int token = -1;
            for (const auto &entry : dflashDraftTokenIds) {
                const int start = single ? 0 : threadTpLmHeadScheme.at(entry.first)[0].first;
                token = mtp_shortlist::MapProxyId(proxy, start, entry.second);
                if (token >= 0) break;
            }
            AssertInFastLLM(token >= 0, "DFlash shortlist candidate ID outside logical rows.\n");
            pairs[i] = (float)token;
        }
    }

    void DraftWeights::PrepareDFlashWeightsForDevice(int device) {
        if (!HasDFlashWeights()) {
            return;
        }
        if (dflashWeightsPrepared && dflashWeightsPreparedDevice == device) {
            PrepareDFlashBackboneTensorParallelWeights(device);
            return;
        }
        if (!dflashDraftTokenIds.empty()) {
            dflashDraftLmHeads.clear();
            dflashDraftTokenIds.clear();
        }
        const bool useFp16LinearWeights =
            Qwen35DFlashFp16LinearWeightsEnabledFor(device);
        std::set<std::string> deferredTpLinearWeights;
        std::vector<int> tpDevices;
        std::map<int, int> tpRatios;
        if (!dflashTpBackboneDecisionMade &&
            GetQwen35GPUForwardDevices(
                this->deviceMap, tpDevices, tpRatios) &&
            !tpDevices.empty() && tpDevices.front() == device &&
            Qwen35DFlashBackboneTpEnabledFor(tpDevices, tpRatios)) {
            for (const auto &item : weight.weight) {
                if (!Qwen35DFlashTpLinearEligible(
                        item.first, item.second)) {
                    continue;
                }
                deferredTpLinearWeights.insert(item.first);
                if (!Qwen35DFlashTpPairedMlpRequested()) {
                    continue;
                }
                const std::string downName =
                    Qwen35DFlashTpDownWeightName(item.first);
                auto downIt = weight.weight.find(downName);
                if (downIt != weight.weight.end() &&
                    Qwen35DFlashTpPairedMlpEligible(
                        item.second, downIt->second, tpDevices)) {
                    deferredTpLinearWeights.insert(downName);
                }
            }
        }
        auto move = [&](const std::string &name) {
            auto it = weight.weight.find(name);
            if (it != weight.weight.end() && !it->second.dims.empty()) {
                it->second.ToDevice(DataDevice::CUDA, {device}, true);
            }
        };
        int convertedLinearWeights = 0;
        auto moveLinear = [&](const std::string &name) {
            auto it = weight.weight.find(name);
            if (it == weight.weight.end() || it->second.dims.empty()) {
                return;
            }
            // TP-owned MLP weights are split directly from their CPU/mmap
            // source. Moving all ten full tensors here makes GPU 0 retain a
            // roughly 2.5 GiB allocator high-water mark even after splitting.
            if (deferredTpLinearWeights.count(name) != 0) {
                return;
            }
            // A temporary BF16 gate/up is four times larger than its packed
            // replacement. Do not let a graph pin this oversized upload buffer.
            if (fastq4::MappedExperts::active() && !it->second.cudaData &&
                    it->second.dataType == BFLOAT16 && name.find(".mlp.gateup_proj.") != std::string::npos)
                it->second.directMemory = true;
            it->second.ToDevice(DataDevice::CUDA, {device}, true);
            if (it->second.dataType == FP8_E4M3 && Qwen35DFlashMlpDown(it->second))
                FastllmCudaPrepareFp8MarlinWideLinear(it->second);
            if (useFp16LinearWeights &&
                it->second.dataType == DataType::BFLOAT16) {
                ToDataType(it->second, DataType::FLOAT16);
                convertedLinearWeights++;
            }
        };
        moveLinear("dflash.fc.weight");
        move("dflash.hidden_norm.weight");
        move("dflash.norm.weight");
        moveLinear("dflash.candidate_selector.hidden_projection.weight");
        auto fusedKvQkvIt = weight.weight.find(
            "dflash.fused_kv_qkv.weight");
        if (fusedKvQkvIt != weight.weight.end()) {
            moveLinear("dflash.fused_kv_qkv.weight");
            Data &fusedWeight = fusedKvQkvIt->second;
            const int qRows = dflashHeads * dflashHeadDim;
            const int kvRows = dflashKvHeads * dflashHeadDim;
            const int allKvRows = dflashLayers * 2 * kvRows;
            const int qkvRows = qRows + 2 * kvRows;
            AssertInFastLLM(
                fusedWeight.dims.size() == 2 &&
                    fusedWeight.dims[0] ==
                        allKvRows + dflashLayers * qkvRows &&
                    fusedWeight.dims[1] == embed_dim,
                "DFlash fused KV/QKV weight shape is invalid.\n");
            const size_t rowBytes =
                fusedWeight.GetBytes() / fusedWeight.dims[0];
            Data &allKvWeight = weight["dflash.all_kv.weight"];
            allKvWeight.FakeFrom(fusedWeight, 0);
            allKvWeight.Resize({allKvRows, embed_dim});
            allKvWeight.dataDeviceIds = fusedWeight.dataDeviceIds;
            allKvWeight.name = "dflash.all_kv.weight";
            allKvWeight.isModelWeight = true;
            for (int layerIndex = 0; layerIndex < dflashLayers;
                 layerIndex++) {
                const std::string name = "dflash.layers." +
                    std::to_string(layerIndex) +
                    ".self_attn.mergeqkv.weight";
                Data &layerWeight = weight[name];
                const size_t offsetRows = (size_t)allKvRows +
                    (size_t)layerIndex * qkvRows;
                layerWeight.FakeFrom(
                    fusedWeight, offsetRows * rowBytes);
                layerWeight.Resize({qkvRows, embed_dim});
                layerWeight.dataDeviceIds = fusedWeight.dataDeviceIds;
                layerWeight.name = name;
                layerWeight.isModelWeight = true;
            }
        }
        for (int layerIndex = 0; layerIndex < dflashLayers; layerIndex++) {
            const std::string prefix =
                "dflash.layers." + std::to_string(layerIndex) + ".";
            for (const std::string &suffix : {
                     "input_layernorm.weight",
                     "post_attention_layernorm.weight",
                     "self_attn.q_norm.weight",
                     "self_attn.k_norm.weight",
                     "attention_conv.base_kernel",
                     "mlp_conv.base_kernel"}) {
                move(prefix + suffix);
            }
            for (const std::string &suffix : {
                     "self_attn.o_proj.weight",
                     "mlp.down_proj.weight",
                     "attention_conv.kernel_projection.weight",
                     "mlp_conv.kernel_projection.weight"}) {
                moveLinear(prefix + suffix);
            }
            if (weight.weight.find(prefix + "self_attn.mergeqkv.weight") !=
                weight.weight.end()) {
                moveLinear(prefix + "self_attn.mergeqkv.weight");
            } else {
                moveLinear(prefix + "self_attn.q_proj.weight");
                moveLinear(prefix + "self_attn.k_proj.weight");
                moveLinear(prefix + "self_attn.v_proj.weight");
            }
            if (weight.weight.find(prefix + "mlp.gateup_proj.weight") !=
                weight.weight.end()) {
                moveLinear(prefix + "mlp.gateup_proj.weight");
            } else {
                moveLinear(prefix + "mlp.gate_proj.weight");
                moveLinear(prefix + "mlp.up_proj.weight");
            }
        }
        if (convertedLinearWeights > 0) {
            std::printf(
                "[Qwen3.5 DFlash2] converted %d BF16 linear weights to "
                "FP16 for the pre-Ampere mixed GEMM path.\n",
                convertedLinearWeights);
            std::fflush(stdout);
        }
        if (fusedKvQkvIt != weight.weight.end() &&
            Qwen35EnvDefaultEnabled(
                "FASTLLM_CUDA_DFLASH_FUSED_KV_MATERIALIZE")) {
            Data &allKNorm = weight["dflash.all_k_norm.weight"];
            ::fastllm::Qwen3CudaPrepareLocalOutput(allKNorm, device);
            allKNorm.dataType = DataType::FLOAT32;
            allKNorm.UpdateUnitSize();
            allKNorm.Resize({dflashLayers, dflashHeadDim});
            allKNorm.Allocate(false);
            const size_t layerBytes =
                (size_t)dflashHeadDim * sizeof(float);
            for (int layerIndex = 0; layerIndex < dflashLayers;
                 layerIndex++) {
                const std::string name = "dflash.layers." +
                    std::to_string(layerIndex) +
                    ".self_attn.k_norm.weight";
                Data &layerNorm = weight[name];
                AssertInFastLLM(
                    layerNorm.dataDevice == DataDevice::CUDA &&
                        layerNorm.dataType == DataType::FLOAT32 &&
                        layerNorm.dims ==
                            std::vector<int>({dflashHeadDim}) &&
                        layerNorm.cudaData != nullptr,
                    "DFlash K norm weight shape is invalid.\n");
                FastllmCudaCopyFromDeviceToDevice(
                    (uint8_t*)allKNorm.cudaData +
                        (size_t)layerIndex * layerBytes,
                    layerNorm.cudaData, layerBytes);
            }
            allKNorm.name = "dflash.all_k_norm.weight";
            allKNorm.isModelWeight = true;
        }
        // Keep the canonical tables for host selection. Single-GPU sampled
        // proposals can upload them once, subject to the device budget.
        weight["dflash.candidate_selector.predecessor_codebook"].ToDevice(
            DataDevice::CPU);
        weight["dflash.candidate_selector.successor_codebook"].ToDevice(
            DataDevice::CPU);
        const std::string quantMode = Qwen35DraftQuantMode();
        if (quantMode != "off") {
            auto supported = [&](const Data &w) {
                return !w.multiDeviceData && w.dims.size() == 2 &&
                    w.dataDevice == DataDevice::CUDA && w.cudaData &&
                    FastllmCudaMarlinNVFP4Supported(w.dims[0], w.dims[1]);
            };
            if (quantMode == "nvfp4") {
                // These projections are views into the fused BF16 allocation.
                // Keep that allocation and its view metadata intact; only the
                // draft linear adapter uses the independent quantized copies.
                std::vector<std::string> viewNames = {"dflash.all_kv.weight"};
                for (int layer = 0; layer < dflashLayers; ++layer) {
                    viewNames.push_back("dflash.layers." + std::to_string(layer) +
                                        ".self_attn.mergeqkv.weight");
                }
                for (const auto &name : viewNames) {
                    auto source = weight.weight.find(name);
                    if (source == weight.weight.end() || !supported(source->second)) continue;
                    Data &q = dflashNvfp4ViewWeights[name];
                    if (!q.dims.empty()) q.ToDevice(DataDevice::CUDA, {device}, true);
                    if (q.dims.empty() && !FastllmCudaQuantizeLinearWeightNVFP4Block16(source->second, q)) {
                        dflashNvfp4ViewWeights.erase(name);
                        continue;
                    }
                    q.name = name + ".draft_nvfp4";
                    q.weightType = WeightType::LINEAR;
                    q.isModelWeight = true;
                    Qwen35PrepareDraftNvfp4Layout(q, device);
                }
                // Start with owning projections. The fused KV/QKV weights
                // and their byte-offset views retain their original layout.
                std::vector<std::string> names = {"dflash.fc.weight"};
                for (int layer = 0; layer < dflashLayers; ++layer) {
                    const std::string prefix = "dflash.layers." + std::to_string(layer) + ".";
                    for (const char *suffix : {"self_attn.o_proj.weight",
                            "mlp.gateup_proj.weight", "mlp.gate_proj.weight",
                            "mlp.up_proj.weight", "mlp.down_proj.weight",
                            "attention_conv.kernel_projection.weight",
                            "mlp_conv.kernel_projection.weight"}) {
                        names.push_back(prefix + suffix);
                    }
                }
                // Batched controller projections benefit from BF16 split-K GEMM.
                // Single-request and low-memory deployments keep the smaller packed weights.
                const bool keepControllers = maxBatch != 1 && !GetLowMemMode() &&
                    FastllmCudaRuntimeArch() == 120 && !std::getenv("FASTLLM_DRAFT_QUANT");
                for (const auto &name : names) {
                    auto it = weight.weight.find(name);
                    if (it == weight.weight.end()) continue;
                    Data &w = it->second;
                    if (keepControllers && w.dataType == DataType::BFLOAT16 && Qwen35DFlashControllerProjection(name))
                        continue;
                    if (!w.multiDeviceData) Qwen35QuantizeDraftWeights({&w}, !Qwen35DFlashMlpDown(w));
                }
            }
            Data &head = DFlashLmHead();
            if (!head.multiDeviceData && supported(head)) {
                PrepareDFlashDraftShortlist({device});
            }
            if (head.multiDeviceData && !PrepareDFlashDraftShortlist(tpDevices)) {
                for (int tpDevice : tpDevices) {
                    auto local = head.multiDeviceDatas.find(tpDevice);
                    if (local == head.multiDeviceDatas.end() || !local->second) continue;
                    FastllmCudaSetDevice(tpDevice);
                    if (!supported(*local->second)) continue;
                    Data &q = dflashDraftLmHeads[tpDevice];
                    if (q.dims.empty() && !Qwen35CopyOrQuantizeDraftHead(*local->second, q)) {
                        dflashDraftLmHeads.erase(tpDevice);
                        continue;
                    }
                    q.name = "dflash.draft_lm_head_nvfp4.cuda:" + std::to_string(tpDevice);
                    q.weightType = WeightType::LINEAR;
                    q.isModelWeight = true;
                    Qwen35PrepareDraftNvfp4Layout(q, tpDevice);
                }
                FastllmCudaSetDevice(device);
                printf("[Qwen3.5 DFlash2 NVFP4] %zu/%zu draft head shards; target head retained.\n",
                       dflashDraftLmHeads.size(), tpDevices.size());
            }
            if (!dflashNvfp4DraftLmHead.dims.empty()) {
                dflashNvfp4DraftLmHead.ToDevice(DataDevice::CUDA, {device}, true);
                Qwen35PrepareDraftNvfp4Layout(dflashNvfp4DraftLmHead, device);
            }
            // Strict mixed inference reuses the resident FP8 target head for
            // full-vocabulary proposals. Rejection uses the probabilities from that head.
            const bool sharedHead = fastq4::MappedExperts::active() && !std::getenv("FASTLLM_DRAFT_QUANT") &&
                head.dataType == DataType::FP8_E4M3 && !head.multiDeviceData && head.dims.size() == 2 &&
                FastllmCudaCutlassCanLinearFP8E4M3Block128(head, DataType::BFLOAT16,
                    std::max(8,dflashCheckpointBlockSize), head.dims[1], head.dims[0]);
            if (!sharedHead && dflashNvfp4DraftLmHead.dims.empty() && supported(head) &&
                (head.dataType != DataType::DATA_GGUF_FORMAT || dflashDraftTokenIds.empty())) {
                const bool converted = Qwen35CopyOrQuantizeDraftHead(
                    head, dflashNvfp4DraftLmHead);
                if (converted) {
                    dflashNvfp4DraftLmHead.name = "dflash.draft_lm_head_nvfp4";
                    dflashNvfp4DraftLmHead.weightType = WeightType::LINEAR;
                    dflashNvfp4DraftLmHead.isModelWeight = true;
                    Qwen35PrepareDraftNvfp4Layout(dflashNvfp4DraftLmHead, device);
                    printf("[Qwen3.5 DFlash2 NVFP4] draft head [%d,%d]; target head retained.\n",
                           dflashNvfp4DraftLmHead.dims[0], head.dims[1]);
                } else {
                    dflashNvfp4DraftLmHead.FreeSpace();
                    dflashNvfp4DraftLmHead.dims.clear();
                    printf("[Qwen3.5 DFlash2 NVFP4] head conversion unavailable; using original weights.\n");
                }
            }
            fflush(stdout);
        }
        const auto originalHead = weight.weight.find(QwenDFlashCheckpointHead);
        if (originalHead != weight.weight.end() && dflashTargetLmHead == &originalHead->second &&
            !dflashNvfp4DraftLmHead.dims.empty()) {
            dflashTargetLmHead = &dflashNvfp4DraftLmHead;
            weight.weight.erase(originalHead);
        }
        dflashWeightsPrepared = true;
        dflashWeightsPreparedDevice = device;
        PrepareDFlashBackboneTensorParallelWeights(device);
    }

    void DraftWeights::PrepareDFlashBackboneTensorParallelWeights(
            int device) {
        if (!Qwen35DFlashBackboneTpRequested() ||
            !dflashWeightsPrepared || dflashWeightsPreparedDevice != device ||
            dflashTpBackboneDecisionMade) {
            return;
        }
        std::vector<int> devices;
        std::map<int, int> ratios;
        if (!GetQwen35GPUForwardDevices(
                this->deviceMap, devices, ratios) || devices.empty() ||
            devices.front() != device) {
            return;
        }
        dflashTpBackboneDecisionMade = true;
        if (!Qwen35DFlashBackboneTpEnabledFor(devices, ratios)) {
            std::printf(
                "[Qwen3.5 DFlash2] backbone TP skipped: the default "
                "topology is unsupported; set "
                "FASTLLM_CUDA_DFLASH_TP_BACKBONE=force before model load "
                "to override.\n");
            std::fflush(stdout);
            return;
        }

        const int previousDevice = FastllmCudaGetDevice();
        int shardedWeights = 0;
        int pairedMlps = 0;
        int outputGatherWeights = 0;
        int convertedTpWeights = 0;
        uint64_t shardedBytes = 0;
        std::set<std::string> pairedGateupNames;
        const bool useFp16LinearWeights =
            Qwen35DFlashFp16LinearWeightsEnabledFor(device);
        auto convertTpShardsToFp16 = [&](Data &linearWeight) {
            if (!useFp16LinearWeights ||
                linearWeight.dataType != DataType::BFLOAT16) {
                return;
            }
            AssertInFastLLM(
                Qwen35DFlashHasTpShards(linearWeight, devices),
                "DFlash FP16 TP conversion requires complete shards for " +
                    linearWeight.name + ".\n");
            for (int tpDevice : devices) {
                Data *local = linearWeight.multiDeviceDatas.at(tpDevice);
                AssertInFastLLM(
                    local != nullptr &&
                        local->dataType == DataType::BFLOAT16,
                    "DFlash FP16 TP conversion found an invalid local "
                    "shard for " + linearWeight.name + ".\n");
                FastllmCudaSetDevice(tpDevice);
                ToDataType(*local, DataType::FLOAT16);
            }
            // SplitMultiCudaWeight keeps the parent as logical metadata and
            // may release its source CPU storage. All runtime reads use the
            // distributed local tensors after this point.
            linearWeight.dataType = DataType::FLOAT16;
            linearWeight.UpdateUnitSize();
            convertedTpWeights++;
        };

        if (Qwen35DFlashTpPairedMlpRequested()) {
            for (auto &item : weight.weight) {
                Data &gateup = item.second;
                if (!Qwen35DFlashTpLinearEligible(item.first, gateup)) {
                    continue;
                }
                const std::string downName =
                    Qwen35DFlashTpDownWeightName(item.first);
                auto downIt = weight.weight.find(downName);
                if (downIt == weight.weight.end() ||
                    !Qwen35DFlashTpPairedMlpEligible(
                        gateup, downIt->second, devices)) {
                    continue;
                }
                Data &down = downIt->second;
                gateup.tpLinearType = TP_LINEAR_ROW;
                gateup.tpPackType = TP_PACK_GATEUP;
                down.tpLinearType = TP_LINEAR_COLUMN;

                if (gateup.multiDeviceData || down.multiDeviceData) {
                    AssertInFastLLM(
                        Qwen35DFlashHasTpShards(gateup, devices) &&
                            Qwen35DFlashHasTpShards(down, devices),
                        "DFlash paired MLP TP found an incomplete existing "
                        "shard set for " + item.first + ".\n");
                } else {
                    std::vector<int> deviceCopy = devices;
                    DivisionScheme gateupScheme =
                        BuildMultiCudaRowSplitScheme(
                            gateup, deviceCopy, ratios);
                    BalanceMultiCudaPairedHalfDivisionSchemeSizesByLayer(
                        item.first, devices, gateupScheme,
                        gateup.dims[0] / 2, true);
                    DivisionScheme downScheme =
                        ExtractQwen35FirstRangeScheme(gateupScheme);
                    Data emptyBias;
                    AssertInFastLLM(
                        SplitMultiCudaWeight(
                            gateup, emptyBias, deviceCopy, gateupScheme, 0,
                            true, true),
                        "DFlash paired MLP TP failed to split " +
                            item.first + ".\n");
                    deviceCopy = devices;
                    AssertInFastLLM(
                        SplitMultiCudaWeight(
                            down, emptyBias, deviceCopy, downScheme, 1,
                            true, true),
                        "DFlash paired MLP TP failed to split " +
                            downName + ".\n");
                }
                convertTpShardsToFp16(gateup);
                convertTpShardsToFp16(down);
                pairedGateupNames.insert(item.first);
                pairedMlps++;
                shardedWeights += 2;
                shardedBytes += gateup.GetBytes() + down.GetBytes();
            }
        }

        for (auto &item : weight.weight) {
            Data &linearWeight = item.second;
            if (!Qwen35DFlashTpLinearEligible(
                    item.first, linearWeight) ||
                pairedGateupNames.count(item.first) != 0) {
                continue;
            }
            if (linearWeight.multiDeviceData) {
                AssertInFastLLM(
                    Qwen35DFlashHasTpShards(linearWeight, devices),
                    "DFlash TP found an incomplete existing shard set for " +
                        item.first + ".\n");
            } else {
                std::vector<int> deviceCopy = devices;
                DivisionScheme scheme = BuildMultiCudaRowSplitScheme(
                    linearWeight, deviceCopy, ratios);
                Data emptyBias;
                AssertInFastLLM(
                    SplitMultiCudaWeight(
                        linearWeight, emptyBias, deviceCopy, scheme, 0,
                        true, true),
                    "DFlash TP failed to split " + item.first + ".\n");
            }
            convertTpShardsToFp16(linearWeight);
            shardedWeights++;
            outputGatherWeights++;
            shardedBytes += linearWeight.GetBytes();
        }

        if (Qwen35DraftQuantMode() == "nvfp4") {
            for (auto &item : weight.weight) {
                Data &gateup = item.second;
                if (!Qwen35DFlashTpLinearEligible(item.first, gateup) ||
                    !Qwen35DFlashHasTpShards(gateup, devices)) continue;
                if (pairedGateupNames.count(item.first)) {
                    Qwen35QuantizeDraftWeights({&gateup, &weight[Qwen35DFlashTpDownWeightName(item.first)]});
                } else {
                    Qwen35QuantizeDraftWeights({&gateup});
                }
            }
        }
        dflashTpPreparedDevices = devices;
        dflashTpPreparedRatios = ratios;
        dflashTpBackbonePrepared = true;
        dflashTpPairedMlpPrepared = pairedMlps > 0;
        FastllmCudaSetDevice(device);
        std::printf(
            "[Qwen3.5 DFlash2] TP prepared: %d paired MLPs, "
            "%d output-gather weights, %d weights total, "
            "%.2f GiB logical, %zu CUDA ranks, min_weight=%llu MiB.\n",
            pairedMlps,
            outputGatherWeights,
            shardedWeights,
            (double)shardedBytes / 1073741824.0,
            devices.size(),
            (unsigned long long)(
                Qwen35DFlashTpMinWeightBytes() / 1048576ULL));
        if (convertedTpWeights > 0) {
            std::printf(
                "[Qwen3.5 DFlash2] converted %d sharded BF16 linear "
                "weights to FP16 after TP split.\n",
                convertedTpWeights);
        }
        std::fflush(stdout);
        if (previousDevice >= 0) {
            FastllmCudaSetDevice(previousDevice);
        }
    }

    static Qwen3CudaDirectRunner &Qwen35DFlashThreadLocalRunner(int device) {
        // The runner owns the CUDA operator table, not request tensors. Reuse
        // it on each worker/device instead of rebuilding the table per draft.
        static thread_local std::map<int, std::unique_ptr<Qwen3CudaDirectRunner>> runners;
        auto &runner = runners[device];
        if (runner == nullptr) {
            runner.reset(new Qwen3CudaDirectRunner(device));
        }
        return *runner;
    }

    void DraftWeights::RunDFlashLmHead(int device, Data &input, Data &originalHead,
                                      const Data &bias, Data &output, bool useShortlist) {
        auto selected = dflashDraftTokenIds.find(device);
        const bool compact = useShortlist && selected != dflashDraftTokenIds.end();
        // Automatic full-vocabulary proposals may use the resident checkpoint
        // head. Rejection always consumes q from the proposal actually sampled.
        if (!compact && !std::getenv("FASTLLM_DRAFT_QUANT") &&
            FastllmCudaTryFp8DraftScores(input, originalHead, bias, output)) return;
        Data *head = &originalHead;
        auto local = dflashDraftLmHeads.find(device);
        if (local != dflashDraftLmHeads.end() &&
            (selected == dflashDraftTokenIds.end() || compact)) {
            head = &local->second;
        } else if (!DFlashLmHead().multiDeviceData && !dflashNvfp4DraftLmHead.dims.empty()) {
            head = &dflashNvfp4DraftLmHead;
        }
        Qwen3CudaDirectRunner &runner = Qwen35DFlashThreadLocalRunner(device);
        Data halfInput;
        Data *source = &input;
        if (head->dataType == DataType::NVFP4_BLOCK_16 && input.dataType != DataType::FLOAT16) {
            halfInput.CopyFrom(input);
            qwen3cuda::Qwen3CudaToDataType(runner, halfInput, DataType::FLOAT16);
            source = &halfInput;
        }
        const bool trimPadding = compact && head->dims[0] != (int)selected->second.size();
        Data paddedOutput;
        Data &projection = trimPadding ? paddedOutput : output;
        qwen3cuda::Qwen3CudaLinear(runner, *source, *head, bias, projection);
        if (trimPadding) {
            // Padding repeats weights for GEMM alignment. It must be removed
            // before top-k so one token cannot occupy several candidate slots.
            qwen3cuda::Qwen3CudaSplit(runner, paddedOutput, -1, 0,
                (int)selected->second.size(), output);
        }
    }

    void DraftWeights::RunDFlashGateupLinear(
            int device, Data &input, Data &linearWeight, Data &output) {
        if (dflashTpBackbonePrepared &&
            dflashTpPreparedDevices.size() > 1 &&
            dflashTpPreparedDevices.front() == device &&
            Qwen35DFlashHasTpShards(
                linearWeight, dflashTpPreparedDevices)) {
            Executor &tpExecutor = Qwen35DFlashTpExecutor(
                dflashTpPreparedDevices, dflashTpPreparedRatios);
            Data halfInput;
            Data *source = &input;
            if (linearWeight.dataType == DataType::NVFP4_BLOCK_16 && input.dataType != DataType::FLOAT16) {
                ToDataType(input, halfInput, DataType::FLOAT16);
                source = &halfInput;
            }
            tpExecutor.Run(
                "Linear",
                {{"input", source},
                 {"weight", &linearWeight},
                 {"bias", GetEmptyData()},
                 {"output", &output}},
                {}, {{"forceOutputGather", 1}});
            FastllmCudaSetDevice(device);
            ToDataType(output, input.dataType);
            return;
        }
        RunDFlashLinear(input, linearWeight, *GetEmptyData(), output);
    }

    struct Qwen35DFlashTpMlpWorkspace {
        Data halfOutput, swigluOutput, gateupOutput;
    };

    bool DraftWeights::RunDFlashTensorParallelMlp(
            int device, Data &input, Data &gateupWeight,
            Data &downWeight, Data &output, Qwen35DFlashTpMlpWorkspace *workspace) {
        if (!dflashTpBackbonePrepared ||
            !dflashTpPairedMlpPrepared ||
            dflashTpPreparedDevices.size() <= 1 ||
            dflashTpPreparedDevices.front() != device ||
            gateupWeight.tpPackType != TP_PACK_GATEUP ||
            gateupWeight.tpLinearType != TP_LINEAR_ROW ||
            downWeight.tpLinearType != TP_LINEAR_COLUMN ||
            !Qwen35DFlashHasTpShards(
                gateupWeight, dflashTpPreparedDevices) ||
            !Qwen35DFlashHasTpShards(
                downWeight, dflashTpPreparedDevices)) {
            return false;
        }

        Executor &tpExecutor = Qwen35DFlashTpExecutor(
            dflashTpPreparedDevices, dflashTpPreparedRatios);
        std::optional<Qwen35DFlashTpMlpWorkspace> eagerWorkspace;
        auto &buffers = workspace ? *workspace : eagerWorkspace.emplace();
        // Ordered worker dispatch joins producer and completion streams with
        // events. This avoids the generic per-MLP device synchronizations;
        // the MultiCUDA MLP then defers replica reuse behind those waits.
        // Replica contents are not refreshed by MultiCUDA when the shape
        // is unchanged. Keep the changing input local to this invocation.
        Data halfInput;
        Data *source = &input;
        if (gateupWeight.dataType == DataType::NVFP4_BLOCK_16 && input.dataType != DataType::FLOAT16) {
            ToDataType(input, halfInput, DataType::FLOAT16);
            source = &halfInput;
        }
        Data &tpOutput = workspace ? buffers.halfOutput : output;
        Qwen35ScopedMultiCudaAsyncDispatch asyncDispatch;
        tpExecutor.Run(
            "MLP",
            {{"input", source},
             {"output", &tpOutput},
             {"weight0", &gateupWeight},
             {"bias0", GetEmptyData()},
             {"weight1", &downWeight},
             {"bias1", GetEmptyData()},
             {"w1", &buffers.swigluOutput},
             {"w3", &buffers.gateupOutput}},
            {}, {{"keepReplicatedOutput", workspace != nullptr}});
        FastllmCudaSetDevice(device);
        if (workspace) {
            // Keep the root reduction result separate from the stable BF16
            // consumer allocation retained by the local epilogue graph.
            ToDataType(*tpOutput.multiDeviceDatas.at(device), output, input.dataType);
        } else {
            ToDataType(output, input.dataType);
        }
        return true;
    }

    void DraftWeights::PrepareDFlashRotary(int device) {
        // Frequencies are independent of position. Keep the host powf rounding
        // of the original implementation, but never allocate a position table.
        const int halfDim = dflashHeadDim / 2;
        AssertInFastLLM(dflashHeadDim > 0 && dflashHeadDim % 2 == 0 &&
                           std::isfinite(dflashRopeTheta) && dflashRopeTheta > 0.0f,
                       "Invalid DFlash RoPE parameters.\n");
        if (dflashRopeInvFreq.dims != std::vector<int>({halfDim}) ||
            dflashRopeInvFreqTheta != dflashRopeTheta) {
            std::vector<float> frequencies(halfDim);
            for (int channel = 0; channel < halfDim; ++channel) {
                frequencies[channel] = 1.0f / std::pow(
                    dflashRopeTheta, (float)(channel * 2) / (float)dflashHeadDim);
            }
            dflashRopeInvFreq.CopyFrom(Data(
                DataType::FLOAT32, {halfDim}, frequencies));
            dflashRopeInvFreqTheta = dflashRopeTheta;
        }
        if (dflashRopeInvFreq.dataDevice != DataDevice::CUDA ||
            dflashRopeInvFreq.dataDeviceIds != std::vector<int>({device})) {
            dflashRopeInvFreq.ToDevice(DataDevice::CUDA, {device}, true);
        }
    }

    // Save verified prefixes before rollback can reuse the target hidden buffers.
    // Request offsets address the verification batch; absolute positions address RoPE.
    bool DraftWeights::GatherDFlashAcceptedHidden(int device, const std::vector<int> &offsets,
            const std::vector<int> &lengths, const std::vector<DFlashContext*> &contexts,
            Data &packet, Data &combined) {
        auto kv = weight.weight.find("dflash.all_kv.weight");
        auto norm = weight.weight.find("dflash.all_k_norm.weight");
        if (dflashHeadDim != 128 || dflashKvHeads <= 0 || dflashLayers <= 0 ||
            kv == weight.weight.end() || norm == weight.weight.end() ||
            norm->second.dims != std::vector<int>{dflashLayers, dflashHeadDim} ||
            norm->second.dataType != FLOAT32 ||
            kv->second.dims != std::vector<int>{dflashLayers * 2 * dflashKvHeads * dflashHeadDim, embed_dim} ||
            !Qwen35EnvDefaultEnabled("FASTLLM_CUDA_DFLASH_FUSED_KV_MATERIALIZE") ||
            !Qwen35EnvDefaultEnabled("FASTLLM_CUDA_DFLASH_DIRECT_KV_CACHE") ||
            speculativeDFlashHiddenStates.empty()) return false;

        const auto &first = speculativeDFlashHiddenStates.front();
        const auto sourceType = first.dataType;
        if ((sourceType != FLOAT16 && sourceType != BFLOAT16) ||
            first.dims.size() != 3 || first.dims[0] != 1 || first.dims[2] != embed_dim) return false;
        auto onDevice = [device](const Data &d) {
            return d.dataDevice == DataDevice::CUDA && d.cudaData &&
                   d.dataDeviceIds.size() == 1 && d.dataDeviceIds.front() == device;
        };
        if (!onDevice(norm->second) || norm->second.strides.size() != 2 ||
            norm->second.strides[0] != (size_t)dflashHeadDim || norm->second.strides[1] != 1 ||
            speculativeDFlashHiddenStates.size() > size_t(INT_MAX) / embed_dim) return false;
        std::vector<const void*> sources;
        for (const auto &f : speculativeDFlashHiddenStates) {
            if (f.dims != first.dims || f.dataType != sourceType || !onDevice(f) ||
                f.strides.size() != 3 || f.strides[1] != (size_t)embed_dim || f.strides[2] != 1) return false;
            sources.push_back(f.cudaData);
        }
        std::vector<FastllmDFlashAcceptedRow> rows;
        for (size_t b = 0; b < lengths.size(); ++b) {
            if (!contexts[b] || lengths[b] <= 0 || lengths[b] > dflashCheckpointBlockSize ||
                offsets[b] < 0 || offsets[b] > first.dims[1] - lengths[b] ||
                contexts[b]->committedTokens < 0 || contexts[b]->committedTokens > max_positions - lengths[b] ||
                contexts[b]->draftKeyValues.size() != (size_t)dflashLayers) return false;
            for (const auto &layer : contexts[b]->draftKeyValues) {
                const Data &k = layer.first, &v = layer.second;
                if (k.dims.size() != 3 || k.dims[0] != dflashKvHeads || k.dims[2] != dflashHeadDim ||
                    k.dims != v.dims) return false;
                for (const auto *c : {&k, &v}) {
                    if (c->dataType != FLOAT16 || !onDevice(*c) || c->strides.size() != 3 ||
                        c->strides[0] > INT_MAX || c->strides[1] != (size_t)dflashHeadDim ||
                        c->strides[2] != 1) return false;
                }
            }
            for (int j = 0; j < lengths[b]; ++j) rows.push_back({offsets[b] + j, int(b), j, contexts[b]->committedTokens + j});
        }
        const size_t rowBytes = rows.size() * sizeof(rows[0]);
        const size_t bytes = rowBytes + sources.size() * sizeof(sources[0]);
        if (contexts.size() > size_t(INT_MAX) / sizeof(FastllmDFlashKvView) / dflashLayers ||
            bytes > INT_MAX || rows.size() > size_t(INT_MAX) / (2 * dflashLayers * dflashKvHeads) ||
            rows.size() > size_t(INT_MAX) / sources.size()) return false;

        FastllmCudaSetDevice(device);
        Qwen3CudaPrepareLocalOutput(packet, device);
        packet.dataType = INT8;
        packet.UpdateUnitSize();
        packet.Resize({int(bytes)});
        packet.Allocate(false);
        std::vector<uint8_t> host(bytes);
        memcpy(host.data(), rows.data(), rowBytes);
        memcpy(host.data() + rowBytes, sources.data(), bytes - rowBytes);
        FastllmCudaCopyMtpHostInput(packet.cudaData, host.data(), bytes);
        Qwen3CudaPrepareLocalOutput(combined, device);
        combined.dataType = weight["dflash.fc.weight"].dataType == NVFP4_BLOCK_16 ? FLOAT16 : BFLOAT16;
        combined.UpdateUnitSize();
        combined.Resize({1, int(rows.size()), embed_dim * int(sources.size())});
        // Round capacity to draft blocks so different rejection positions reuse
        // the same pool slot. Only accepted rows participate in the projection.
        const size_t block = dflashCheckpointBlockSize;
        const size_t capacityRows = std::min(size_t(first.dims[1]), (rows.size() + block - 1) / block * block);
        combined.MallocSpace(capacityRows * combined.dims.back(), false);
        FastllmCudaDFlashGatherAccepted(static_cast<const FastllmDFlashAcceptedRow*>(packet.cudaData),
            combined.cudaData, rows.size(), sources.size(), embed_dim, sourceType == FLOAT16, combined.dataType == FLOAT16);
        return true;
    }

    void DraftWeights::AppendDFlashAcceptedBatch(int device, const std::vector<int> &lengths,
            const std::vector<DFlashContext*> &contexts, Data &packet, Data &combined) {
        FastllmCudaSetDevice(device);
        Qwen35ScopedGenericExecutor executor("cuda:" + std::to_string(device));
        PrepareDFlashWeightsForDevice(device);
        PrepareDFlashRotary(device);
        Data projected, normalized, kv;
        RunDFlashLinear(combined, weight["dflash.fc.weight"], *GetEmptyData(), projected);
        if (projected.dataType != BFLOAT16) ToDataType(projected, BFLOAT16);
        RMSNorm(projected, weight["dflash.hidden_norm.weight"], dflashRmsNormEps, normalized);
        Data &kvWeight = weight["dflash.all_kv.weight"];
        const size_t capacityRows = combined.expansionSize / combined.dims.back();
        Qwen3CudaPrepareLocalOutput(kv, device);
        kv.dataType = normalized.dataType;
        kv.Resize({1, combined.dims[1], kvWeight.dims[0]});
        kv.MallocSpace(capacityRows * kv.dims.back(), false);
        RunDFlashLinear(normalized, kvWeight, *GetEmptyData(), kv);
        if (kv.dataType != BFLOAT16) ToDataType(kv, BFLOAT16);
        const int unit = Qwen35DFlashCacheAllocationUnit(dflashSlidingWindow, dflashCheckpointBlockSize);
        std::vector<FastllmDFlashKvView> views;
        views.reserve(contexts.size() * dflashLayers);
        for (size_t b = 0; b < contexts.size(); ++b) {
            Data shape(FLOAT16, {dflashKvHeads, lengths[b], dflashHeadDim});
            shape.dataDevice = DataDevice::CUDA;
            shape.dataDeviceIds = {device};
            for (auto &layer : contexts[b]->draftKeyValues) {
                Data &k = layer.first, &v = layer.second;
                Qwen35EnsureDraftSequenceCacheCapacity(k, shape, unit);
                Qwen35EnsureDraftSequenceCacheCapacity(v, shape, unit);
                AssertInFastLLM(k.strides[0] <= INT_MAX && v.strides[0] <= INT_MAX,
                                "DFlash accepted KV head stride exceeds the supported range.");
                views.push_back({k.cudaData, v.cudaData, int(k.strides[0]), int(v.strides[0]), k.dims[1]});
            }
        }
        Data cacheTable(INT8, {int(views.size() * sizeof(views[0]))});
        Qwen3CudaPrepareLocalOutput(cacheTable, device);
        cacheTable.Allocate(false);
        FastllmCudaCopyMtpHostInput(cacheTable.cudaData, views.data(), cacheTable.GetBytes());
        FastllmCudaDFlashWriteAcceptedKV(kv, weight["dflash.all_k_norm.weight"], dflashRopeInvFreq,
            static_cast<const FastllmDFlashAcceptedRow*>(packet.cudaData),
            static_cast<const FastllmDFlashKvView*>(cacheTable.cudaData),
            dflashLayers, combined.dims[1], dflashKvHeads, dflashHeadDim, dflashRmsNormEps);
        for (size_t b = 0; b < contexts.size(); ++b) {
            for (auto &layer : contexts[b]->draftKeyValues) {
                for (auto *c : {&layer.first, &layer.second}) {
                    c->Resize({dflashKvHeads, c->dims[1] + lengths[b], dflashHeadDim});
                }
            }
            FinishDFlashAppend(*contexts[b], lengths[b]);
        }
    }

    bool DraftWeights::AppendDFlashPrecomputedBatch(int device, const std::vector<int> &offsets,
            const std::vector<int> &lengths, const std::vector<DFlashContext*> &contexts,
            const Data &precomputedAllKv) {
#if !defined(USE_CUDA) || defined(USE_ROCM)
        return false;
#else
        if (dflashHeadDim != 128 || dflashKvHeads <= 0 || dflashLayers <= 0 ||
            contexts.empty() || contexts.size() != lengths.size() || contexts.size() != offsets.size()) return false;
        auto norm = weight.weight.find("dflash.all_k_norm.weight");
        if (norm == weight.weight.end() || norm->second.dims.size() != 2 ||
            norm->second.dims[0] != dflashLayers || norm->second.dims[1] != dflashHeadDim) return false;
        if (precomputedAllKv.dataDevice != DataDevice::CUDA || !precomputedAllKv.cudaData ||
            precomputedAllKv.dataType != DataType::BFLOAT16 || precomputedAllKv.dims.size() != 3 ||
            precomputedAllKv.dims[0] != 1 || precomputedAllKv.dims[2] != dflashLayers * 2 * dflashKvHeads * dflashHeadDim ||
            precomputedAllKv.dataDeviceIds.size() != 1 || precomputedAllKv.dataDeviceIds[0] != device) return false;

        FastllmCudaSetDevice(device);
        const bool fastPrepared = dflashWeightsPrepared && dflashWeightsPreparedDevice == device &&
            dflashTpBackboneDecisionMade &&
            dflashRopeInvFreq.dataDevice == DataDevice::CUDA &&
            dflashRopeInvFreq.dataDeviceIds.size() == 1 && dflashRopeInvFreq.dataDeviceIds[0] == device &&
            dflashRopeInvFreq.dims.size() == 1 && dflashRopeInvFreq.dims[0] == dflashHeadDim / 2 &&
            dflashRopeInvFreqTheta == dflashRopeTheta;
        if (!fastPrepared) {
            Qwen35ScopedGenericExecutor executor("cuda:" + std::to_string(device));
            PrepareDFlashWeightsForDevice(device);
            PrepareDFlashRotary(device);
        }

        int totalTokens = 0;
        for (size_t b = 0; b < contexts.size(); ++b) {
            if (lengths[b] <= 0 || offsets[b] < 0 || offsets[b] + lengths[b] > precomputedAllKv.dims[1]) return false;
            totalTokens += lengths[b];
        }
        if (totalTokens <= 0) return false;
        FastllmDFlashAcceptedRow stackRows[32];
        std::vector<FastllmDFlashAcceptedRow> heapRows;
        FastllmDFlashAcceptedRow *rowsPtr = stackRows;
        if (totalTokens > 32) {
            heapRows.resize(totalTokens);
            rowsPtr = heapRows.data();
        }
        int rIdx = 0;
        for (size_t b = 0; b < contexts.size(); ++b) {
            const int basePos = contexts[b]->committedTokens;
            for (int t = 0; t < lengths[b]; ++t) {
                rowsPtr[rIdx++] = {offsets[b] + t, int(b), t, basePos + t};
            }
        }

        const int unit = Qwen35DFlashCacheAllocationUnit(dflashSlidingWindow, dflashCheckpointBlockSize);
        const size_t totalViews = contexts.size() * size_t(dflashLayers);
        FastllmDFlashKvView stackViews[32];
        std::vector<FastllmDFlashKvView> heapViews;
        FastllmDFlashKvView *viewsPtr = stackViews;
        if (totalViews > 32) {
            heapViews.resize(totalViews);
            viewsPtr = heapViews.data();
        }
        size_t vIdx = 0;
        for (size_t b = 0; b < contexts.size(); ++b) {
            auto &ctx = *contexts[b];
            if (ctx.draftKeyValues.size() != size_t(dflashLayers)) ctx.draftKeyValues.resize(dflashLayers);
            for (int layer = 0; layer < dflashLayers; ++layer) {
                auto &kvLayer = ctx.draftKeyValues[layer];
                for (auto *c : {&kvLayer.first, &kvLayer.second}) {
                    if (c->dims.empty()) {
                        c->dataType = DataType::FLOAT16;
                        c->UpdateUnitSize();
                        c->ToDevice(DataDevice::CUDA, {device}, false);
                        c->Resize({dflashKvHeads, 0, dflashHeadDim});
                    }
                    const int need = c->dims[1] + lengths[b];
                    if (c->expansionDims.size() != 3 || c->expansionDims[1] < need || !c->cudaData) {
                        const int alloc = std::max(unit, ((need + unit - 1) / unit) * unit);
                        c->Expansion({dflashKvHeads, alloc, dflashHeadDim});
                    }
                }
                viewsPtr[vIdx++] = {kvLayer.first.cudaData, kvLayer.second.cudaData,
                    int(kvLayer.first.strides[0]), int(kvLayer.second.strides[0]), kvLayer.first.dims[1]};
            }
        }

        if (!FastllmCudaDFlashWriteAcceptedKVInline(precomputedAllKv, norm->second, dflashRopeInvFreq,
                rowsPtr, totalTokens, viewsPtr, int(totalViews),
                dflashLayers, dflashKvHeads, dflashHeadDim, dflashRmsNormEps, true)) {
            static thread_local Data devRows, devViews;
            const size_t rowBytes = size_t(totalTokens) * sizeof(FastllmDFlashAcceptedRow);
            const size_t viewBytes = totalViews * sizeof(FastllmDFlashKvView);
            auto ensureDev = [&](Data &d, size_t bytes) {
                if (d.dataDevice != DataDevice::CUDA || d.dataDeviceIds != std::vector<int>{device} ||
                    !d.cudaData || d.expansionBytes < bytes) {
                    d.FreeSpace();
                    Qwen3CudaPrepareLocalOutput(d, device);
                    d.dataType = DataType::INT8;
                    d.UpdateUnitSize();
                    d.Resize({int(bytes)});
                    d.Allocate(false);
                } else {
                    d.Resize({int(bytes)});
                }
            };
            ensureDev(devRows, rowBytes);
            ensureDev(devViews, viewBytes);
            FastllmCudaCopyMtpHostInput(devRows.cudaData, rowsPtr, rowBytes);
            FastllmCudaCopyMtpHostInput(devViews.cudaData, viewsPtr, viewBytes);
            FastllmCudaDFlashWriteAcceptedKV(precomputedAllKv, norm->second, dflashRopeInvFreq,
                static_cast<const FastllmDFlashAcceptedRow*>(devRows.cudaData),
                static_cast<const FastllmDFlashKvView*>(devViews.cudaData),
                dflashLayers, totalTokens, dflashKvHeads, dflashHeadDim, dflashRmsNormEps, true);
        }
        for (size_t b = 0; b < contexts.size(); ++b) {
            for (auto &layer : contexts[b]->draftKeyValues) {
                for (auto *c : {&layer.first, &layer.second}) {
                    c->Resize({dflashKvHeads, c->dims[1] + lengths[b], dflashHeadDim});
                }
            }
            FinishDFlashAppend(*contexts[b], lengths[b]);
        }
        return true;
#endif
    }

    bool DraftWeights::PrepareDFlashPrecomputeScratch(
            int device, int rows,
            Data &scComb, Data &scProj, Data &scProjBf16,
            Data &scCtx, Data &scHalf, Data &scAllKvFp16,
            Data &outAllKv) {
        if (rows <= 0 || rows > 8192 || dflashTargetLayerIds.empty()) return false;
        PrepareDFlashWeightsForDevice(device);
        PrepareDFlashRotary(device);
        auto fcIt = weight.weight.find("dflash.fc.weight");
        auto normIt = weight.weight.find("dflash.hidden_norm.weight");
        auto allKvIt = weight.weight.find("dflash.all_kv.weight");
        if (fcIt == weight.weight.end() || normIt == weight.weight.end() ||
            allKvIt == weight.weight.end()) return false;
        Data &fcOrig = fcIt->second;
        auto fcViewIt = dflashNvfp4ViewWeights.find(fcOrig.name);
        Data &fcW = fcViewIt == dflashNvfp4ViewWeights.end() ? fcOrig : fcViewIt->second;
        Data &allKvOrig = allKvIt->second;
        auto allKvViewIt = dflashNvfp4ViewWeights.find(allKvOrig.name);
        Data &allKvW = allKvViewIt == dflashNvfp4ViewWeights.end() ? allKvOrig : allKvViewIt->second;
        const bool fcSupported =
            fcW.dataType == DataType::NVFP4_BLOCK_16 || fcW.dataType == DataType::FLOAT16;
        if (!fcSupported) return false;
        const int projectionTokens = std::max(8, rows);
        const int combinedWidth = embed_dim * (int)dflashTargetLayerIds.size();
        const int kvOutCols = dflashLayers * 2 * dflashKvHeads * dflashHeadDim;
        if (allKvOrig.dims.size() != 2 || allKvOrig.dims[0] != kvOutCols || allKvOrig.dims[1] != embed_dim)
            return false;
        FastllmCudaSetDevice(device);
        auto ensureBuf = [&](Data &buf, DataType dt, const std::vector<int> &dims) {
            size_t need = 2;
            for (int d : dims) need *= size_t(d);
            if (buf.dataDevice != CUDA || buf.dataType != dt ||
                buf.dataDeviceIds != std::vector<int>{device} || !buf.cudaData ||
                buf.cudaDataBorrowed || buf.expansionBytes < need) {
                buf.FreeSpace();
                ::fastllm::Qwen3CudaPrepareLocalOutput(buf, device);
                buf.dataType = dt;
                buf.UpdateUnitSize();
                buf.Resize(dims);
                buf.Allocate(false);
            } else {
                buf.Resize(dims);
            }
        };
        ensureBuf(scComb, DataType::FLOAT16, {1, projectionTokens, combinedWidth});
        ensureBuf(scProj, DataType::FLOAT16, {1, projectionTokens, embed_dim});
        ensureBuf(scProjBf16, DataType::BFLOAT16, {1, projectionTokens, embed_dim});
        ensureBuf(scCtx, DataType::BFLOAT16, {1, projectionTokens, embed_dim});
        ensureBuf(scHalf, DataType::FLOAT16, {1, projectionTokens, embed_dim});
        if (allKvW.dataType == DataType::NVFP4_BLOCK_16 || allKvW.dataType == DataType::FLOAT16) {
            ensureBuf(scAllKvFp16, DataType::FLOAT16, {1, projectionTokens, kvOutCols});
        }
        ensureBuf(outAllKv, DataType::BFLOAT16, {1, projectionTokens, kvOutCols});
        return true;
    }

    bool DraftWeights::PrepareDFlashSm70Tp4Fc(int device, const void **peerShards) {
#if !defined(USE_CUDA) || defined(USE_ROCM)
        (void)device;
        return false;
#else
        if (FastllmCudaRuntimeArch() != 70) return false;
        auto fcIt = weight.weight.find("dflash.fc.weight");
        if (fcIt == weight.weight.end()) return false;
        Data &fcOrig = fcIt->second;
        auto fcViewIt = dflashNvfp4ViewWeights.find(fcOrig.name);
        Data &fcW = fcViewIt == dflashNvfp4ViewWeights.end() ? fcOrig : fcViewIt->second;
        return qwen4::PrepareSm70DFlashFcTp4(device, fcW, peerShards);
#endif
    }

    bool DraftWeights::PrecomputeDFlashTargetAllKv(
            int device, int rows,
            std::vector<Data> &features,
            Data &scComb, Data &scProj, Data &scProjBf16,
            Data &scCtx, Data &scHalf, Data &scAllKvFp16,
            Data &outAllKv,
            bool tp4FcSharded) {
        if (rows <= 0 || rows > 8192 || features.size() != dflashTargetLayerIds.size()) return false;
        auto fcIt = weight.weight.find("dflash.fc.weight");
        auto normIt = weight.weight.find("dflash.hidden_norm.weight");
        auto allKvIt = weight.weight.find("dflash.all_kv.weight");
        if (fcIt == weight.weight.end() || normIt == weight.weight.end() ||
            allKvIt == weight.weight.end()) return false;
        Data &fcOrig = fcIt->second;
        auto fcViewIt = dflashNvfp4ViewWeights.find(fcOrig.name);
        Data &fcW = fcViewIt == dflashNvfp4ViewWeights.end() ? fcOrig : fcViewIt->second;
        Data &allKvOrig = allKvIt->second;
        auto allKvViewIt = dflashNvfp4ViewWeights.find(allKvOrig.name);
        Data &allKvW = allKvViewIt == dflashNvfp4ViewWeights.end() ? allKvOrig : allKvViewIt->second;
        if ((fcW.dataType != DataType::NVFP4_BLOCK_16 && fcW.dataType != DataType::FLOAT16) ||
            scComb.dataType != DataType::FLOAT16 ||
            !scComb.cudaData || !outAllKv.cudaData) return false;

        const int projectionTokens = std::max(8, rows);
        const int combinedWidth = embed_dim * (int)features.size();
        const size_t elementBytes = 2;
        const size_t featureRowBytes = size_t(embed_dim) * elementBytes;
        const size_t combinedRowBytes = size_t(combinedWidth) * elementBytes;
        for (int f = 0; f < (int)features.size(); ++f) {
            const Data &cap = features[f];
            if (cap.dataDevice != DataDevice::CUDA || !cap.cudaData ||
                cap.dataType != DataType::FLOAT16 || cap.dims.size() != 3 ||
                cap.dims[0] != 1 || cap.dims[1] < rows || cap.dims[2] != embed_dim ||
                cap.strides.size() != 3 || cap.unitSizeDiv != 1 || cap.unitSize != 2) {
                return false;
            }
        }
        Qwen35ScopedGenericExecutor executor("cuda:" + std::to_string(device));
        FastllmCudaSetDevice(device);
        if (qwen4::TrySm70DFlashPrecomputeAllKv(
                device, rows, features, fcW, normIt->second, allKvW, dflashRmsNormEps, scHalf, outAllKv, tp4FcSharded)) {
            return true;
        }
        scComb.Resize({1, projectionTokens, combinedWidth});
        if (projectionTokens > rows) {
            FastllmCudaMemset0AsyncCurrentThread(
                static_cast<uint8_t*>(scComb.cudaData) + size_t(rows) * combinedRowBytes,
                size_t(projectionTokens - rows) * combinedRowBytes);
        }
        std::vector<void*> copyDsts;
        std::vector<const void*> copySrcs;
        std::vector<size_t> copySizes;
        copyDsts.reserve(size_t(rows) * features.size());
        copySrcs.reserve(size_t(rows) * features.size());
        copySizes.reserve(size_t(rows) * features.size());
        for (int f = 0; f < (int)features.size(); ++f) {
            const Data &cap = features[f];
            for (int r = 0; r < rows; ++r) {
                copyDsts.push_back(static_cast<uint8_t*>(scComb.cudaData) +
                    size_t(r) * combinedRowBytes + size_t(f) * featureRowBytes);
                copySrcs.push_back(static_cast<const uint8_t*>(cap.cudaData) +
                    size_t(r) * cap.strides[1] * elementBytes);
                copySizes.push_back(featureRowBytes);
            }
        }
        if (!FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                copyDsts.data(), copySrcs.data(), copySizes.data(), int(copyDsts.size()))) {
            return false;
        }
        scProj.Resize({1, projectionTokens, embed_dim});
        Linear(scComb, fcW, *GetEmptyData(), scProj);
        scProjBf16.Resize({1, projectionTokens, embed_dim});
        ToDataType(scProj, scProjBf16, DataType::BFLOAT16);
        scCtx.Resize({1, projectionTokens, embed_dim});
        RMSNorm(scProjBf16, normIt->second, dflashRmsNormEps, scCtx);
        const int kvOutCols = dflashLayers * 2 * dflashKvHeads * dflashHeadDim;
        outAllKv.Resize({1, projectionTokens, kvOutCols});
        if (allKvW.dataType == DataType::NVFP4_BLOCK_16 || allKvW.dataType == DataType::FLOAT16) {
            scHalf.Resize({1, projectionTokens, embed_dim});
            ToDataType(scCtx, scHalf, DataType::FLOAT16);
            scAllKvFp16.Resize({1, projectionTokens, kvOutCols});
            Linear(scHalf, allKvW, *GetEmptyData(), scAllKvFp16);
            ToDataType(scAllKvFp16, outAllKv, DataType::BFLOAT16);
        } else {
            Linear(scCtx, allKvW, *GetEmptyData(), outAllKv);
        }
        return true;
    }

    void DraftWeights::AppendDFlashTargetHidden(int device, int tokens, DFlashContext &context) {
        AppendDFlashTargetHidden(device, tokens, context, speculativeDFlashHiddenStates);
    }

    void DraftWeights::AppendDFlashTargetHidden(
            int device, int tokens, DFlashContext &context, std::vector<Data> &features) {
        AssertInFastLLM(tokens > 0 &&
                            features.size() ==
                                dflashTargetLayerIds.size(),
                        "DFlash target hidden capture is incomplete.\n");
        PrepareDFlashWeightsForDevice(device);
        Qwen35ScopedGenericExecutor executor(
            "cuda:" + std::to_string(device));
        FastllmCudaSetDevice(device);
        const int cacheAllocationUnit =
            Qwen35DFlashCacheAllocationUnit(
                dflashSlidingWindow, dflashCheckpointBlockSize);

        struct DFlashAppendScratch {
            Data combined, projected, projectedContextHidden, projectedAllKv, positions;
            std::vector<float> positionValues;
        };
        static thread_local std::map<int, DFlashAppendScratch> appendScratchMap;
        auto &scratch = appendScratchMap[device];

        const bool usePrecomputedAllKv =
            context.hasPrecomputedAllKv &&
            context.precomputedRows >= tokens &&
            !context.precomputedAllKv.dims.empty() &&
            context.precomputedAllKv.dataDevice == DataDevice::CUDA &&
            context.precomputedAllKv.cudaData != nullptr &&
            context.precomputedAllKv.dataType == DataType::BFLOAT16 &&
            context.precomputedAllKv.dataDeviceIds == std::vector<int>{device};
        context.hasPrecomputedAllKv = false;
        context.precomputedRows = 0;

        Data projectedAllKv;
        if (usePrecomputedAllKv) {
            projectedAllKv.FakeFrom(context.precomputedAllKv, 0);
            projectedAllKv.Resize(context.precomputedAllKv.dims);
            projectedAllKv.dataDeviceIds = context.precomputedAllKv.dataDeviceIds;
        }
        const int projectionTokens = std::max(8, tokens);
        Data projectedContextHidden;
        if (!usePrecomputedAllKv) {
        Data &projectionWeight = weight["dflash.fc.weight"];
        const bool useFp16ProjectionInput =
            projectionWeight.dataType == DataType::NVFP4_BLOCK_16 ||
            (projectionWeight.dataType == DataType::FLOAT16 &&
             tokens > dflashCheckpointBlockSize);
        const DataType projectionInputType =
            useFp16ProjectionInput ?
                DataType::FLOAT16 : DataType::BFLOAT16;
        Data &combined = scratch.combined;
        const int combinedWidth = embed_dim *
            (int)features.size();
        if (combined.dataDevice != CUDA || combined.dataType != projectionInputType ||
            combined.dataDeviceIds != std::vector<int>{device} || !combined.cudaData ||
            combined.expansionBytes < size_t(projectionTokens) * combinedWidth *
                (projectionInputType == DataType::FLOAT16 ? 2 : 2)) {
            combined.FreeSpace();
            ::fastllm::Qwen3CudaPrepareLocalOutput(combined, device);
            combined.dataType = projectionInputType;
            combined.UpdateUnitSize();
            combined.Resize({1, projectionTokens, combinedWidth});
            combined.Allocate(false);
        } else {
            combined.Resize({1, projectionTokens, combinedWidth});
        }
        // Fill one final-width allocation directly. This replaces the old Cat
        // + Copy growth pattern, which retained two buffers at every
        // intermediate width and inflated a 2048-token root-GPU high-water
        // mark.
        const size_t elementBytes =
            combined.unitSize / combined.unitSizeDiv;
        const size_t featureRowBytes =
            (size_t)embed_dim * elementBytes;
        const size_t combinedRowBytes =
            (size_t)combinedWidth * elementBytes;
        if (projectionTokens > tokens) {
            FastllmCudaMemset0AsyncCurrentThread(static_cast<uint8_t*>(combined.cudaData) +
                size_t(tokens) * combinedRowBytes,
                size_t(projectionTokens - tokens) * combinedRowBytes);
        }
        std::vector<void*> copyDsts;
        std::vector<const void*> copySrcs;
        std::vector<size_t> copySizes;
        const bool batchCopies = tokens <= 8;
        if (batchCopies) {
            const size_t count = size_t(tokens) * features.size();
            copyDsts.reserve(count); copySrcs.reserve(count); copySizes.reserve(count);
        }
        for (int feature = 0;
             feature < (int)features.size(); feature++) {
            Data &captured = features[feature];
            AssertInFastLLM(captured.dims.size() == 3 &&
                                captured.dims[0] == 1 &&
                                captured.dims[1] >= tokens &&
                                captured.dims[2] == embed_dim,
                            "DFlash captured target hidden shape is invalid.\n");
            // The 2-D copy already selects the committed prefix. Elementwise
            // conversion may cover unused tail rows without materializing a slice.
            if (captured.dataType != projectionInputType) {
                if (captured.cudaDataBorrowed) {
                    Data owned;
                    owned.CopyFrom(captured);
                    ToDataType(owned, projectionInputType);
                    captured.FreeSpace();
                    captured.CopyFrom(owned);
                } else {
                    ToDataType(captured, projectionInputType);
                }
            }
            AssertInFastLLM(
                captured.dataDevice == DataDevice::CUDA &&
                    captured.cudaData != nullptr &&
                    captured.strides.size() == 3 &&
                    captured.unitSizeDiv == 1 &&
                    captured.unitSize == (int)elementBytes,
                "DFlash selected target hidden layout is invalid.\n");
            if (batchCopies) {
                for (int row = 0; row < tokens; ++row) {
                    copyDsts.push_back(static_cast<uint8_t*>(combined.cudaData) +
                        size_t(row) * combinedRowBytes + size_t(feature) * featureRowBytes);
                    copySrcs.push_back(static_cast<const uint8_t*>(captured.cudaData) +
                        size_t(row) * captured.strides[1] * elementBytes);
                    copySizes.push_back(featureRowBytes);
                }
            } else {
                FastllmCudaMemcpy2DDeviceToDevice(
                    (uint8_t*)combined.cudaData +
                        (size_t)feature * featureRowBytes,
                    combinedRowBytes,
                    captured.cudaData,
                    (size_t)captured.strides[1] * elementBytes,
                    featureRowBytes, tokens);
            }
        }
        if (batchCopies && !FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                copyDsts.data(), copySrcs.data(), copySizes.data(), int(copyDsts.size()))) {
            for (size_t i = 0; i < copyDsts.size(); ++i) {
                FastllmCudaCopyFromDeviceToDevice(copyDsts[i], const_cast<void*>(copySrcs[i]), copySizes[i]);
            }
        }
        Data projected;
        RunDFlashLinear(combined, projectionWeight,
               *GetEmptyData(), projected);
        // The draft only reuses a few rows during decode. Return the long
        // prompt's staging allocation after the projection has consumed it.
        if (tokens >= 32768 && !FastllmCudaGraphIsCapturingFast())
            ReleasePrefillTemporary(combined);
        if (projected.dataType != DataType::BFLOAT16) {
            ToDataType(projected, DataType::BFLOAT16);
        }
        RMSNorm(projected, weight["dflash.hidden_norm.weight"],
                dflashRmsNormEps, projectedContextHidden);
        } // !usePrecomputedAllKv

        const int startPosition = context.committedTokens;
        AssertInFastLLM(startPosition >= 0 && tokens <= max_positions - startPosition,
                       "DFlash context exceeds the target position limit.\n");
        PrepareDFlashRotary(device);
        Data &positions = scratch.positions;
        if (positions.dataDevice != CUDA || positions.dataType != FLOAT32 ||
            positions.dataDeviceIds != std::vector<int>{device} || !positions.cudaData ||
            positions.expansionBytes < size_t(tokens) * sizeof(float)) {
            positions.FreeSpace();
            ::fastllm::Qwen3CudaPrepareLocalOutput(positions, device);
            positions.dataType = FLOAT32;
            positions.UpdateUnitSize();
            positions.Resize({1, std::max(tokens, 64)});
            positions.Allocate(false);
        }
        positions.Resize({1, tokens});
        scratch.positionValues.resize(tokens);
        for (int i = 0; i < tokens; ++i) scratch.positionValues[i] = float(startPosition + i);
        FastllmCudaCopyMtpHostInput(positions.cudaData, scratch.positionValues.data(), size_t(tokens) * sizeof(float));
        if ((int)context.draftKeyValues.size() != dflashLayers) {
            AssertInFastLLM(context.committedTokens == 0,
                            "DFlash KV layer count changed mid-request.\n");
            context.draftKeyValues.clear();
            context.draftKeyValues.resize(dflashLayers);
        }
        if (!usePrecomputedAllKv) {
        auto allKvWeightIt = weight.weight.find("dflash.all_kv.weight");
        if (allKvWeightIt != weight.weight.end()) {
            const int kvRows = dflashKvHeads * dflashHeadDim;
            AssertInFastLLM(
                allKvWeightIt->second.dims.size() == 2 &&
                    allKvWeightIt->second.dims[0] ==
                        dflashLayers * 2 * kvRows &&
                    allKvWeightIt->second.dims[1] == embed_dim,
                "DFlash fused KV projection weight shape is invalid.\n");
            RunDFlashLinear(projectedContextHidden, allKvWeightIt->second,
                   *GetEmptyData(), projectedAllKv);
        }
        }
        auto allKNormIt = weight.weight.find("dflash.all_k_norm.weight");
        const bool canFuseKvMaterialization =
            !projectedAllKv.dims.empty() &&
            allKNormIt != weight.weight.end() &&
            ::fastllm::qwen3cuda::Qwen3CudaEnvDefaultEnabled(
                "FASTLLM_CUDA_DFLASH_FUSED_KV_MATERIALIZE");
        bool directKvMaterialized = false;
        if (canFuseKvMaterialization &&
            Qwen35EnvDefaultEnabled(
                "FASTLLM_CUDA_DFLASH_DIRECT_KV_CACHE")) {
            Data cacheSlice;
            ::fastllm::Qwen3CudaPrepareLocalOutput(cacheSlice, device);
            cacheSlice.dataType = DataType::FLOAT16;
            cacheSlice.UpdateUnitSize();
            cacheSlice.Resize(
                {dflashKvHeads, tokens, dflashHeadDim});
            std::vector<Data*> caches;
            caches.reserve((size_t)dflashLayers * 2);
            for (int layerIndex = 0; layerIndex < dflashLayers;
                 layerIndex++) {
                Data &keyCache =
                    context.draftKeyValues[layerIndex].first;
                Data &valueCache =
                    context.draftKeyValues[layerIndex].second;
                Qwen35EnsureDraftSequenceCacheCapacity(
                    keyCache, cacheSlice, cacheAllocationUnit);
                Qwen35EnsureDraftSequenceCacheCapacity(
                    valueCache, cacheSlice, cacheAllocationUnit);
                caches.push_back(&keyCache);
                caches.push_back(&valueCache);
            }
            directKvMaterialized =
                FastllmCudaDFlashMaterializeKVToCache(
                    projectedAllKv, allKNormIt->second, positions,
                    dflashRopeInvFreq, caches,
                    dflashLayers, tokens, dflashKvHeads,
                    dflashHeadDim, dflashRmsNormEps);
            if (directKvMaterialized) {
                for (Data *cache : caches) {
                    const int oldTokens = cache->dims.empty() ?
                        0 : cache->dims[1];
                    cache->Resize({dflashKvHeads, oldTokens + tokens,
                                   dflashHeadDim});
                }
            }
        }

        Data materializedKv;
        bool fusedKvMaterialized = false;
        if (!directKvMaterialized && canFuseKvMaterialization) {
            ::fastllm::Qwen3CudaPrepareLocalOutput(materializedKv, device);
            materializedKv.dataType = DataType::FLOAT16;
            materializedKv.UpdateUnitSize();
            materializedKv.Resize({dflashLayers, 2, dflashKvHeads,
                                   tokens, dflashHeadDim});
            materializedKv.Allocate(false);
            fusedKvMaterialized = FastllmCudaDFlashMaterializeKV(
                projectedAllKv, allKNormIt->second, positions,
                dflashRopeInvFreq, materializedKv,
                dflashLayers, tokens, dflashKvHeads, dflashHeadDim,
                dflashRmsNormEps);
        }
        for (int layerIndex = 0;
             !directKvMaterialized && layerIndex < dflashLayers;
             layerIndex++) {
            const std::string prefix = "dflash.layers." +
                std::to_string(layerIndex) + ".";
            Data key, value;
            if (fusedKvMaterialized) {
                const size_t tensorBytes =
                    (size_t)dflashKvHeads * tokens * dflashHeadDim *
                    sizeof(uint16_t);
                key.FakeFrom(
                    materializedKv,
                    (size_t)(layerIndex * 2) * tensorBytes);
                value.FakeFrom(
                    materializedKv,
                    (size_t)(layerIndex * 2 + 1) * tensorBytes);
                key.Resize({dflashKvHeads, tokens, dflashHeadDim});
                value.Resize({dflashKvHeads, tokens, dflashHeadDim});
                key.dataDeviceIds = materializedKv.dataDeviceIds;
                value.dataDeviceIds = materializedKv.dataDeviceIds;
            } else {
                Data projectedKey, projectedValue;
                const int kvRows = dflashKvHeads * dflashHeadDim;
                if (!projectedAllKv.dims.empty()) {
                    const int layerOffset = layerIndex * 2 * kvRows;
                    Split(projectedAllKv, -1, layerOffset,
                          layerOffset + kvRows, projectedKey);
                    Split(projectedAllKv, -1, layerOffset + kvRows,
                          layerOffset + 2 * kvRows, projectedValue);
                } else if (auto mergedQkvIt = weight.weight.find(
                               prefix + "self_attn.mergeqkv.weight");
                           mergedQkvIt != weight.weight.end()) {
                    Data &mergedQkvWeight = mergedQkvIt->second;
                    const int qRows = dflashHeads * dflashHeadDim;
                    AssertInFastLLM(
                        mergedQkvWeight.dims.size() == 2 &&
                            mergedQkvWeight.dims[0] ==
                                qRows + 2 * kvRows &&
                            mergedQkvWeight.dims[1] == embed_dim,
                        "DFlash merged QKV weight shape is invalid.\n");
                    const size_t rowBytes = mergedQkvWeight.GetBytes() /
                        mergedQkvWeight.dims[0];
                    Data kvWeight;
                    kvWeight.FakeFrom(
                        mergedQkvWeight, qRows * rowBytes);
                    kvWeight.Resize({2 * kvRows, embed_dim});
                    kvWeight.dataDeviceIds =
                        mergedQkvWeight.dataDeviceIds;
                    Data projectedKv;
                    Linear(projectedContextHidden, kvWeight,
                           *GetEmptyData(), projectedKv);
                    Split(projectedKv, -1, 0, kvRows, projectedKey);
                    Split(projectedKv, -1, kvRows, 2 * kvRows,
                          projectedValue);
                } else {
                    Linear(projectedContextHidden,
                           weight[prefix + "self_attn.k_proj.weight"],
                           *GetEmptyData(), projectedKey);
                    Linear(projectedContextHidden,
                           weight[prefix + "self_attn.v_proj.weight"],
                           *GetEmptyData(), projectedValue);
                }
                if (projectionTokens == tokens) {
                    Copy(projectedKey, key);
                    Copy(projectedValue, value);
                } else {
                    Split(projectedKey, 1, 0, tokens, key);
                    Split(projectedValue, 1, 0, tokens, value);
                }
                key.Reshape(
                    {1, tokens, dflashKvHeads, dflashHeadDim});
                value.Reshape(
                    {1, tokens, dflashKvHeads, dflashHeadDim});
                RMSNorm(key,
                        weight[prefix + "self_attn.k_norm.weight"],
                        dflashRmsNormEps, key);
                AssertInFastLLM(FastllmCudaDFlashApplyRope(key, positions, dflashRopeInvFreq),
                                      "DFlash RoPE input is unsupported.\n");
                PermuteSelf(key, {0, 2, 1, 3});
                PermuteSelf(value, {0, 2, 1, 3});
                key.Reshape({dflashKvHeads, tokens, dflashHeadDim});
                value.Reshape({dflashKvHeads, tokens, dflashHeadDim});
                ToDataType(key, DataType::FLOAT16);
                ToDataType(value, DataType::FLOAT16);
            }
            Qwen35AppendDraftSequenceCache(
                context.draftKeyValues[layerIndex].first, key,
                cacheAllocationUnit);
            Qwen35AppendDraftSequenceCache(
                context.draftKeyValues[layerIndex].second, value,
                cacheAllocationUnit);
        }
        FinishDFlashAppend(context, tokens);
    }

    void DraftWeights::FinishDFlashAppend(DFlashContext &context, int tokens) {
        context.committedTokens += tokens;

        const int keepTokens = std::max(1, dflashSlidingWindow - 1);
        // The fused path keeps the existing allocation and compacts every
        // quarter-window. This reduces masked attention work without paying
        // ten generic Split/CopyFrom operations or repeated cache growth.
        const bool useFusedKvCompact = Qwen35EnvDefaultEnabled(
            "FASTLLM_CUDA_DFLASH_FUSED_KV_COMPACT");
        const int trimThreshold =
            Qwen35DFlashCacheTrimThreshold(dflashSlidingWindow);
        if (!context.draftKeyValues.empty() &&
            context.draftKeyValues[0].first.dims.size() == 3 &&
            context.draftKeyValues[0].first.dims[1] > trimThreshold) {
            std::vector<Data*> caches;
            caches.reserve(context.draftKeyValues.size() * 2);
            for (auto &layerCache : context.draftKeyValues) {
                caches.push_back(&layerCache.first);
                caches.push_back(&layerCache.second);
            }
            bool compacted = useFusedKvCompact &&
                FastllmCudaDFlashCompactKVCache(caches, keepTokens);
            if (compacted) {
                for (Data *cache : caches) {
                    Qwen35ResizeDraftSequenceCache(*cache, keepTokens);
                }
            } else {
                for (Data *cache : caches) {
                    int oldTokens = cache->dims[1];
                    Data tail;
                    Split(*cache, 1, oldTokens - keepTokens, oldTokens,
                          tail);
                    cache->CopyFrom(tail);
                }
            }
        }
    }

    void DraftWeights::RunDFlashDynamicConvolutionFallback(
            const Data &source, Data &dynamicProjection,
            Data &baseKernel, int side, int blockSize, Data &output) {
        AssertInFastLLM(
            blockSize > 0 && source.dims.size() == 3 &&
                source.dims[0] == 1 && source.dims[1] > 0 &&
                source.dims[1] % blockSize == 0 &&
                source.dims[2] == embed_dim,
            "DFlash dynamic convolution source shape is invalid.\n");
        const int groups = embed_dim / dflashConvGroupSize;
        const int batch = source.dims[1] / blockSize;
        Data sideBase;
        Split(baseKernel, 0, side, side + 1, sideBase);
        sideBase.Reshape({dflashConvKernelSize, embed_dim});
        Data joined;
        for (int b = 0; b < batch; ++b) {
            const int begin = b * blockSize;
            Data sourcePart, dynamicPart;
            Split(source, 1, begin, begin + blockSize, sourcePart);
            Split(dynamicProjection, 1, begin, begin + blockSize,
                  dynamicPart);
            dynamicPart.Reshape(
                {1, blockSize, 2, dflashConvKernelSize, groups});
            Data sideDynamic;
            Split(dynamicPart, 2, side, side + 1, sideDynamic);
            sideDynamic.Reshape(
                {1, blockSize, dflashConvKernelSize, groups});

            Data requestOutput;
            for (int tap = 0; tap < dflashConvKernelSize; ++tap) {
                Data delta, expandedDelta, baseTap, repeatedBase;
                Split(sideDynamic, 2, tap, tap + 1, delta);
                delta.Reshape({1, blockSize, groups, 1});
                Repeat(delta, 3, dflashConvGroupSize, expandedDelta);
                expandedDelta.Reshape({1, blockSize, embed_dim});
                Split(sideBase, 0, tap, tap + 1, baseTap);
                baseTap.Reshape({1, 1, embed_dim});
                Repeat(baseTap, 1, blockSize, repeatedBase);
                AddTo(expandedDelta, repeatedBase);

                Data values;
                if (tap == 0) {
                    Copy(sourcePart, values);
                } else {
                    Data zero, prefix;
                    Split(sourcePart, 1, 0, 1, zero);
                    Mul(zero, 0.0f, zero);
                    Split(sourcePart, 1, 0, blockSize - tap, prefix);
                    Cat(zero, prefix, 1, values);
                }
                MulTo(values, expandedDelta);
                if (tap == 0) {
                    Copy(values, requestOutput);
                } else {
                    AddTo(requestOutput, values);
                }
            }
            if (b == 0) {
                Copy(requestOutput, joined);
            } else {
                Data next;
                Cat(joined, requestOutput, 1, next);
                joined.CopyFrom(next);
            }
        }
        output.CopyFrom(joined);
    }

    namespace {
    static float Qwen35DFlashSelectorUniform() {
        static thread_local std::mt19937 rng(std::random_device{}());
        static thread_local std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        return uniform(rng);
    }

    // Independent candidates can be accumulated together without reordering
    // the rank sum. Keep separate multiply/add rounding, as in the BF16
    // selector reference, while allowing conversion across candidates to SIMD.
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("fp-contract=off")))
#endif
    static void Qwen35DFlashBf16Scores(
            const uint16_t *book, const int *ids, const float *hidden,
            float *scores, int rank, int count) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        constexpr int block = 8;
        int candidate = 0;
        for (; candidate + block <= count; candidate += block) {
            const uint16_t *rows[block];
            float sums[block];
            for (int j = 0; j < block; ++j) {
                rows[j] = book + (size_t)ids[candidate + j] * rank;
                sums[j] = scores[candidate + j];
            }
            for (int r = 0; r < rank; ++r) {
                for (int j = 0; j < block; ++j)
                    sums[j] += hidden[r] * BFloat16BitsToFloat32(rows[j][r]);
            }
            for (int j = 0; j < block; ++j)
                scores[candidate + j] = sums[j];
        }
        for (; candidate < count; ++candidate) {
            const uint16_t *row = book + (size_t)ids[candidate] * rank;
            float sum = scores[candidate];
            for (int r = 0; r < rank; ++r)
                sum += hidden[r] * BFloat16BitsToFloat32(row[r]);
            scores[candidate] = sum;
        }
    }
    } // namespace

    std::vector<int> DraftWeights::SelectDFlashDraftTokens(
            const float *candidateTopK, const float *selectorHidden,
            int anchorToken, const GenerationConfig &generationConfig,
            DFlashContext &context) {
        AssertInFastLLM(candidateTopK != nullptr && selectorHidden != nullptr,
                        "DFlash selector input is null.\n");
        Data &predecessor =
            weight["dflash.candidate_selector.predecessor_codebook"];
        Data &successor =
            weight["dflash.candidate_selector.successor_codebook"];
        predecessor.ToDevice(DataDevice::CPU);
        successor.ToDevice(DataDevice::CPU);
        AssertInFastLLM(
            predecessor.dims.size() == 2 && successor.dims.size() == 2 &&
                predecessor.dims[1] == dflashSelectorRank &&
                successor.dims[1] == dflashSelectorRank,
            "DFlash selector codebook shape mismatch.\n");
        // Validate once: neither codebook's dtype changes during selection.
        // Keeping validation outside the rank loop also lets the compiler
        // specialize the BF16 and FP32 loads without changing score order.
        for (const Data *table : {&predecessor, &successor}) {
            AssertInFastLLM(table->dataType == DataType::BFLOAT16 ||
                                table->dataType == DataType::FLOAT32,
                            "DFlash selector codebook dtype is unsupported.\n");
        }
        auto codebookValue = [&](const Data &table, int token, int rank) {
            const size_t index =
                (size_t)token * dflashSelectorRank + rank;
            if (table.dataType == DataType::BFLOAT16) {
                return BFloat16BitsToFloat32(
                    ((const uint16_t*)table.cpuData)[index]);
            }
            return ((const float*)table.cpuData)[index];
        };

        const int slots = dflashRuntimeBlockSize - 1;
        std::vector<int> drafts;
        drafts.reserve(slots);
        context.proposalTokens.clear();
        context.proposalCandidateIds.clear();
        context.proposalCandidateProbs.clear();
        context.proposalTokens.reserve(slots);
        context.proposalCandidateIds.reserve(
            (size_t)slots * dflashSelectorTopK);
        context.proposalCandidateProbs.reserve(
            (size_t)slots * dflashSelectorTopK);
        const bool greedy = generationConfig.IsSimpleGreedy();
        const float temperature = std::max(
            generationConfig.temperature, 1.0e-5f);
        int previousToken = anchorToken;
        std::vector<float> predecessorHidden(dflashSelectorRank);
        std::vector<float> scoreProducts(dflashSelectorRank);
        for (int position = 0; position < slots; ++position) {
            AssertInFastLLM(
                previousToken >= 0 && previousToken < predecessor.dims[0],
                "DFlash selector predecessor id is out of range.\n");
            const float *positionHidden = selectorHidden + size_t(position) * dflashSelectorRank;
            for (int rank = 0; rank < dflashSelectorRank; ++rank) {
                predecessorHidden[rank] = codebookValue(predecessor, previousToken, rank) * positionHidden[rank];
            }
            std::vector<float> scores(dflashSelectorTopK);
            float bestScore = -std::numeric_limits<float>::infinity();
            int bestCandidate = 0;
            for (int candidate = 0; candidate < dflashSelectorTopK;
                 ++candidate) {
                const size_t topKOffset =
                    ((size_t)position * dflashSelectorTopK + candidate) * 2;
                const int candidateToken =
                    (int)(candidateTopK[topKOffset] + 1.0e-3f);
                AssertInFastLLM(
                    candidateToken >= 0 && candidateToken < successor.dims[0],
                    "DFlash selector candidate id is out of range.\n");
                float score = candidateTopK[topKOffset + 1];
                if (successor.dataType != DataType::BFLOAT16) {
                    // Preserve upstream's vectorizable products and ordered
                    // reduction for the FP32 selector path.
                    for (int rank = 0; rank < dflashSelectorRank; ++rank) {
                        scoreProducts[rank] = predecessorHidden[rank] *
                            codebookValue(successor, candidateToken, rank);
                    }
                    for (int rank = 0; rank < dflashSelectorRank; ++rank)
                        score += scoreProducts[rank];
                }
                scores[candidate] = score;
                context.proposalCandidateIds.push_back(candidateToken);
            }
            if (successor.dataType == DataType::BFLOAT16) {
                Qwen35DFlashBf16Scores(
                    (const uint16_t*)successor.cpuData,
                    context.proposalCandidateIds.data() + (size_t)position * dflashSelectorTopK,
                    predecessorHidden.data(), scores.data(),
                    dflashSelectorRank, dflashSelectorTopK);
            }
            for (int candidate = 0; candidate < dflashSelectorTopK; ++candidate) {
                if (scores[candidate] > bestScore) {
                    bestScore = scores[candidate];
                    bestCandidate = candidate;
                }
            }

            std::vector<float> probabilities(dflashSelectorTopK, 0.0f);
            int selectedCandidate = bestCandidate;
            if (greedy) {
                probabilities[bestCandidate] = 1.0f;
            } else {
                float maxScaled = -std::numeric_limits<float>::infinity();
                for (float score : scores) {
                    maxScaled = std::max(maxScaled, score / temperature);
                }
                float sum = 0.0f;
                for (int candidate = 0; candidate < dflashSelectorTopK;
                     ++candidate) {
                    probabilities[candidate] = std::exp(
                        scores[candidate] / temperature - maxScaled);
                    sum += probabilities[candidate];
                }
                AssertInFastLLM(std::isfinite(sum) && sum > 0.0f,
                                "DFlash selector probability is invalid.\n");
                const float inverseSum = 1.0f / sum;
                for (float &probability : probabilities) {
                    probability *= inverseSum;
                }
                const float uniform = Qwen35DFlashSelectorUniform();
                float cumulative = 0.0f;
                selectedCandidate = dflashSelectorTopK - 1;
                for (int candidate = 0; candidate < dflashSelectorTopK;
                     ++candidate) {
                    cumulative += probabilities[candidate];
                    if (uniform < cumulative) {
                        selectedCandidate = candidate;
                        break;
                    }
                }
            }
            context.proposalCandidateProbs.insert(
                context.proposalCandidateProbs.end(),
                probabilities.begin(), probabilities.end());
            const size_t selectedOffset =
                (size_t)position * dflashSelectorTopK + selectedCandidate;
            const int bestToken =
                context.proposalCandidateIds[selectedOffset];
            drafts.push_back(bestToken);
            context.proposalTokens.push_back(bestToken);
            previousToken = bestToken;
        }
        return drafts;
    }

    static bool Qwen35TryDFlashDynamicConv(int device, const Data &source, const Data &dynamic,
            const Data &base, int side, int blockSize, int groupSize, int kernelSize,
            Data &output, Data *residual, DataType outType = BFLOAT16) {
        if (source.dataDevice != DataDevice::CUDA || dynamic.dataDevice != DataDevice::CUDA ||
            base.dataDevice != DataDevice::CUDA ||
            (source.dataType != BFLOAT16 && !(residual && source.dataType == FLOAT16)) ||
            dynamic.dataType != BFLOAT16 || base.dataType != BFLOAT16 || source.dims.empty()) return false;
        const int hidden = source.dims.back();
        if (residual && FastllmCudaDFlashDynamicConvAdd(source, dynamic, base, *residual,
                side, blockSize, hidden, groupSize, kernelSize)) return true;
        if (source.dataType != BFLOAT16) return false;
        Qwen3CudaPrepareLocalOutput(output, device);
        output.dataType = residual ? BFLOAT16 : outType;
        output.UpdateUnitSize();
        output.Resize(source.dims);
        output.Allocate(false);
        if (!FastllmCudaDFlashDynamicConv(source, dynamic, base, output,
                side, blockSize, hidden, groupSize, kernelSize)) return false;
        if (residual) AddTo(*residual, output);
        return true;
    }

    static bool Qwen35DFlashShardTopK(Qwen3CudaDirectRunner &runner, Data &logits,
                                      Data &packed, Data &scratch, int topK, int offset) {
        if (logits.dataType == DataType::FLOAT16 &&
            FastllmCudaDFlashTopK(logits, packed, scratch, topK, offset)) return true;
        qwen3cuda::Qwen3CudaToDataType(runner, logits, DataType::FLOAT32);
        return FastllmCudaDFlashTopK(logits, packed, scratch, topK, offset);
    }

    static bool Qwen35TryCudaDFlashTopK(
            const Data &logits, Data &output, int device,
            int localRows, int firstRow, int outputRows, int topK) {
        AssertInFastLLM(
            localRows > 0 && firstRow >= 0 && outputRows > 0 &&
                firstRow + outputRows <= localRows && topK > 0,
            "DFlash CUDA top-k got an invalid row range.\n");

        Data packedCandidates, scratch;
        Qwen3CudaPrepareLocalOutput(packedCandidates, device);
        packedCandidates.dataType = DataType::INT32;
        packedCandidates.UpdateUnitSize();
        packedCandidates.Resize({2 * localRows * topK});
        packedCandidates.Allocate(false);

        Qwen3CudaPrepareLocalOutput(scratch, device);
        scratch.dataType = DataType::INT8;
        scratch.UpdateUnitSize();
        scratch.Resize({(int)FastllmCudaDFlashTopKScratchBytes(localRows)});
        scratch.Allocate(false);

        Qwen3CudaPrepareLocalOutput(output, device);
        output.dataType = DataType::FLOAT32;
        output.UpdateUnitSize();
        output.Resize({outputRows, topK * 2});
        output.Allocate(false);

        return FastllmCudaDFlashTopK(
                   logits, packedCandidates, scratch, topK, 0) &&
               FastllmCudaDFlashMergeTopK(
                   packedCandidates, output, 1, localRows,
                   firstRow, outputRows, topK);
    }

    namespace {
    // Reuse the model/device graph workspace and its existing reset lifecycle.
    // Calls are serialized by the model's mtpCacheMutex.
    // The full proposal graph consumes live KV views. TP keeps its layer
    // graphs. A device proposal can hand off IDs and selector q directly to verification.
    struct Qwen35DFlashComputeWorkspace {
        struct DraftRank {
            Data partial, received;
            void *done = nullptr;
            void *peerGraph = nullptr;
            void *peerExec = nullptr;
            void *peerStream = nullptr;
            void *peerStartEv = nullptr;
            void *peerL0DoneEv = nullptr;
            std::vector<size_t> allocations;
        };
        std::map<int, DraftRank> ranks;
        void *fork = nullptr;
        bool splitPeerCapturing = false;
        int splitPeerCaptureLayer = 0;
        bool splitPeerGraphsCaptured = false;
        bool splitPeerGraphsReady = false;
        bool skipSplitPeerLaunch = false;
        std::vector<int> splitPeerDevices;

        static void PrepareTensor(Data &data, int device, DataType type, const std::vector<int> &dims) {
            Qwen3CudaPrepareLocalOutput(data, device);
            data.dataType = type;
            data.UpdateUnitSize();
            data.Resize(dims);
            data.Allocate(false);
        }

        void PrepareRanks(const std::vector<int> &devices) {
            if (devices.size() < 2 || fork) return;
            fork = FastllmCudaEventCreate();
            for (int peer : devices) {
                FastllmCudaSetDevice(peer);
                auto &rank = ranks[peer];
                if (peer != device) {
                    rank.done = FastllmCudaEventCreate();
                    rank.peerStream = FastllmCudaStreamCreateHighPriority();
                    rank.peerStartEv = FastllmCudaEventCreate();
                    rank.peerL0DoneEv = FastllmCudaEventCreate();
                }
            }
            FastllmCudaSetDevice(device);
        }

        void ClearSplitPeerGraphs() {
            splitPeerCapturing = false;
            splitPeerGraphsCaptured = false;
            splitPeerGraphsReady = false;
            for (auto &entry : ranks) {
                if (entry.first == device) continue;
                FastllmCudaSetDevice(entry.first);
                if (entry.second.peerExec) { FastllmCudaGraphExecDestroy(entry.second.peerExec); entry.second.peerExec = nullptr; }
                if (entry.second.peerGraph) { FastllmCudaGraphDestroy(entry.second.peerGraph); entry.second.peerGraph = nullptr; }
            }
            FastllmCudaSetDevice(device);
        }

        bool InstantiateSplitPeers() {
            bool ok = !splitPeerDevices.empty();
            for (size_t r = 1; r < splitPeerDevices.size() && ok; ++r) {
                const int peer = splitPeerDevices[r];
                auto &rank = ranks.at(peer);
                FastllmCudaSetDevice(peer);
                ok = rank.peerGraph && FastllmCudaGraphInstantiate(rank.peerGraph, &rank.peerExec) && rank.peerExec;
            }
            FastllmCudaSetDevice(device);
            splitPeerGraphsReady = ok;
            if (!ok) ClearSplitPeerGraphs();
            return ok;
        }

        void LaunchSplitPeers() {
            if (!splitPeerGraphsReady) return;
            for (size_t r = 1; r < splitPeerDevices.size(); ++r) {
                const int peer = splitPeerDevices[r];
                auto &rank = ranks.at(peer);
                if (rank.peerExec && rank.peerStream) {
                    FastllmCudaSetDevice(peer);
                    AssertInFastLLM(FastllmCudaGraphLaunchOnStream(rank.peerExec, rank.peerStream),
                                    "DFlash TP split peer draft graph replay failed.");
                }
            }
            FastllmCudaSetDevice(device);
        }

        bool tagU64Active = false;

        void BeginTagU64Sync(const std::vector<int> &devices) {
            const bool capturing = FastllmCudaGraphIsCapturingFast();
            if (capturing) {
                ClearSplitPeerGraphs();
                splitPeerDevices = devices;
                bool ok = true;
                for (size_t r = 1; r < devices.size(); ++r) {
                    const int peer = devices[r];
                    FastllmCudaSetDevice(peer);
                    if (!FastllmCudaGraphBeginCapture()) {
                        ok = false;
                        break;
                    }
                }
                FastllmCudaSetDevice(device);
                AssertInFastLLM(ok, "DFlash TP split peer draft graph begin capture failed.");
                splitPeerCapturing = true;
                splitPeerCaptureLayer = 0;
                tagU64Active = true;
                return;
            }
            FastllmCudaSetDevice(device);
            FastllmCudaEventRecordCurrentThread(fork);
            for (size_t r = 1; r < devices.size(); ++r) {
                const int peer = devices[r];
                FastllmCudaSetDevice(peer);
                FastllmCudaCurrentThreadStreamWaitEvent(fork);
            }
            FastllmCudaSetDevice(device);
            tagU64Active = true;
        }

        void EndTagU64Sync(const std::vector<int> &devices) {
            if (!tagU64Active) return;
            tagU64Active = false;
            if (splitPeerCapturing) {
                splitPeerCapturing = false;
                bool ok = true;
                for (size_t r = 1; r < devices.size(); ++r) {
                    const int peer = devices[r];
                    auto &rank = ranks.at(peer);
                    FastllmCudaSetDevice(peer);
                    if (!FastllmCudaGraphEndCapture(&rank.peerGraph) || !rank.peerGraph) {
                        ok = false;
                    }
                }
                FastllmCudaSetDevice(device);
                splitPeerGraphsCaptured = ok;
                if (!ok) ClearSplitPeerGraphs();
                return;
            }
            for (size_t r = 1; r < devices.size(); ++r) {
                const int peer = devices[r];
                FastllmCudaSetDevice(peer);
                FastllmCudaEventRecordCurrentThread(ranks.at(peer).done);
            }
            FastllmCudaSetDevice(device);
            for (size_t r = 1; r < devices.size(); ++r) {
                FastllmCudaCurrentThreadStreamWaitEvent(ranks.at(devices[r]).done);
            }
        }

        // Fork the peer PTDSes from the root and join them before consuming a
        // partial. CUDA then captures the peer copies and kernels in one graph.
        template<class F> void RunRanks(const std::vector<int> &devices, Data &input, F &&run) {
            struct Restore {
                int device;
                ~Restore() { FastllmCudaSetDevice(device); }
            } restore{device};
            const bool capturing = FastllmCudaGraphIsCapturingFast();
            FastllmCudaEventRecordCurrentThread(fork);
            for (size_t r = 1; r < devices.size(); ++r) {
                const int peer = devices[r];
                auto &rank = ranks.at(peer);
                FastllmCudaSetDevice(peer);
                FastllmCudaCurrentThreadStreamWaitEvent(fork);
                // CUDA joins the stream through the event. Register that same
                // capture on this device so peer scratch stays pinned on replay.
                if (capturing) AssertInFastLLM(FastllmCudaGraphJoinCapture(), "DFlash TP graph join failed.");
                std::optional<FastllmCudaAllocationRecorder> recorder;
                if (FastllmCudaGraphPreparationActive()) recorder.emplace(&rank.allocations);
                Data localInput;
                PrepareTensor(localInput, peer, input.dataType, input.dims);
                if (!FastllmCudaDFlashCopyFromPeer(localInput.cudaData, input.cudaData, input.GetBytes())) {
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        localInput.cudaData, input.cudaData, input.GetBytes()), "DFlash TP input transfer failed.");
                }
                run(r, localInput);
                FastllmCudaEventRecordCurrentThread(rank.done);
            }
            FastllmCudaSetDevice(device);
            run(0, input);
            for (size_t r = 1; r < devices.size(); ++r)
                FastllmCudaCurrentThreadStreamWaitEvent(ranks.at(devices[r]).done);
        }

        std::map<const Data *, std::unique_ptr<Data>> packedLinears;
        bool preparedLinears = false;
        void PrepareLinear(const Data &w, bool allowQuantizeFp16 = false) {
            if (packedLinears.count(&w)) return;
            if (w.dataType == FLOAT16 && !allowQuantizeFp16) return;
            auto packed = std::make_unique<Data>();
            if (FastllmCudaDFlashPackSm70(w, *packed))
                packedLinears.emplace(&w, std::move(packed));
        }
        void PrepareShards(const Data &w, bool allowQuantizeFp16 = false) {
            for (const auto &shard : w.multiDeviceDatas) {
                if (!shard.second) continue;
                CudaDeviceScope selected({shard.first});
                PrepareLinear(*shard.second, allowQuantizeFp16);
            }
        }
        bool Project(const Data &input, const Data &w, Data &out, bool outputHalf = false) const {
            auto it = packedLinears.find(&w);
            if (it != packedLinears.end() && FastllmCudaDFlashProjectSm70(input, *it->second, w, out, outputHalf))
                return true;
            return FastllmCudaDFlashProjectDenseFp16Sm70(input, w, out, outputHalf);
        }
        bool ProjectSwiglu(const Data &input, const Data &w, Data &out) const {
            auto it = packedLinears.find(&w);
            if (it != packedLinears.end() && FastllmCudaDFlashProjectSwigluSm70(input, *it->second, w, out))
                return true;
            return FastllmCudaDFlashProjectSwigluDenseFp16Sm70(input, w, out);
        }

        bool ShardedMlp(const std::vector<int> &devices, Data &input, Data &gateup, Data &down, Data &output, Qwen35DFlashComputeWorkspace &weights, bool alreadyBroadcast = false, bool deferRootWaitSum = false, Data **deferredLocalPartial = nullptr) {
            Data half;
            Data *source = &input;
            if (gateup.dataType == NVFP4_BLOCK_16 && input.dataType != FLOAT16) {
                ToDataType(input, half, FLOAT16);
                source = &half;
            }
            auto runMlpRank = [&](size_t r, Data &localInput) {
                int peer = devices[r];
                auto &runner = Qwen35DFlashThreadLocalRunner(peer);
                Data middle, activated;
                Data &g = *gateup.multiDeviceDatas.at(peer), &d = *down.multiDeviceDatas.at(peer);
                if (!weights.ProjectSwiglu(localInput, g, activated)) {
                    if (weights.Project(localInput, g, middle)) {
                        qwen3cuda::Qwen3CudaSwiglu(runner, middle, activated);
                    } else {
                        qwen3cuda::Qwen3CudaLinearSwiglu(runner, localInput, g, *GetEmptyData(), middle, activated);
                    }
                }
                if (!weights.Project(activated, d, ranks.at(peer).partial)) {
                    qwen3cuda::Qwen3CudaLinear(runner, activated, d, *GetEmptyData(), ranks.at(peer).partial);
                }
            };
            if (tagU64Active && (devices.size() == 2 || devices.size() == 4) && source->dataType == BFLOAT16 && input.dataType == BFLOAT16) {
                const size_t inBytes = source->GetBytes();
                FastllmCudaSetDevice(device);
                if (!alreadyBroadcast) {
                    AssertInFastLLM(qwen4::FastllmSm70Tp4DraftBroadcast(source->cudaData, inBytes),
                                    "DFlash TP4 TagU64 MLP broadcast failed.");
                }
                for (size_t r = 1; r < devices.size(); ++r) {
                    const int peer = devices[r];
                    auto &rank = ranks.at(peer);
                    FastllmCudaSetDevice(peer);
                    std::optional<FastllmCudaAllocationRecorder> recorder;
                    if (FastllmCudaGraphPreparationActive()) recorder.emplace(&rank.allocations);
                    Data localInput;
                    PrepareTensor(localInput, peer, source->dataType, source->dims);
                    AssertInFastLLM(qwen4::FastllmSm70Tp4DraftPeerWaitLoad(int(r), localInput.cudaData, inBytes),
                                    "DFlash TP4 TagU64 MLP peer wait failed.");
                    runMlpRank(r, localInput);
                    AssertInFastLLM(qwen4::FastllmSm70Tp4DraftPeerPush(
                                        int(r), rank.partial.cudaData, rank.partial.GetBytes()),
                                    "DFlash TP4 TagU64 MLP peer push failed.");
                    if (splitPeerCapturing && splitPeerCaptureLayer == 0 && rank.peerL0DoneEv) {
                        FastllmCudaEventRecordExternalCurrentThread(rank.peerL0DoneEv);
                    }
                }
                if (splitPeerCapturing) ++splitPeerCaptureLayer;
                FastllmCudaSetDevice(device);
                runMlpRank(0, *source);
                auto &sum = ranks.at(device).partial;
                if (deferRootWaitSum && deferredLocalPartial) {
                    *deferredLocalPartial = &sum;
                    return true;
                }
                PrepareTensor(output, device, BFLOAT16, sum.dims);
                AssertInFastLLM(qwen4::FastllmSm70Tp4DraftRootWaitSumBf16(
                                    sum.cudaData, output.cudaData, output.Count(0)),
                                "DFlash TP4 TagU64 MLP root wait+sum failed.");
                return false;
            }
            RunRanks(devices, *source, runMlpRank);
            auto &sum = ranks.at(device).partial;
            if (devices.size() == 2 && sum.dataType == FLOAT16 && input.dataType == BFLOAT16) {
                PrepareTensor(output, device, input.dataType, sum.dims);
                if (FastllmCudaDFlashReducePeer(sum, ranks.at(devices[1]).partial, output)) return false;
            }
            if (devices.size() > 2 && sum.dataType == BFLOAT16 && input.dataType == BFLOAT16 &&
                FastllmCudaRuntimeArch() == 70) {
                PrepareTensor(output, device, BFLOAT16, sum.dims);
                std::vector<const Data *> parts;
                for (int peer : devices) parts.push_back(&ranks.at(peer).partial);
                if (FastllmCudaDFlashSumPeers(parts, output)) return false;
            }
            for (size_t r = 1; r < devices.size(); ++r) {
                auto &rank = ranks.at(devices[r]);
                PrepareTensor(rank.received, device, sum.dataType, sum.dims);
                AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    rank.received.cudaData, rank.partial.cudaData, sum.GetBytes()), "DFlash TP partial transfer failed.");
                qwen3cuda::Qwen3CudaAddTo(Qwen35DFlashThreadLocalRunner(device), sum, rank.received);
            }
            ToDataType(sum, output, input.dataType);
            return false;
        }

        static std::mutex &GraphPoolCaptureMutex() {
            static std::mutex mu;
            return mu;
        }

        struct Graph {
            void *graph = nullptr, *exec = nullptr;
            bool reserveBatchedScratch = false;
            std::vector<size_t> captureAllocations;
            bool warmed = false, disabled = false;
            std::thread::id warmedThread;
            std::vector<void*> reserved;

            void Clear() {
                if (exec) FastllmCudaGraphExecDestroy(exec);
                if (graph) FastllmCudaGraphDestroy(graph);
                if (!reserved.empty()) FastllmCudaGraphMemoryPoolRelease(reserved);
                exec = graph = nullptr;
                reserved.clear();
                warmed = false;
                warmedThread = std::thread::id();
            }

            template<class Body> void Run(Body &&body, bool enabled, Qwen35DFlashComputeWorkspace *tp = nullptr) {
                // Persistent eager buffers do not require graph capture.
                if (!enabled) { body(); return; }
                Qwen35CudaGraphPointerTableScope pointerScope(this);
                const std::thread::id currentThread = std::this_thread::get_id();
                if (disabled || !warmed || (!exec && warmedThread != currentThread)) {
                    std::optional<FastllmCudaAllocationRecorder> allocations;
                    std::optional<FastllmCudaGraphPreparation> preparing;
                    if (!disabled && reserveBatchedScratch) {
                        captureAllocations.clear();
                        allocations.emplace(&captureAllocations);
                        preparing.emplace();
                    }
                    body();
                    warmed = true;
                    warmedThread = currentThread;
                    return;
                }
                auto launch = [&]() {
                    if (!FastllmCudaGraphLaunch(exec))
                        throw std::runtime_error("DFlash compute graph launch failed");
                    if (tp && tp->splitPeerGraphsReady && !tp->skipSplitPeerLaunch)
                        tp->LaunchSplitPeers();
                };
                if (exec) { launch(); return; }
                bool captured = false;
                {
                std::lock_guard<std::mutex> capLock(Qwen35DFlashComputeWorkspace::GraphPoolCaptureMutex());
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                bool peersReady = true;
                if (tp) {
                    for (auto &entry : tp->ranks) {
                        if (entry.first == tp->device) continue;
                        FastllmCudaSetDevice(entry.first);
                        peersReady = FastllmCudaGraphPrepareCaptureDevice() &&
                            FastllmCudaReserveGraphWorkspace(entry.second.allocations);
                        if (!peersReady) break;
                    }
                    FastllmCudaSetDevice(tp->device);
                }
                bool pool = peersReady && FastllmCudaGraphPrepareCaptureDevice() &&
                            (!reserveBatchedScratch || FastllmCudaReserveGraphWorkspace(captureAllocations)) &&
                            FastllmCudaGraphMemoryPoolBegin();
                if (pool && FastllmCudaGraphBeginCapture()) {
                    try {
                        body();
                    } catch (...) {
                        const bool captureFailure = FastllmCudaGraphCaptureInvalidated() ||
                            FastllmCudaGetThreadError() || FastllmCudaGetGraphError();
                        void *failed = nullptr;
                        FastllmCudaGraphEndCapture(&failed);
                        if (failed) FastllmCudaGraphDestroy(failed);
                        FastllmCudaGraphMemoryPoolAbort();
                        if (!captureFailure) throw;
                        pool = false;
                    }
                    if (pool) {
                        captured = FastllmCudaGraphEndCapture(&graph) && graph &&
                            !FastllmCudaGetThreadError();
                        if (captured) {
                            captured = FastllmCudaGraphMemoryPoolEnd(reserved);
                            pool = false;
                        }
                        if (captured)
                            captured = FastllmCudaGraphInstantiate(graph, &exec);
                        if (captured && tp && tp->splitPeerGraphsCaptured)
                            captured = tp->InstantiateSplitPeers();
                    }
                }
                if (!captured) {
                    if (pool) FastllmCudaGraphMemoryPoolAbort();
                    if (tp) tp->ClearSplitPeerGraphs();
                    Clear();
                    disabled = true;
                    FastllmCudaClearThreadError();
                    FastllmCudaClearGraphError();
                }
                }
                if (captured) { launch(); return; }
                // Capture never executed the in-place residual operations.
                // Retry the shared body once against the unchanged input.
                body();
            }
        };

        struct Layer {
            Data normalized, attentionDynamic, attentionInput;
            Data query, key, value, mergedQkv;
            Data attentionHeads, tailInputHalf, tailInput, attentionOutput, convolvedAttention;
            void *attentionHeadsPointer = nullptr, *mlpOutputPointer = nullptr;
            Data mlpDynamic, mlpInput, mlpOutput, convolvedMlp;
            Data gate, up, gateup;
            Data halfAttentionDynamic, halfQkv, halfOutput;
            Data halfMlpDynamic, halfGateup, halfDown;
            Qwen35DFlashTpMlpWorkspace tpMlp;
            Graph prefix, tail, mlpTail;
        };
        int device = -1, blockSize = 0;
        bool logged = false, loggedSelected = false, tpBackbone = false;
        void *ropeInvFreqPointer = nullptr, *hiddenPointer = nullptr;
        Data embedding, hidden, positions;
        Graph proposal, selectedProposal;
        Data tokenIds, kvViews, attentionScratch, candidates, selector, headFp16;
        std::thread::id batchDraftThread;
        bool triedSelectorBooks = false;
        bool ownsSelectorBooks = true;
        void *selectorBooks = nullptr, *pinnedBooks = nullptr;
        size_t bookBytes = 0;
        Data transitionScores, batchResults;
        std::shared_ptr<Qwen35DFlashBatchReadback> readback;
        static void PrepareSharedSelectorBooks(std::shared_ptr<Qwen35DFlashComputeWorkspace> &books, int device,
                Data &pred, Data &succ, int vocab, int rank, int k) {
            if (books) return;
            books = std::make_shared<Qwen35DFlashComputeWorkspace>();
            books->device = device;
            books->PrepareSelectorBooks(pred, succ, vocab, rank, k);
            if (!books->selectorBooks) {
                // A peer may already be waiting on this rank's draft head.
                // Freeing its buffers here would synchronize that wait.
                FastllmCudaSetDevice(device);
                FastllmCudaClearBigBufferCurrentDevice();
                books->PrepareSelectorBooks(pred, succ, vocab, rank, k);
            }
        }
        void PrepareSelectorBooks(Data &pred, Data &succ, int vocab, int rank, int k) {
            if (k < 1 || k > 32 || rank < 1 || rank > 256 ||
                pred.dims != std::vector<int>({vocab, rank}) || pred.dims != succ.dims ||
                pred.dataType != BFLOAT16 || succ.dataType != BFLOAT16 ||
                !pred.cpuData || !succ.cpuData) {
                return;
            }
            bookBytes = pred.GetBytes();
            if (fastq4::MappedExperts::active()) {
                // Sparse transition scores read only the proposed token rows.
                // Leave full selector precision in a single immutable host slab.
                if (cudaHostAlloc(&pinnedBooks, 2*bookBytes, cudaHostAllocMapped) == cudaSuccess) {
                    if (cudaHostGetDevicePointer(&selectorBooks, pinnedBooks, 0) == cudaSuccess) {
                        std::memcpy(pinnedBooks, pred.cpuData, bookBytes);
                        std::memcpy(static_cast<uint8_t *>(pinnedBooks)+bookBytes, succ.cpuData, bookBytes);
                        if (activeRows > 1) PrepareTransitionScores(1, activeRows-1, k);
                        return;
                    }
                    cudaFreeHost(pinnedBooks);
                    pinnedBooks = nullptr;
                }
                cudaGetLastError();
            }
            uint64_t free = 0, total = 0;
            if (!FastllmCudaGetMemoryInfo(device, free, total) ||
                double(free) < 2 * bookBytes + double(128ULL << 20)) {
                return;
            }
            const auto status = FastllmCudaTryDirectMalloc(&selectorBooks, 2 * bookBytes);
            if (status == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) return;
            AssertInFastLLM(status == FASTLLM_CUDA_TRY_MALLOC_SUCCESS, "DFlash selector allocation failed.");
            FastllmCudaCopyFromHostToDevice(selectorBooks, pred.cpuData, bookBytes);
            FastllmCudaCopyFromHostToDevice((uint8_t *)selectorBooks + bookBytes, succ.cpuData, bookBytes);
            if (activeRows > 1) PrepareTransitionScores(1, activeRows - 1, k);
        }
        void PrepareTransitionScores(int batch, int slots, int k) {
            PrepareTensor(transitionScores, device, FLOAT32, {batch, slots, k, k});
        }
        int activeRows = 0;
        std::vector<Layer> layers;
        ~Qwen35DFlashComputeWorkspace() {
            if (device < 0) return;
            const int previous = FastllmCudaGetDevice();
            FastllmCudaSetDevice(device);
            ForceDeviceSync();
            proposal.Clear();
            selectedProposal.Clear();
            if (fork) FastllmCudaEventDestroy(fork);
            for (auto &rank : ranks) {
                FastllmCudaSetDevice(rank.first);
                if (rank.second.peerExec) FastllmCudaGraphExecDestroy(rank.second.peerExec);
                if (rank.second.peerGraph) FastllmCudaGraphDestroy(rank.second.peerGraph);
                if (rank.second.peerStream) FastllmCudaStreamDestroy(rank.second.peerStream);
                if (rank.second.peerStartEv) FastllmCudaEventDestroy(rank.second.peerStartEv);
                if (rank.second.peerL0DoneEv) FastllmCudaEventDestroy(rank.second.peerL0DoneEv);
                if (rank.second.done) FastllmCudaEventDestroy(rank.second.done);
            }
            FastllmCudaSetDevice(device);
            for (auto &layer : layers) {
                layer.prefix.Clear();
                layer.tail.Clear();
                layer.mlpTail.Clear();
            }
            layers.clear();
            embedding.FreeSpace(); hidden.FreeSpace(); positions.FreeSpace();
            tokenIds.FreeSpace(); kvViews.FreeSpace(); attentionScratch.FreeSpace();
            candidates.FreeSpace(); selector.FreeSpace(); headFp16.FreeSpace();
            transitionScores.FreeSpace();
            if (pinnedBooks) cudaFreeHost(pinnedBooks);
            else if (selectorBooks && ownsSelectorBooks) FastllmCudaDirectFree(selectorBooks);
            FastllmCudaSetDevice(previous);
        }
    };
    } // namespace

    static void Qwen35ReadPeerDraftEmbedding(const Data &ids, Data &weight, Data &hostRows) {
        const int device = weight.dataDeviceIds.front();
        // The outer draft executor must keep its device while the peer handles the embedding.
        static thread_local Executor peerExecutor;
        CudaDeviceScope selected({device});
        Qwen35ScopedGenericExecutor executor("cuda:" + std::to_string(device), peerExecutor);
        Data localIds;
        localIds.CopyFrom(ids);
        localIds.ToDevice(DataDevice::CUDA, {device}, true);
        Data rows;
        Embedding(localIds, weight, rows);
        hostRows.CopyFrom(rows);
        hostRows.ToDevice(DataDevice::CPU);
    }

    struct DraftWeights::DFlashPeerHeadCache {
        struct PeerGraphEntry {
            void *graph = nullptr;
            void *exec = nullptr;
            std::vector<void*> reserved;
            Data localHidden, localPacked, localScratch;
            bool warmed = false;
            bool disabled = false;
            int captureFailures = 0;
            ~PeerGraphEntry() {
                if (exec) FastllmCudaGraphExecDestroy(exec);
                if (graph) FastllmCudaGraphDestroy(graph);
                if (!reserved.empty()) FastllmCudaGraphMemoryPoolRelease(reserved);
            }
        };
        const int worldSize;
        const int rootDevice;
        std::vector<int> devices;
        std::vector<int> offsets;
        std::vector<Data*> heads;
        std::vector<std::unique_ptr<Data>> sm70PackedHeads;
        bool useSm70Packed = false;
        bool useSm70DenseFp16 = false;
        bool useSm70Tp4Transport = false;
        std::mutex eagerHeadMutex;
        std::vector<Data> eagerPeerLogits;
        std::vector<void*> peerStreams;
        std::vector<std::unordered_map<int, std::unique_ptr<PeerGraphEntry>>> peerEntries;

        bool UsesSm70Bf16Head() const { return useSm70Packed || useSm70DenseFp16; }
        bool UsesSm70QuantizedFp16Head() const {
            if (UsesSm70Bf16Head() || (worldSize != 2 && worldSize != 4) || int(heads.size()) != worldSize) {
                return false;
            }
            for (int r = 0; r < worldSize; ++r) {
                const Data *h = heads[r];
                if (!h || h->dataDevice != DataDevice::CUDA || !h->cudaData) return false;
                const bool quantizedNvfp4 =
                    h->dataType == DataType::NVFP4_BLOCK_16 ||
                    h->dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
                    h->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
                    h->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
                    h->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
                    h->dataType == DataType::NVFP4;
                if (!quantizedNvfp4) return false;
            }
            return true;
        }

        DFlashPeerHeadCache(const std::vector<int> &devs,
                            const std::vector<Data*> &headPtrs,
                            std::vector<std::unique_ptr<Data>> packed,
                            bool sm70Packed, bool sm70DenseFp16, bool sm70Tp4Transport)
            : worldSize(int(devs.size())),
              rootDevice(devs[0]),
              devices(devs),
              offsets(devs.size(), 0),
              heads(headPtrs),
              sm70PackedHeads(std::move(packed)),
              useSm70Packed(sm70Packed),
              useSm70DenseFp16(sm70DenseFp16),
              useSm70Tp4Transport(sm70Tp4Transport),
              eagerPeerLogits(devs.size()),
              peerStreams(devs.size(), nullptr),
              peerEntries(devs.size()) {
            const int prev = FastllmCudaGetDevice();
            for (int r = 1; r < worldSize; ++r) {
                offsets[r] = offsets[r - 1] + heads[r - 1]->dims[0];
                FastllmCudaSetDevice(devices[r]);
                peerStreams[r] = FastllmCudaStreamCreateHighPriority();
            }
            if (prev >= 0) FastllmCudaSetDevice(prev);
        }

        int FindPeerRank(int peerDevice) const {
            for (int r = 1; r < worldSize; ++r) {
                if (devices[r] == peerDevice) return r;
            }
            return -1;
        }

        ~DFlashPeerHeadCache() {
            const int previous = FastllmCudaGetDevice();
            for (int r = 1; r < worldSize; ++r) {
                FastllmCudaSetDevice(devices[r]);
                if (peerStreams[r]) FastllmCudaStreamSynchronize(peerStreams[r]);
                peerEntries[r].clear();
                if (peerStreams[r]) FastllmCudaStreamDestroy(peerStreams[r]);
                peerStreams[r] = nullptr;
            }
            sm70PackedHeads.clear();
            if (previous >= 0) FastllmCudaSetDevice(previous);
        }
    };

    int DraftWeights::DFlashTp2HeadRows(int device) const {
        if (dflashPeerHeadCache) {
            for (int r = 0; r < dflashPeerHeadCache->worldSize; ++r) {
                if (device == dflashPeerHeadCache->devices[r]) return dflashPeerHeadCache->heads[r]->dims[0];
            }
        }
        return 0;
    }

    void DraftWeights::PrepareDFlashTp2DraftHeads(
            const std::vector<int> &devices,
            const std::vector<Data*> &lmHeadShards) {
        dflashPeerHeadCache.reset();
        const auto &full = weight["lm_head.weight"].dims;
        const int world = int(devices.size());
        AssertInFastLLM(full.size() == 2 && (world == 2 || world == 4) && lmHeadShards.size() == devices.size(),
                        "Invalid TP draft head layout.");
        bool replicated = true;
        int vocabSum = 0;
        for (int r = 0; r < world; ++r) {
            const Data *head = lmHeadShards[r];
            AssertInFastLLM(head && head->dims.size() == 2 && head->dims[0] > 0 &&
                            head->dims[1] == full[1] && head->dataDevice == CUDA && head->cudaData &&
                            head->dataDeviceIds == std::vector<int>{devices[r]}, "Invalid TP draft head shard.");
            replicated = replicated && head->dims == full;
            vocabSum += head->dims[0];
        }
        AssertInFastLLM(replicated || vocabSum == full[0],
                        "TP draft head shards do not cover the vocabulary.");
        const int prevDev = FastllmCudaGetDevice();
        auto original = weight.weight.find(QwenDFlashCheckpointHead);
        const Data *checkpoint = original == weight.weight.end() ? nullptr : &original->second;
        if (checkpoint) {
            AssertInFastLLM((checkpoint->dataType == FLOAT16 || checkpoint->dataType == BFLOAT16) &&
                            checkpoint->cpuData && checkpoint->dims == full, "Invalid checkpoint draft head.");
        }
        std::vector<Data*> heads = lmHeadShards;
        std::vector<std::unique_ptr<Data>> sm70Packed;
        bool useSm70Packed = false;
        // A separate checkpoint head changes the pack source, not the peer transport.
        const bool usePeerHead = !replicated && qwen4::DecodeFusion::Current().peerDraftHead(world);
        bool allFp8Native = usePeerHead && !checkpoint;
        for (int r = 0; r < world && allFp8Native; ++r) {
            const Data &s = *lmHeadShards[r];
            allFp8Native = (s.dataType == FP8_E4M3 && !s.IsRepacked && !s.multiDeviceData &&
                            s.blockK == 1 && s.blockM >= s.dims[1] &&
                            s.scales.size() == size_t(s.dims[0]));
        }
        const bool allowLossyTp4HeadPack =
            usePeerHead && !checkpoint && world == 4 && Qwen35DraftQuantMode() != "off";
        if (allFp8Native || allowLossyTp4HeadPack) {
            sm70Packed.resize(world);
            bool allPacked = true;
            for (int r = 0; r < world; ++r) {
                FastllmCudaSetDevice(devices[r]);
                auto packed = std::make_unique<Data>();
                if (FastllmCudaDFlashPackSm70(*lmHeadShards[r], *packed)) {
                    sm70Packed[r] = std::move(packed);
                } else {
                    allPacked = false;
                    break;
                }
            }
            if (allPacked) {
                useSm70Packed = true;
            } else {
                sm70Packed.clear();
            }
        }
        if (!useSm70Packed) {
            const bool quantize = Qwen35DraftQuantMode() != "off";
            size_t vocabOffset = 0;
            for (int r = 0; r < (replicated ? 1 : world); ++r) {
                const int dev = devices[r];
                Data &src = *lmHeadShards[r];
                const size_t first = vocabOffset;
                vocabOffset += size_t(src.dims[0]);
                FastllmCudaSetDevice(dev);
                const bool canonicalFp4 = !checkpoint && src.dataType == NVFP4_BLOCK_16 && !src.IsRepacked;
                const bool volta = awq_sm70::Nvfp4Supported() &&
                                   src.dims[0] % 32 == 0 && src.dims[1] % 16 == 0;
                const bool canQuantize = quantize &&
                    (volta || FastllmCudaMarlinNVFP4Supported(src.dims[0], src.dims[1]));
                const bool keepNative = !canonicalFp4 && (replicated || !canQuantize);
                if (!checkpoint && keepNative) continue;

                // Transfer the staging allocation to the draft if it needs the native shard.
                decltype(dflashDraftLmHeads) staging;
                Data *draftSource = &src;
                if (checkpoint) {
                    Data &dense = staging[dev];
                    dense.dataType = checkpoint->dataType;
                    dense.UpdateUnitSize();
                    dense.dataDevice = CUDA;
                    dense.directMemory = true; // Release the checkpoint staging shard immediately after quantization.
                    dense.dataDeviceIds = {dev};
                    dense.Resize(src.dims);
                    dense.Allocate(false);
                    FastllmCudaCopyFromHostToDevice(dense.cudaData, checkpoint->cpuData + first * full[1] * sizeof(uint16_t),
                                                    dense.GetBytes());
                    draftSource = &dense;
                }
                Data &q = dflashDraftLmHeads[dev];
                if (keepNative || (q.dims.empty() && !Qwen35CopyOrQuantizeDraftHead(*draftSource, q))) {
                    dflashDraftLmHeads.erase(dev);
                    if (checkpoint) {
                        dflashDraftLmHeads.insert(staging.extract(dev));
                        heads[r] = draftSource;
                    }
                    continue;
                }
                q.name = "dflash.draft_lm_head_nvfp4.cuda:" + std::to_string(dev);
                q.weightType = WeightType::LINEAR;
                q.isModelWeight = true;
                Qwen35PrepareDraftNvfp4Layout(q, dev);
                heads[r] = &q;
            }
        }
        bool useSm70DenseFp16 = false;
        if (usePeerHead && !useSm70Packed) {
            bool allDenseFp16 = true;
            for (int r = 0; r < world && allDenseFp16; ++r) {
                const Data &h = *heads[r];
                allDenseFp16 = (h.dataType == FLOAT16 && !h.IsRepacked && !h.multiDeviceData &&
                                h.dataDevice == CUDA && h.cudaData &&
                                (reinterpret_cast<uintptr_t>(h.cudaData) & 15) == 0 &&
                                h.dims.size() == 2 && h.dims[0] >= 16 && (h.dims[0] % 16) == 0 &&
                                h.dims[1] >= 128 && (h.dims[1] % 64) == 0 &&
                                h.strides.size() == 2 && h.strides[0] == uint64_t(h.dims[1]) &&
                                h.strides[1] == 1);
            }
            useSm70DenseFp16 = allDenseFp16;
        }
        if (replicated) {
            dflashTargetLmHead = checkpoint ? heads[0] : lmHeadShards[0];
        } else {
            dflashPeerHeadCache = std::make_shared<DFlashPeerHeadCache>(
                devices, heads, std::move(sm70Packed), useSm70Packed, useSm70DenseFp16, usePeerHead);
            if (world == 2) {
                printf("[Qwen3.5 DFlash2 TP2] sharded draft head across cuda:%d,%d ([%d,%d] + [%d,%d], %s / %s).\n",
                       devices[0], devices[1], heads[0]->dims[0], full[1], heads[1]->dims[0], full[1],
                       heads[0]->dataType == NVFP4_BLOCK_16 ? "NVFP4" : "native",
                       heads[1]->dataType == NVFP4_BLOCK_16 ? "NVFP4" : "native");
                fflush(stdout);
            }
        }
        if (checkpoint) weight.weight.erase(original);
        FastllmCudaSetDevice(prevDev);
    }

    void DraftWeights::LaunchDFlashSplitPeerDraftRank(int peerDevice) {
        if (peerDevice < 0 || peerDevice >= 8) return;
        void *exec = dflashSplitPeerExecs[peerDevice];
        void *stream = dflashSplitPeerStreams[peerDevice];
        void *startEv = dflashSplitPeerStartEvs[peerDevice];
        if (!exec || !stream) return;
        FastllmCudaSetDevice(peerDevice);
        if (startEv) {
            FastllmCudaEventRecordCurrentThread(startEv);
            FastllmCudaStreamWaitEvent(stream, startEv);
        }
        AssertInFastLLM(FastllmCudaGraphLaunchOnStream(exec, stream),
                        "DFlash TP worker split peer draft graph replay failed.");
    }

    void DraftWeights::LaunchDFlashTp2PeerDraftHead(int peerDevice, int rows) {
        if (!dflashPeerHeadCache || rows <= 0) return;
        auto &cache = *dflashPeerHeadCache;
        const int rank = cache.FindPeerRank(peerDevice);
        if (rank <= 0) return;
        Data &headShard = *cache.heads[rank];
        const int offsetR = cache.offsets[rank];
        const int topK = dflashSelectorTopK;
        void *peerStream = cache.peerStreams[rank];

        FastllmCudaSetDevice(peerDevice);
        auto &ptr = cache.peerEntries[rank][rows];
        if (!ptr) {
            ptr = std::make_unique<DFlashPeerHeadCache::PeerGraphEntry>();
            const DataType inType = cache.UsesSm70Bf16Head() ? DataType::BFLOAT16 : DataType::FLOAT16;
            Qwen35DFlashComputeWorkspace::PrepareTensor(ptr->localHidden, peerDevice, inType, {1, rows, embed_dim});
            Qwen35DFlashComputeWorkspace::PrepareTensor(ptr->localPacked, peerDevice, DataType::INT32, {2 * rows * topK});
            const size_t scratchBytes = FastllmCudaDFlashTopKScratchBytes(rows);
            Qwen35DFlashComputeWorkspace::PrepareTensor(ptr->localScratch, peerDevice, DataType::INT8, {int(scratchBytes)});
        }
        auto &st = *ptr;
        if (st.exec && peerStream) {
            AssertInFastLLM(FastllmCudaGraphLaunchOnStream(st.exec, peerStream),
                            "DFlash TP peer draft head graph replay failed.");
            return;
        }
        auto peerBody = [&]() {
            Qwen3CudaDirectRunner &runner = Qwen35DFlashThreadLocalRunner(peerDevice);
            // A pool miss may synchronize the device. Reserve the Linear output
            // before queuing the GPU wait for a draft graph still being prepared.
            Data localLogits;
            Qwen35DFlashComputeWorkspace::PrepareTensor(localLogits, peerDevice,
                                                       cache.UsesSm70Bf16Head() ? DataType::FLOAT16 : st.localHidden.dataType,
                                                       {1, rows, headShard.dims[0]});
            if (cache.useSm70Tp4Transport) {
                AssertInFastLLM(qwen4::FastllmSm70Tp4DraftHeadPeerWaitLoad(rank, st.localHidden.cudaData, st.localHidden.GetBytes()),
                                "DFlash TP4 peer draft head wait/load failed.");
            } else
            {
                AssertInFastLLM(::FastllmTP2DraftHeadPeerWaitLoad(st.localHidden.cudaData, st.localHidden.GetBytes()),
                                "DFlash TP2 peer draft head wait/load failed.");
            }
            bool projected = false;
            if (cache.useSm70Packed) {
                projected = FastllmCudaDFlashProjectSm70(st.localHidden, *cache.sm70PackedHeads[rank], headShard, localLogits, true);
            } else if (cache.useSm70DenseFp16) {
                projected = FastllmCudaDFlashProjectDenseFp16Sm70(st.localHidden, headShard, localLogits, true);
            }
            if (!projected) {
                Data halfIn;
                Data *fp16Ptr = &st.localHidden;
                if (st.localHidden.dataType != DataType::FLOAT16) {
                    halfIn.CopyFrom(st.localHidden);
                    qwen3cuda::Qwen3CudaToDataType(runner, halfIn, DataType::FLOAT16);
                    fp16Ptr = &halfIn;
                }
                qwen3cuda::Qwen3CudaLinear(runner, *fp16Ptr, headShard, *GetEmptyData(), localLogits);
            }
            localLogits.Reshape({rows, localLogits.dims.back()});
            AssertInFastLLM(Qwen35DFlashShardTopK(runner, localLogits, st.localPacked, st.localScratch, topK, offsetR),
                            "DFlash TP peer draft head top-k failed.");
            if (cache.useSm70Tp4Transport) {
                AssertInFastLLM(qwen4::FastllmSm70Tp4DraftHeadPeerPublish(rank, st.localPacked.cudaData, st.localPacked.GetBytes()),
                                "DFlash TP4 peer draft head publish failed.");
            } else
            {
                AssertInFastLLM(::FastllmTP2DraftHeadPeerPublish(st.localPacked.cudaData, st.localPacked.GetBytes()),
                                "DFlash TP2 peer draft head publish failed.");
            }
        };
        if (!st.warmed || st.disabled || !peerStream || !Qwen35CudaGraphEnabled()) {
            peerBody();
            st.warmed = true;
            return;
        }
        bool captured = false;
        {
        std::lock_guard<std::mutex> capLock(Qwen35DFlashComputeWorkspace::GraphPoolCaptureMutex());
        FastllmCudaClearThreadError();
        FastllmCudaClearGraphError();
        // All peer head executables for this rank replay on peerStream. Their temporary
        // logits can use the same addresses; inputs and outputs remain per shape.
        FastllmCudaGraphScratchGroup scratchGroup(&cache.peerEntries[rank]);
        bool pool = FastllmCudaGraphPrepareCaptureDevice() && FastllmCudaGraphMemoryPoolBegin();
        if (!pool) {
            // Rank 0 may hold the process-wide graph memory-pool transaction while
            // capturing its own draft proposal graph on this same round; retry next round.
            FastllmCudaClearThreadError();
            FastllmCudaClearGraphError();
        } else if (FastllmCudaGraphBeginCapture()) {
            try {
                peerBody();
            } catch (...) {
                void *failed = nullptr;
                FastllmCudaGraphEndCapture(&failed);
                if (failed) FastllmCudaGraphDestroy(failed);
                FastllmCudaGraphMemoryPoolAbort();
                pool = false;
            }
            if (pool) {
                captured = FastllmCudaGraphEndCapture(&st.graph) && st.graph && !FastllmCudaGetThreadError();
                if (captured) {
                    captured = FastllmCudaGraphMemoryPoolEnd(st.reserved);
                    pool = false;
                }
                if (captured) captured = FastllmCudaGraphInstantiate(st.graph, &st.exec);
            }
        }
        if (!captured) {
            if (pool) FastllmCudaGraphMemoryPoolAbort();
            if (st.exec) { FastllmCudaGraphExecDestroy(st.exec); st.exec = nullptr; }
            if (st.graph) { FastllmCudaGraphDestroy(st.graph); st.graph = nullptr; }
            if (!st.reserved.empty()) { FastllmCudaGraphMemoryPoolRelease(st.reserved); st.reserved.clear(); }
            if (pool && ++st.captureFailures >= 4) st.disabled = true;
            FastllmCudaClearThreadError();
            FastllmCudaClearGraphError();
        }
        }
        if (captured && st.exec) {
            AssertInFastLLM(FastllmCudaGraphLaunchOnStream(st.exec, peerStream),
                            "DFlash TP peer draft head initial graph launch failed.");
            return;
        }
        peerBody();
    }

    void DraftWeights::RunDFlashTp2HostDraftHead(
            int device, Data &slotHidden, int rows, bool inGraph, bool peerActive,
            Data &candidateTopK, const std::function<void()> &onRank0AfterHead) {
        auto &cache = *dflashPeerHeadCache;
        const int world = cache.worldSize;
        const int dev0 = cache.rootDevice;
        const int topK = dflashSelectorTopK;
        Data &head0 = *cache.heads[0];
        AssertInFastLLM(device == dev0, "DFlash TP host draft head must run on root device.");

        FastllmCudaSetDevice(dev0);
        Qwen3CudaDirectRunner &runner0 = Qwen35DFlashThreadLocalRunner(dev0);
        Data convHidden;
        Data *srcHidden = &slotHidden;
        const DataType wantType = cache.UsesSm70Bf16Head() ? DataType::BFLOAT16 : DataType::FLOAT16;
        if (slotHidden.dataType != wantType) {
            convHidden.CopyFrom(slotHidden);
            qwen3cuda::Qwen3CudaToDataType(runner0, convHidden, wantType);
            srcHidden = &convHidden;
        }
        const size_t packedBytes = (size_t)2 * rows * topK * sizeof(int);
        Data gathered;
        Qwen35DFlashComputeWorkspace::PrepareTensor(gathered, dev0, DataType::INT32, {world, 2 * rows * topK});
        Data localPacked0;
        localPacked0.FakeFrom(gathered, 0);
        localPacked0.Resize({2 * rows * topK});
        Data localScratch0;
        const size_t scratchBytes = FastllmCudaDFlashTopKScratchBytes(rows);
        Qwen35DFlashComputeWorkspace::PrepareTensor(localScratch0, dev0, DataType::INT8, {int(scratchBytes)});

        auto runRank0Proj = [&](Data &localLogits0) {
            bool projected = false;
            if (cache.useSm70Packed) {
                projected = FastllmCudaDFlashProjectSm70(*srcHidden, *cache.sm70PackedHeads[0], head0, localLogits0, true);
            } else if (cache.useSm70DenseFp16) {
                projected = FastllmCudaDFlashProjectDenseFp16Sm70(*srcHidden, head0, localLogits0, true);
            }
            if (!projected) {
                Data halfIn;
                Data *fp16Ptr = srcHidden;
                if (srcHidden->dataType != DataType::FLOAT16) {
                    halfIn.CopyFrom(*srcHidden);
                    qwen3cuda::Qwen3CudaToDataType(runner0, halfIn, DataType::FLOAT16);
                    fp16Ptr = &halfIn;
                }
                qwen3cuda::Qwen3CudaLinear(runner0, *fp16Ptr, head0, *GetEmptyData(), localLogits0);
            }
        };

        if (peerActive) {
            if (cache.useSm70Tp4Transport) {
                AssertInFastLLM(qwen4::FastllmSm70Tp4DraftHeadSend(srcHidden->cudaData, srcHidden->GetBytes()),
                                "DFlash TP4 host draft head send failed.");
            } else
            {
                AssertInFastLLM(::FastllmTP2DraftHeadSend(srcHidden->cudaData, srcHidden->GetBytes()),
                                "DFlash TP2 host draft head send failed.");
            }
            Data localLogits0;
            runRank0Proj(localLogits0);
            localLogits0.Reshape({rows, localLogits0.dims.back()});
            AssertInFastLLM(Qwen35DFlashShardTopK(runner0, localLogits0, localPacked0, localScratch0, topK, 0),
                            "DFlash TP root draft head top-k failed.");
            if (onRank0AfterHead) onRank0AfterHead();
            if (cache.useSm70Tp4Transport) {
                AssertInFastLLM(qwen4::FastllmSm70Tp4DraftHeadRecv(
                    static_cast<uint8_t *>(gathered.cudaData) + packedBytes, packedBytes),
                    "DFlash TP4 host draft head recv failed.");
            } else
            {
                AssertInFastLLM(::FastllmTP2DraftHeadRecv(
                    static_cast<uint8_t *>(gathered.cudaData) + packedBytes, packedBytes),
                    "DFlash TP2 host draft head recv failed.");
            }
        } else {
            Data localLogits0;
            runRank0Proj(localLogits0);
            localLogits0.Reshape({rows, localLogits0.dims.back()});
            AssertInFastLLM(Qwen35DFlashShardTopK(runner0, localLogits0, localPacked0, localScratch0, topK, 0),
                            "DFlash TP fallback root draft head top-k failed.");
            if (onRank0AfterHead) onRank0AfterHead();
            FastllmCudaSyncCurrentThreadStream();

            const bool scalarProposal = rows <= dflashRuntimeBlockSize - 1 && !FastllmCudaGraphIsCapturingFast();
            std::unique_lock<std::mutex> peerLock(cache.eagerHeadMutex, std::defer_lock);
            if (scalarProposal) peerLock.lock();
            for (int r = 1; r < world; ++r) {
                const int devR = cache.devices[r];
                Data &headR = *cache.heads[r];
                const int offsetR = cache.offsets[r];
                FastllmCudaSetDevice(devR);
                Data peerHidden, temporaryLogits, peerPacked, peerScratch;
                Data &peerLogits = scalarProposal ? cache.eagerPeerLogits[r] : temporaryLogits;
                Qwen35DFlashComputeWorkspace::PrepareTensor(peerHidden, devR, srcHidden->dataType, srcHidden->dims);
                FastllmCudaMemcpyBetweenDevices(devR, peerHidden.cudaData, dev0, srcHidden->cudaData, srcHidden->GetBytes());
                FastllmCudaSetDevice(devR);
                Qwen3CudaDirectRunner &runnerR = Qwen35DFlashThreadLocalRunner(devR);
                bool projected = false;
                if (cache.useSm70Packed) {
                    projected = FastllmCudaDFlashProjectSm70(peerHidden, *cache.sm70PackedHeads[r], headR, peerLogits, true);
                } else if (cache.useSm70DenseFp16) {
                    projected = FastllmCudaDFlashProjectDenseFp16Sm70(peerHidden, headR, peerLogits, true);
                }
                if (!projected) {
                    Data halfIn;
                    Data *fp16Ptr = &peerHidden;
                    if (peerHidden.dataType != DataType::FLOAT16) {
                        halfIn.CopyFrom(peerHidden);
                        qwen3cuda::Qwen3CudaToDataType(runnerR, halfIn, DataType::FLOAT16);
                        fp16Ptr = &halfIn;
                    }
                    qwen3cuda::Qwen3CudaLinear(runnerR, *fp16Ptr, headR, *GetEmptyData(), peerLogits);
                }
                peerLogits.Reshape({rows, peerLogits.dims.back()});
                Qwen35DFlashComputeWorkspace::PrepareTensor(peerPacked, devR, DataType::INT32, {2 * rows * topK});
                Qwen35DFlashComputeWorkspace::PrepareTensor(peerScratch, devR, DataType::INT8, {int(scratchBytes)});
                AssertInFastLLM(Qwen35DFlashShardTopK(runnerR, peerLogits, peerPacked, peerScratch, topK, offsetR),
                                "DFlash TP fallback peer draft head top-k failed.");
                FastllmCudaSyncCurrentThreadStream();
                FastllmCudaMemcpyBetweenDevices(
                    dev0, static_cast<uint8_t *>(gathered.cudaData) + size_t(r) * packedBytes,
                    devR, peerPacked.cudaData, packedBytes);
            }
            FastllmCudaSetDevice(dev0);
        }

        ::fastllm::Qwen3CudaPrepareLocalOutput(candidateTopK, dev0);
        candidateTopK.dataType = DataType::FLOAT32;
        candidateTopK.UpdateUnitSize();
        candidateTopK.Resize({rows, topK * 2});
        candidateTopK.Allocate(false);
        AssertInFastLLM(
            FastllmCudaDFlashMergeTopK(gathered, candidateTopK, world, rows, 0, rows, topK),
            "DFlash TP host draft head merge top-k failed.");
        if (!inGraph) {
            FastllmCudaSyncCurrentThreadStream();
            candidateTopK.ToDevice(DataDevice::CPU);
        }
    }

    void *DraftWeights::PrepareReplayProposal(DFlashContext &context, void *&packet) {
        GenerationConfig sample;
        sample.top_k = 20;
        sample.temperature = 1;
        sample.do_sample = true;
        for (int i=0; i<3; ++i) {
            DFlashDraftBatchAsync pending;
            RunDFlashDraftBatch(0, {0}, {1}, {&sample}, {&context}, &pending);
            if (pending.active) FinishDFlashDraftBatchAsync(pending);
            ClearDFlashDeviceProposalPending(context);
        }
        auto &g = GetQwen35CudaGraphWorkspace(this, 0).dflashBatches[{1,dflashRuntimeBlockSize}];
        if (!g || !g->proposal.exec ||
            g->kvViews.GetBytes() != sizeof(FastllmDFlashKvView)*dflashLayers +
                2*dflashCheckpointBlockSize*sizeof(float) + sizeof(FastllmDFlashSelection))
            throw std::runtime_error("strict DFlash requires the full GPU selector graph");
        packet = g->kvViews.cudaData;
        return g->proposal.exec;
    }

    std::vector<int> DraftWeights::RunDFlashDraft(
            int device, const std::vector<int> &devices,
            int anchorToken, const GenerationConfig &generationConfig,
            DFlashContext &context, bool allowDeviceProposal) {
        PrepareDFlashWeightsForDevice(device);
        const bool useShortlist = !dflashDraftTokenIds.empty() && generationConfig.IsSimpleGreedy();
        AssertInFastLLM(HasDFlashWeights() &&
                            (int)context.draftKeyValues.size() == dflashLayers,
                        "DFlash draft weights or KV context are incomplete.\n");
        if (!Qwen35DFlashDraftFitsContext(
                max_positions, dflashCheckpointBlockSize,
                context.committedTokens)) {
            context.proposalTokens.clear();
            context.proposalCandidateIds.clear();
            context.proposalCandidateProbs.clear();
            return {};
        }
        if (devices.size() > 1 && !generationConfig.IsSimpleGreedy() && Qwen35CudaGraphEnabled())
            return RunDFlashDraftBatch(device, devices, {anchorToken}, {&generationConfig}, {&context}).front();
        Qwen35ScopedGenericExecutor executor(
            "cuda:" + std::to_string(device));
        FastllmCudaSetDevice(device);
        const int runtimeBlockSize = dflashRuntimeBlockSize;
        // Execute the checkpoint's trained block shape and mask any tail that
        // the runtime draft count does not use.  Besides keeping one stable
        // kernel shape, this makes B=2/4/6 use the efficient eight-row BF16
        // GEMM path while leaving the visible prefix mathematically identical.
        const int blockSize = dflashCheckpointBlockSize;
        const int slots = runtimeBlockSize - 1;
        const int cacheAllocationUnit =
            Qwen35DFlashCacheAllocationUnit(
                dflashSlidingWindow, blockSize);
        PrepareDFlashRotary(device);

        Data &embedWeight =
            weight[language_prefix + "embed_tokens.weight"];
        Data *draftEmbedWeight = &embedWeight;
        if (embedWeight.multiDeviceData) {
            auto embedIt = embedWeight.multiDeviceDatas.find(device);
            if (embedIt != embedWeight.multiDeviceDatas.end() &&
                embedIt->second != nullptr) {
                draftEmbedWeight = embedIt->second;
            }
        }
        bool useCudaEmbedding =
            (GetCudaEmbedding() || draftEmbedWeight->IsMappedCudaEmbedding()) && !GetLowMemMode() &&
            draftEmbedWeight->dataDevice == DataDevice::CUDA &&
            draftEmbedWeight->cudaData != nullptr &&
            !draftEmbedWeight->dataDeviceIds.empty() &&
            draftEmbedWeight->dataDeviceIds[0] == device;
        const bool peerCudaEmbedding = !useCudaEmbedding &&
            draftEmbedWeight->dataDevice == DataDevice::CUDA &&
            draftEmbedWeight->cudaData != nullptr &&
            !draftEmbedWeight->dataDeviceIds.empty() &&
            draftEmbedWeight->dataDeviceIds[0] != device;
        if (peerCudaEmbedding && !generationConfig.IsSimpleGreedy() && Qwen35CudaGraphEnabled())
            return RunDFlashDraftBatch(device, devices, {anchorToken}, {&generationConfig}, {&context}).front();
        Qwen35DFlashComputeWorkspace *compute = nullptr;
        const bool useComputeGraphs = Qwen35CudaGraphEnabled();
        const bool useImplicitAttention = Qwen35EnvDefaultEnabled("FASTLLM_CUDA_DFLASH_IMPLICIT_ATTENTION");
        // Volta serves the original dense vocabulary head and FP16 backbone.
        // Both can replay with the GEMM scratch recorded during graph warmup.
        const Data &head = DFlashLmHead();
        const bool voltaDenseHead = useComputeGraphs && (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120) &&
            !head.multiDeviceData && head.dataDevice == DataDevice::CUDA && head.cudaData &&
            head.dataDeviceIds == std::vector<int>{device} &&
            (head.dataType == DataType::FLOAT16 || head.dataType == DataType::BFLOAT16);
        const bool blockFp8Head = useComputeGraphs && head.dataType == DataType::FP8_E4M3 &&
            !head.multiDeviceData && head.dataDeviceIds == std::vector<int>{device} && head.dims.size() == 2 &&
            FastllmCudaCutlassCanLinearFP8E4M3Block128(head, DataType::BFLOAT16,
                std::max(8, blockSize), head.dims[1], head.dims[0]);
        const bool wantFullGraph = useComputeGraphs && useImplicitAttention && devices.size() <= 1 &&
            !dflashTpBackbonePrepared && !useShortlist &&
            (voltaDenseHead || blockFp8Head || !dflashNvfp4DraftLmHead.dims.empty()) &&
            dflashHeadDim == 128 && FastllmCudaDFlashGraphAttentionSupported(
                dflashHeads, dflashKvHeads, blockSize, dflashSlidingWindow);
        const bool greedy = generationConfig.IsSimpleGreedy();
        const bool fusedSingle = wantFullGraph && qwen4::DecodeFusion::Current().fusedDraftGraph(
            blockSize, dflashHeads, dflashKvHeads, dflashConvKernelSize);
        const bool wantSelectedGraph = wantFullGraph && !GetLowMemMode() &&
            (voltaDenseHead || (allowDeviceProposal && !greedy));
        const bool useComputeWorkspace = useCudaEmbedding &&
            (draftEmbedWeight->dataType == DataType::BFLOAT16 ||
             draftEmbedWeight->dataType == DataType::FLOAT16 ||
             draftEmbedWeight->dataType == DataType::FLOAT32) &&
            (useComputeGraphs || dflashTpBackbonePrepared) &&
            // Sharded MLPs stay outside the local graphs. Their persistent
            // output feeds a separate convolution/residual epilogue graph.
            (!dflashTpBackbonePrepared || dflashTpPairedMlpPrepared) &&
            blockSize >= 1 && blockSize <= 16 &&
            dflashHeadDim == 128 &&
            !FastllmCudaGraphIsCapturing();
        if (useComputeWorkspace) {
            auto &workspace = GetQwen35CudaGraphWorkspace(this, device);
            auto &entry = wantSelectedGraph ? workspace.dflashFullSelected
                        : (wantFullGraph ? workspace.dflashFull : workspace.dflashCompute);
            if (entry && (entry->device != device || entry->blockSize != blockSize ||
                          (wantFullGraph && entry->activeRows != runtimeBlockSize) ||
                          entry->layers.size() != size_t(dflashLayers) ||
                          entry->ropeInvFreqPointer != dflashRopeInvFreq.cudaData ||
                          entry->tpBackbone != dflashTpBackbonePrepared))
                entry.reset();
            if (!entry) {
                bool ready = true;
                for (int layer = 0; ready && layer < dflashLayers; ++layer) {
                    for (const char *suffix : {"attention_conv.kernel_projection.weight", "self_attn.mergeqkv.weight",
                                              "self_attn.o_proj.weight", "mlp_conv.kernel_projection.weight",
                                              "mlp.gateup_proj.weight", "mlp.down_proj.weight"}) {
                        const std::string name = "dflash.layers." + std::to_string(layer) + "." + suffix;
                        auto found = weight.weight.find(name);
                        if (found == weight.weight.end()) { ready = false; break; }
                        if (dflashTpBackbonePrepared &&
                            (std::string(suffix) == "mlp.gateup_proj.weight" ||
                             std::string(suffix) == "mlp.down_proj.weight")) {
                            const Data &w = found->second;
                            const bool gateup = std::string(suffix) == "mlp.gateup_proj.weight";
                            if (dflashTpPreparedDevices.size() <= 1 ||
                                dflashTpPreparedDevices.front() != device ||
                                w.dataType != DataType::NVFP4_BLOCK_16 ||
                                w.tpLinearType != (gateup ? TP_LINEAR_ROW : TP_LINEAR_COLUMN) ||
                                (gateup && w.tpPackType != TP_PACK_GATEUP) ||
                                !Qwen35DFlashHasTpShards(w, dflashTpPreparedDevices))
                                ready = false;
                            continue;
                        }
                        auto view = dflashNvfp4ViewWeights.find(found->second.name);
                        const Data &w = view == dflashNvfp4ViewWeights.end() ? found->second : view->second;
                        const bool bf16Controller = w.dataType == DataType::BFLOAT16 &&
                            Qwen35DFlashControllerProjection(suffix) && FastllmCudaRuntimeArch() == 120;
                        const bool voltaFp16 = wantFullGraph && voltaDenseHead && w.dataType == DataType::FLOAT16;
                        const bool bf16Down = Qwen35DFlashBf16Down(w) &&
                            (fusedSingle || FastllmCudaRuntimeArch() == 120);
                        if (w.multiDeviceData || w.dataDevice != DataDevice::CUDA || !w.cudaData ||
                            w.dataDeviceIds != std::vector<int>{device} ||
                            (!voltaFp16 && !bf16Controller && !bf16Down && (w.dataType != DataType::NVFP4_BLOCK_16 ||
                                                !FastllmCudaHasNVFP4MarlinLayout(w)))) {
                            ready = false; break;
                        }
                    }
                }
                if (ready) {
                    entry = std::make_shared<Qwen35DFlashComputeWorkspace>();
                    entry->device = device;
                    entry->blockSize = blockSize;
                    entry->activeRows = runtimeBlockSize;
                    entry->proposal.reserveBatchedScratch = voltaDenseHead;
                    entry->selectedProposal.reserveBatchedScratch = voltaDenseHead;
                    entry->tpBackbone = dflashTpBackbonePrepared;
                    entry->ropeInvFreqPointer = dflashRopeInvFreq.cudaData;
                    entry->proposal.reserveBatchedScratch = true;
                    entry->selectedProposal.reserveBatchedScratch = true;
                    entry->layers.resize(dflashLayers);
                }
            }
            compute = entry.get();
        }

        const bool full = compute && wantFullGraph;
        const bool fuseDraft = full && fusedSingle;
        auto projectController = [&](Data &input, Data &w, Data &out, Data *scratch) {
            if (fuseDraft && w.dataType == NVFP4_BLOCK_16 &&
                FastllmCudaDFlashProjectDenseFp16Sm70(input, w, out)) return;
            RunDFlashLinear(input, w, *GetEmptyData(), out, scratch);
        };
        std::vector<float> tokenValues(blockSize,
                                       (float)dflashMaskTokenId);
        tokenValues[0] = (float)anchorToken;
        Data eagerIds(DataType::FLOAT32, {1, blockSize}, tokenValues);
        Data &inputIds = full ? compute->tokenIds : eagerIds;
        Data eagerHiddenStates;
        Data &embeddingOutput = compute ? compute->embedding : eagerHiddenStates;
        Data &hiddenStates = compute ? compute->hidden : eagerHiddenStates;
        std::vector<float> positionValues(blockSize);
        for (int token = 0; token < blockSize; token++) {
            positionValues[token] =
                (float)(context.committedTokens + token);
        }
        Data eagerPositions(DataType::FLOAT32, {1, blockSize}, positionValues);
        Data &positions = compute ? compute->positions : eagerPositions;
        if (compute && !full) {
            Qwen3CudaPrepareLocalOutput(positions, device);
            positions.dataType = DataType::FLOAT32;
            positions.UpdateUnitSize();
            positions.Resize({1, blockSize});
            positions.Allocate(false);
            FastllmCudaCopyFromHostToDevice(positions.cudaData, positionValues.data(), blockSize * sizeof(float));
        } else if (!full) {
            positions.ToDevice(DataDevice::CUDA, {device}, true);
        }

        int cachedTokens = context.draftKeyValues[0].first.dims.size() == 3 ?
            context.draftKeyValues[0].first.dims[1] : 0;
        int cacheStart = context.committedTokens - cachedTokens;
        std::optional<Data> attentionMask;
        auto ensureAttentionMask = [&]() {
            if (attentionMask.has_value()) {
                return;
            }
            const int totalKeys = cachedTokens + blockSize;
            std::vector<float> maskValues(
                (size_t)blockSize * totalKeys, 0.0f);
            for (int query = 0; query < blockSize; query++) {
                int queryPosition = context.committedTokens + query;
                for (int keyIndex = 0; keyIndex < totalKeys; keyIndex++) {
                    int keyPosition = keyIndex < cachedTokens ?
                        cacheStart + keyIndex :
                        context.committedTokens + keyIndex - cachedTokens;
                    bool paddedDraftKey =
                        keyIndex >= cachedTokens + runtimeBlockSize;
                    if (paddedDraftKey ||
                        std::abs(queryPosition - keyPosition) >=
                            dflashSlidingWindow) {
                        maskValues[(size_t)query * totalKeys + keyIndex] =
                            1.0f;
                    }
                }
            }
            attentionMask.emplace(
                DataType::FLOAT32, std::vector<int>{1, blockSize, totalKeys},
                maskValues);
            ToDataType(*attentionMask, DataType::FLOAT16);
            attentionMask->ToDevice(DataDevice::CUDA, {device}, true);
        };

        if (!useImplicitAttention) {
            ensureAttentionMask();
        }

        if (compute && wantSelectedGraph && !compute->triedSelectorBooks) {
            compute->triedSelectorBooks = true;
            auto &sharedBooks = GetQwen35CudaGraphWorkspace(this, device).dflashBatchBooks;
            Qwen35DFlashComputeWorkspace::PrepareSharedSelectorBooks(sharedBooks, device,
                weight["dflash.candidate_selector.predecessor_codebook"],
                weight["dflash.candidate_selector.successor_codebook"], DFlashLmHead().dims[0],
                dflashSelectorRank, dflashSelectorTopK);
            if (sharedBooks->selectorBooks) {
                compute->selectorBooks = sharedBooks->selectorBooks;
                compute->bookBytes = sharedBooks->bookBytes;
                compute->ownsSelectorBooks = false;
                if (compute->activeRows > 1) {
                    compute->PrepareTransitionScores(1, compute->activeRows - 1, dflashSelectorTopK);
                }
            }
        }
        const bool selectOnDevice = compute && wantSelectedGraph && compute->selectorBooks;
        const FastllmDFlashSelection *deviceSelection = nullptr;
        if (full) {
            std::vector<FastllmDFlashKvView> views;
            Data shape;
            shape.dataType = DataType::FLOAT16;
            shape.dims = {dflashKvHeads, blockSize, dflashHeadDim};
            for (auto &kv : context.draftKeyValues) {
                for (Data *cache : {&kv.first, &kv.second}) {
                    AssertInFastLLM(cache->dims == std::vector<int>({dflashKvHeads, cachedTokens, dflashHeadDim}) &&
                        cache->dataDevice == DataDevice::CUDA && cache->cudaData &&
                        cache->dataDeviceIds == std::vector<int>{device}, "Invalid DFlash graph KV cache.");
                    Qwen35EnsureDraftSequenceCacheCapacity(*cache, shape, cacheAllocationUnit);
                    AssertInFastLLM(cache->strides[0] <= INT_MAX && cache->strides[1] == 128 &&
                                    cache->strides[2] == 1, "Invalid DFlash graph cache strides.");
                }
                views.push_back({kv.first.cudaData, kv.second.cudaData, (int)kv.first.strides[0],
                                 (int)kv.second.strides[0], cachedTokens});
            }
            // One upload per replay. Embed and RoPE read fixed views of the same
            // packet; the graph never embeds a particular request's cache address.
            const size_t kvBytes = views.size() * sizeof(FastllmDFlashKvView);
            const size_t rowBytes = tokenValues.size() * sizeof(float);
            const size_t selectionOffset = kvBytes + 2 * rowBytes;
            std::vector<uint8_t> packet(selectionOffset + sizeof(FastllmDFlashSelection));
            if (selectOnDevice) {
                auto matches = [&](const Qwen35DFlashDeviceProposal &proposal) {
                    return proposal.slots == slots && proposal.topK == dflashSelectorTopK &&
                           proposal.tokens.dataDeviceIds.front() == device;
                };
                if (!context.deviceProposal || !matches(*context.deviceProposal)) {
                    context.deviceProposal.reset();
                    {
                        std::lock_guard<std::mutex> lock(dflashProposalMutex);
                        for (auto &slot : dflashProposalSlots) {
                            if (slot.use_count() == 1 && matches(*slot)) {
                                FastllmCudaEventSynchronize(slot->ready);
                                slot->pending = false;
                                context.deviceProposal = slot;
                                break;
                            }
                        }
                    }
                    if (!context.deviceProposal)
                        context.deviceProposal = std::make_shared<Qwen35DFlashDeviceProposal>(device, slots, dflashSelectorTopK);
                }
                auto &out = *context.deviceProposal;
                FastllmDFlashSelection selection{};
                selection.verifyIds = (float *)out.verifyIds.cudaData;
                selection.tokens = (int *)out.tokens.cudaData;
                selection.candidateIds = (int *)out.ids.cudaData;
                selection.probabilities = (float *)out.probs.cudaData;
                selection.anchor = anchorToken;
                selection.vocab = DFlashLmHead().dims[0];
                selection.temperature = greedy ? 0.0f : std::max(1.e-5f, generationConfig.temperature);
                if (!greedy)
                    for (int pos = 0; pos < slots; ++pos) selection.uniforms[pos] = Qwen35DFlashSelectorUniform();
                memcpy(packet.data() + selectionOffset, &selection, sizeof(selection));
            }
            memcpy(packet.data(), views.data(), kvBytes);
            memcpy(packet.data() + kvBytes, tokenValues.data(), rowBytes);
            memcpy(packet.data() + kvBytes + rowBytes, positionValues.data(), rowBytes);
            Data &storage = compute->kvViews;
            Qwen3CudaPrepareLocalOutput(storage, device);
            storage.dataType = DataType::INT8;
            storage.Resize({(int)packet.size()});
            storage.Allocate(false);
            FastllmCudaCopyMtpHostInput(storage.cudaData, packet.data(), packet.size());
            if (selectOnDevice)
                deviceSelection = (const FastllmDFlashSelection *)((uint8_t *)storage.cudaData + selectionOffset);
            if (!inputIds.isFake) {
                inputIds.FakeFrom(storage, kvBytes);
                positions.FakeFrom(storage, kvBytes + rowBytes);
                for (Data *view : {&inputIds, &positions}) {
                    view->dataType = DataType::FLOAT32;
                    view->UpdateUnitSize();
                    view->Resize({1, blockSize});
                }
            }
        }

        Data eagerCandidates, eagerSelector;
        Data &candidateTopK = full ? compute->candidates : eagerCandidates;
        Data &selectorHidden = full ? compute->selector : eagerSelector;
        auto runDraft = [&]() {
            bool haveNorm = false;
            if (useCudaEmbedding) {
                if (!full) inputIds.ToDevice(DataDevice::CUDA, {device}, true);
                haveNorm = fuseDraft && qwen4::FastllmSm70DraftEmbedRmsNormBf16(
                    inputIds, *draftEmbedWeight, weight["dflash.layers.0.input_layernorm.weight"],
                    dflashRmsNormEps, hiddenStates, compute->layers[0].normalized);
                if (!haveNorm) Embedding(inputIds, *draftEmbedWeight, embeddingOutput);
            } else {
                // Keep the host table in the target path's established type.
                // Alternating the full 248k x hidden table between FP16 and BF16
                // once per proposal is far more expensive than converting the
                // eight selected rows after the lookup.
                DataType hostEmbeddingType = embedWeight.dataType;
                if (hostEmbeddingType != DataType::FLOAT16 &&
                    hostEmbeddingType != DataType::BFLOAT16 &&
                    hostEmbeddingType != DataType::FLOAT32) {
                    hostEmbeddingType = DataType::BFLOAT16;
                }
                if (peerCudaEmbedding) {
                    Qwen35ReadPeerDraftEmbedding(inputIds, *draftEmbedWeight, hiddenStates);
                    hiddenStates.ToDevice(DataDevice::CUDA, {device}, true);
                } else {
                    Qwen35CpuEmbeddingDirect(
                        inputIds, embedWeight, hiddenStates,
                        hostEmbeddingType);
                    hiddenStates.ToDevice(DataDevice::CUDA, {device}, true);
                }
            }
            if (compute) {
                // BF16 embedding weights can produce FP32 output. Keep that
                // allocation separate from the fixed-width BF16 graph input.
                if (!haveNorm) ToDataType(embeddingOutput, hiddenStates, DataType::BFLOAT16);
            } else if (hiddenStates.dataType != DataType::BFLOAT16) {
                ToDataType(hiddenStates, DataType::BFLOAT16);
            }

            if (compute && compute->hiddenPointer != hiddenStates.cudaData) {
                for (auto &layer : compute->layers) {
                    layer.prefix.Clear(); layer.tail.Clear(); layer.mlpTail.Clear();
                }
                compute->hiddenPointer = hiddenStates.cudaData;
            }
            bool computeCompatible = true;

            auto isNvfp4Draft = [&](const Data &w) -> bool {

                const auto it = dflashNvfp4ViewWeights.find(w.name);
                const Data &eff = (it == dflashNvfp4ViewWeights.end()) ? w : it->second;
                return eff.dataType == DataType::NVFP4_BLOCK_16;
            };
            auto dynamicConvolve = [&](const Data &source,
                                       Data &dynamicProjection,
                                       Data &baseKernel,
                                       int side,
                                       Data &output, Data *residual = nullptr,
                                       DataType outType = DataType::BFLOAT16) {
                if (Qwen35TryDFlashDynamicConv(device, source, dynamicProjection, baseKernel, side,
                        blockSize, dflashConvGroupSize, dflashConvKernelSize, output, residual, outType)) return;
                computeCompatible = false;
                Data bfSource;
                const Data *srcPtr = &source;
                if (source.dataType != DataType::BFLOAT16) {
                    ToDataType(source, bfSource, DataType::BFLOAT16);
                    srcPtr = &bfSource;
                }
                RunDFlashDynamicConvolutionFallback(
                    *srcPtr, dynamicProjection, baseKernel, side, blockSize,
                    output);
                if (residual) AddTo(*residual, output);
            };

            for (int layerIndex = 0; layerIndex < dflashLayers; layerIndex++) {
                const std::string prefix = "dflash.layers." +
                    std::to_string(layerIndex) + ".";
                std::optional<Qwen35DFlashComputeWorkspace::Layer> eagerLayer;
                auto &buffers = compute ? compute->layers[layerIndex] : eagerLayer.emplace();
                Data &normalized = buffers.normalized, &attentionDynamic = buffers.attentionDynamic;
                Data &attentionInput = buffers.attentionInput;
                Data &query = buffers.query, &key = buffers.key, &value = buffers.value, &mergedQkv = buffers.mergedQkv;
                bool wroteKv = false;
                auto runPrefix = [&]() {
                    // Serving reuses its outer graph. A BLAS plan miss on another worker
                    // must not start nested candidate timing captures.
                    GraphCaptureScope capturePolicy(!generationConfig.causalServingCache);
                    if (!haveNorm) {
                        RMSNorm(hiddenStates, weight[prefix + "input_layernorm.weight"], dflashRmsNormEps, normalized);
                    }
                    projectController(normalized, weight[prefix + "attention_conv.kernel_projection.weight"],
                                      attentionDynamic, compute ? &buffers.halfAttentionDynamic : nullptr);
                    bool fusedQkvPrepared = false;
                    auto mergedQkvIt = weight.weight.find(
                        prefix + "self_attn.mergeqkv.weight");
                    const DataType attnInType = (mergedQkvIt != weight.weight.end() && isNvfp4Draft(mergedQkvIt->second))
                        ? DataType::FLOAT16 : DataType::BFLOAT16;
                    dynamicConvolve(
                        normalized, attentionDynamic,
                        weight[prefix + "attention_conv.base_kernel"], 0,
                        attentionInput, nullptr, attnInType);
                    if (mergedQkvIt != weight.weight.end()) {
                        const int qChannels = dflashHeads * dflashHeadDim;
                        const int kvChannels = dflashKvHeads * dflashHeadDim;
                        RunDFlashLinear(attentionInput, mergedQkvIt->second,
                               *GetEmptyData(), mergedQkv, compute ? &buffers.halfQkv : nullptr);
                        for (auto item : {
                                 std::make_pair(&query, dflashHeads),
                                 std::make_pair(&key, dflashKvHeads),
                                 std::make_pair(&value, dflashKvHeads)}) {
                            ::fastllm::Qwen3CudaPrepareLocalOutput(
                                *item.first, device);
                            item.first->dataType = DataType::FLOAT16;
                            item.first->UpdateUnitSize();
                            item.first->Resize(
                                {item.second, blockSize, dflashHeadDim});
                            item.first->Allocate(false);
                        }
                        const auto *view = fuseDraft && FastllmCudaDFlashCanWriteProposalKv(1)
                            ? static_cast<const FastllmDFlashKvView *>(compute->kvViews.cudaData) + layerIndex : nullptr;
                        fusedQkvPrepared = FastllmCudaDFlashPrepareQKVFused(
                            mergedQkv,
                            weight[prefix + "self_attn.q_norm.weight"],
                            weight[prefix + "self_attn.k_norm.weight"],
                            positions, dflashRopeInvFreq,
                            query, key, value, blockSize, dflashHeads,
                            dflashKvHeads, dflashHeadDim, dflashRmsNormEps, view, blockSize);
                        wroteKv = view && fusedQkvPrepared;
                        if (!fusedQkvPrepared) {
                            computeCompatible = false;
                            for (Data *output : {&query, &key, &value}) {
                                output->FreeSpace();
                                output->dims.clear();
                                output->strides.clear();
                                output->expansionDims.clear();
                            }
                            Split(mergedQkv, -1, 0, qChannels, query);
                            Split(mergedQkv, -1, qChannels,
                                  qChannels + kvChannels, key);
                            Split(mergedQkv, -1, qChannels + kvChannels,
                                  qChannels + 2 * kvChannels, value);
                        }
                    } else {
                        Linear(attentionInput,
                               weight[prefix + "self_attn.q_proj.weight"],
                               *GetEmptyData(), query);
                        Linear(attentionInput,
                               weight[prefix + "self_attn.k_proj.weight"],
                               *GetEmptyData(), key);
                        Linear(attentionInput,
                               weight[prefix + "self_attn.v_proj.weight"],
                               *GetEmptyData(), value);
                    }
                    if (!fusedQkvPrepared) {
                        query.Reshape(
                            {1, blockSize, dflashHeads, dflashHeadDim});
                        key.Reshape(
                            {1, blockSize, dflashKvHeads, dflashHeadDim});
                        value.Reshape(
                            {1, blockSize, dflashKvHeads, dflashHeadDim});
                        RMSNorm(query,
                                weight[prefix + "self_attn.q_norm.weight"],
                                dflashRmsNormEps, query);
                        RMSNorm(key,
                                weight[prefix + "self_attn.k_norm.weight"],
                                dflashRmsNormEps, key);
                        AssertInFastLLM(FastllmCudaDFlashApplyRope(query, positions, dflashRopeInvFreq),
                                          "DFlash RoPE input is unsupported.\n");
                        AssertInFastLLM(FastllmCudaDFlashApplyRope(key, positions, dflashRopeInvFreq),
                                          "DFlash RoPE input is unsupported.\n");
                        PermuteSelf(query, {0, 2, 1, 3});
                        PermuteSelf(key, {0, 2, 1, 3});
                        PermuteSelf(value, {0, 2, 1, 3});
                        query.Reshape(
                            {dflashHeads, blockSize, dflashHeadDim});
                        key.Reshape(
                            {dflashKvHeads, blockSize, dflashHeadDim});
                        value.Reshape(
                            {dflashKvHeads, blockSize, dflashHeadDim});
                        ToDataType(query, DataType::FLOAT16);
                        ToDataType(key, DataType::FLOAT16);
                        ToDataType(value, DataType::FLOAT16);
                    }

                };
                if (compute && !full) {
                    buffers.prefix.Run(runPrefix, useComputeGraphs);
                    if (!computeCompatible) buffers.prefix.disabled = true;
                } else runPrefix();

                Data eagerAttentionHeads;
                Data &attentionHeads = compute ? buffers.attentionHeads : eagerAttentionHeads;
                Data *tailInput = &attentionHeads;
                if (full) {
                    Qwen3CudaPrepareLocalOutput(buffers.tailInput, device);
                    buffers.tailInput.dataType = isNvfp4Draft(weight[prefix + "self_attn.o_proj.weight"])
                        ? DataType::FLOAT16 : DataType::BFLOAT16;
                    buffers.tailInput.UpdateUnitSize();
                    Qwen3CudaPrepareLocalOutput(compute->attentionScratch, device);
                    FastllmCudaDFlashGraphAttention(query, key, value,
                        static_cast<const FastllmDFlashKvView *>(compute->kvViews.cudaData) + layerIndex,
                        compute->attentionScratch, buffers.tailInput, runtimeBlockSize, dflashSlidingWindow,
                        1.0f / std::sqrt((float)dflashHeadDim), 1, wroteKv);
                    tailInput = &buffers.tailInput;
                } else {
                    Data &keyCache = context.draftKeyValues[layerIndex].first;
                    Data &valueCache = context.draftKeyValues[layerIndex].second;
                    AssertInFastLLM(keyCache.dims.size() == 3 &&
                                        valueCache.dims.size() == 3 &&
                                        keyCache.dims[1] == cachedTokens &&
                                        valueCache.dims[1] == cachedTokens,
                                    "DFlash draft KV cache is out of sync.\n");
                    int oldKeyTokens = keyCache.dims[1];
                    int oldValueTokens = valueCache.dims[1];
                    Qwen35AppendDraftSequenceCache(
                        keyCache, key, cacheAllocationUnit);
                    Qwen35AppendDraftSequenceCache(
                        valueCache, value, cacheAllocationUnit);
                    bool implicitAttention = false;
                    if (useImplicitAttention) {
                        ::fastllm::Qwen3CudaPrepareLocalOutput(
                            attentionHeads, device);
                        attentionHeads.dataType = DataType::FLOAT16;
                        attentionHeads.UpdateUnitSize();
                        attentionHeads.Resize(
                            {dflashHeads, blockSize, dflashHeadDim});
                        attentionHeads.Allocate(false);
                        implicitAttention = FastllmCudaDFlashAttention(
                            query, keyCache, valueCache, attentionHeads,
                            dflashHeads / dflashKvHeads,
                            1.0f / std::sqrt((float)dflashHeadDim),
                            runtimeBlockSize, dflashSlidingWindow);
                        if (!implicitAttention) {
                            attentionHeads.FreeSpace();
                            attentionHeads.dims.clear();
                            attentionHeads.strides.clear();
                            attentionHeads.expansionDims.clear();
                        }
                    }
                    if (!implicitAttention) {
                        ensureAttentionMask();
                        Attention(query, keyCache, valueCache, *attentionMask,
                                  attentionHeads, dflashHeads / dflashKvHeads,
                                  1.0f / std::sqrt((float)dflashHeadDim), 2);
                    }
                    Qwen35ResizeDraftSequenceCache(keyCache, oldKeyTokens);
                    Qwen35ResizeDraftSequenceCache(valueCache, oldValueTokens);
                    if (compute) {
                        if (buffers.attentionHeadsPointer != attentionHeads.cudaData) {
                            buffers.tail.Clear();
                            buffers.attentionHeadsPointer = attentionHeads.cudaData;
                        }
                        tailInput = &buffers.tailInput;
                    } else {
                        PermuteSelf(attentionHeads, {1, 0, 2});
                        attentionHeads.Reshape({1, blockSize, dflashHeads * dflashHeadDim});
                        ToDataType(attentionHeads, DataType::BFLOAT16);
                    }
                }
                Data &mlpDynamic = buffers.mlpDynamic, &mlpInput = buffers.mlpInput;
                Data &mlpOutput = buffers.mlpOutput;
                auto runTail = [&]() {
                    GraphCaptureScope capturePolicy(!generationConfig.causalServingCache);
                    if (compute && !full) {
                        Qwen3CudaPrepareLocalOutput(buffers.tailInputHalf, device);
                        buffers.tailInputHalf.dataType = DataType::FLOAT16;
                        buffers.tailInputHalf.UpdateUnitSize();
                        buffers.tailInputHalf.Resize({1, blockSize, dflashHeads, dflashHeadDim});
                        buffers.tailInputHalf.Allocate(false);
                        attentionHeads.Reshape({1, dflashHeads, blockSize, dflashHeadDim});
                        const bool permuted = FastllmCudaPermuteTo(
                            attentionHeads, buffers.tailInputHalf, {0, 2, 1, 3});
                        attentionHeads.Reshape({dflashHeads, blockSize, dflashHeadDim});
                        AssertInFastLLM(permuted, "DFlash graph attention transpose failed.");
                        buffers.tailInputHalf.Reshape({1, blockSize, dflashHeads * dflashHeadDim});
                        ToDataType(buffers.tailInputHalf, buffers.tailInput, DataType::BFLOAT16);
                    }
                    Data &attentionOutput = buffers.attentionOutput;
                    RunDFlashLinear(*tailInput,
                           weight[prefix + "self_attn.o_proj.weight"],
                           *GetEmptyData(), attentionOutput, compute ? &buffers.halfOutput : nullptr);
                    auto &postNorm = weight[prefix + "post_attention_layernorm.weight"];
                    auto &base = weight[prefix + "attention_conv.base_kernel"];
                    if (!fuseDraft || !FastllmCudaDFlashConvAddRmsNorm(attentionOutput, attentionDynamic, base,
                            hiddenStates, postNorm, normalized, blockSize, dflashConvGroupSize, dflashRmsNormEps)) {
                        dynamicConvolve(attentionOutput, attentionDynamic, base, 1, buffers.convolvedAttention, &hiddenStates);
                        RMSNorm(hiddenStates, postNorm, dflashRmsNormEps, normalized);
                    }
                    projectController(normalized, weight[prefix + "mlp_conv.kernel_projection.weight"],
                                      mlpDynamic, compute ? &buffers.halfMlpDynamic : nullptr);
                    auto gateupCheckIt = weight.weight.find(prefix + "mlp.gateup_proj.weight");
                    const bool canFp16Mlp = (devices.size() <= 1) && gateupCheckIt != weight.weight.end() &&
                        isNvfp4Draft(gateupCheckIt->second);
                    dynamicConvolve(
                        normalized, mlpDynamic,
                        weight[prefix + "mlp_conv.base_kernel"], 0,
                        mlpInput, nullptr, canFp16Mlp ? DataType::FLOAT16 : DataType::BFLOAT16);
                };
                auto runMlp = [&]() {
                    GraphCaptureScope capturePolicy(!generationConfig.causalServingCache);
                    auto gateupIt = weight.weight.find(
                        prefix + "mlp.gateup_proj.weight");
                    auto downIt = weight.weight.find(
                        prefix + "mlp.down_proj.weight");
                    bool pairedTpMlp =
                        gateupIt != weight.weight.end() &&
                        downIt != weight.weight.end() &&
                        RunDFlashTensorParallelMlp(
                            device, mlpInput, gateupIt->second,
                            downIt->second, mlpOutput, compute ? &buffers.tpMlp : nullptr);
                    if (!pairedTpMlp) {
                        Data &gate = buffers.gate, &up = buffers.up, &gateup = buffers.gateup;
                        bool fusedGateupPrepared = false;
                        if (fuseDraft && gateupIt != weight.weight.end() && downIt != weight.weight.end() &&
                            Qwen35DFlashBf16Down(downIt->second) && gateupIt->second.dataType == NVFP4_BLOCK_16 &&
                            FastllmCudaDFlashProjectSwigluDenseFp16Sm70(mlpInput, gateupIt->second, gate)) {
                            fusedGateupPrepared = true;
                        } else if (gateupIt != weight.weight.end()) {
                            if (compute)
                                RunDFlashLinear(mlpInput, gateupIt->second, *GetEmptyData(), gateup,
                                                &buffers.halfGateup);
                            else
                                RunDFlashGateupLinear(device, mlpInput, gateupIt->second, gateup);
                            ::fastllm::Qwen3CudaPrepareLocalOutput(gate, device);
                            gate.dataType = isNvfp4Draft(weight[prefix + "mlp.down_proj.weight"])
                                ? DataType::FLOAT16 : DataType::BFLOAT16;
                            gate.UpdateUnitSize();
                            gate.Resize(
                                {1, blockSize, dflashIntermediateSize});
                            gate.Allocate(false);
                            fusedGateupPrepared =
                                FastllmCudaDFlashPrepareGateup(
                                    gateup, gate, blockSize,
                                    dflashIntermediateSize);
                            if (!fusedGateupPrepared) {
                                gate.FreeSpace();
                                gate.dims.clear();
                                gate.strides.clear();
                                gate.expansionDims.clear();
                                Split(gateup, -1, 0, dflashIntermediateSize, gate);
                                Split(gateup, -1, dflashIntermediateSize,
                                      2 * dflashIntermediateSize, up);
                            }
                        } else {
                            RunDFlashLinear(
                                mlpInput,
                                weight[prefix + "mlp.gate_proj.weight"],
                                *GetEmptyData(), gate);
                            RunDFlashLinear(
                                mlpInput,
                                weight[prefix + "mlp.up_proj.weight"],
                                *GetEmptyData(), up);
                        }
                        if (!fusedGateupPrepared) {
                            computeCompatible = false;
                            ToDataType(gate, DataType::FLOAT16);
                            ToDataType(up, DataType::FLOAT16);
                            Silu(gate, gate);
                            MulTo(gate, up);
                            ToDataType(gate, DataType::BFLOAT16);
                        }
                        RunDFlashLinear(gate, weight[prefix + "mlp.down_proj.weight"],
                               *GetEmptyData(), mlpOutput, compute ? &buffers.halfDown : nullptr);
                    }
                };
                auto runMlpTail = [&]() {
                    GraphCaptureScope capturePolicy(!generationConfig.causalServingCache);
                    auto &base = weight[prefix + "mlp_conv.base_kernel"];
                    haveNorm = false;
                    if (fuseDraft) {
                        const int next = layerIndex + 1;
                        Data &nextWeight = next == dflashLayers ? weight["dflash.norm.weight"]
                            : weight["dflash.layers." + std::to_string(next) + ".input_layernorm.weight"];
                        Data &out = next == dflashLayers ? buffers.normalized : compute->layers[next].normalized;
                        haveNorm = FastllmCudaDFlashConvAddRmsNorm(mlpOutput, mlpDynamic, base, hiddenStates,
                            nextWeight, out, blockSize, dflashConvGroupSize, dflashRmsNormEps);
                    }
                    if (!haveNorm) {
                        dynamicConvolve(mlpOutput, mlpDynamic, base, 1, buffers.convolvedMlp, &hiddenStates);
                    }
                };
                if (compute && compute->tpBackbone) {
                    buffers.tail.Run(runTail, useComputeGraphs);
                    if (!computeCompatible) buffers.tail.disabled = true;
                    runMlp();
                    if (buffers.mlpOutputPointer != mlpOutput.cudaData) {
                        buffers.mlpTail.Clear();
                        buffers.mlpOutputPointer = mlpOutput.cudaData;
                    }
                    buffers.mlpTail.Run(runMlpTail, useComputeGraphs);
                    if (!computeCompatible) buffers.mlpTail.disabled = true;
                } else {
                    auto runFullTail = [&]() { runTail(); runMlp(); runMlpTail(); };
                    if (compute && !full) {
                        buffers.tail.Run(runFullTail, useComputeGraphs);
                        if (!computeCompatible) buffers.tail.disabled = true;
                    } else runFullTail();
                }
            }

            if (compute && !full && !compute->logged && std::all_of(
                    compute->layers.begin(), compute->layers.end(), [&](const auto &layer) {
                        return layer.prefix.exec != nullptr && layer.tail.exec != nullptr &&
                            (!compute->tpBackbone || layer.mlpTail.exec != nullptr);
                    })) {
                printf("[DFlash] compute CUDA graphs ready: device=%d layers=%d rows=%d.\n",
                       device, dflashLayers, blockSize);
                compute->logged = true;
            }

            if (!haveNorm) {
                RMSNorm(hiddenStates, weight["dflash.norm.weight"], dflashRmsNormEps, hiddenStates);
            }
            Data &normed = haveNorm ? compute->layers.back().normalized : hiddenStates;
            Data slotHidden;
            Split(normed, 1, 1, runtimeBlockSize, slotHidden);
            // FastLLM's BF16 linear uses a latency-oriented GEMV path below eight
            // rows.  That path is a poor fit for the 248k-vocabulary lm_head: for
            // DFlash B<=8 it launches one reduction block per vocabulary row.
            // Pad only this projection to eight rows so cuBLAS handles it as GEMM;
            // row 0 (the anchor) and padded rows are discarded below.
            const int lmHeadRows = std::max(8, blockSize);
            Data lmHeadHidden;
            if (blockSize == lmHeadRows) {
                Copy(normed, lmHeadHidden);
            } else {
                Data zeroRow, padding;
                Split(normed, 1, 0, 1, zeroRow);
                Mul(zeroRow, 0.0f, zeroRow);
                Repeat(zeroRow, 1, lmHeadRows - blockSize, padding);
                Cat(normed, padding, 1, lmHeadHidden);
            }

            std::vector<int> draftDevices =
                devices.empty() ? std::vector<int>{device} : devices;
            const bool useTp2HostHead = (!useShortlist &&
                                         dflashPeerHeadCache &&
                                         dflashPeerHeadCache->rootDevice == device);
            if (useTp2HostHead) {
                RunDFlashTp2HostDraftHead(device, slotHidden, slots, full, dflashTpPeerHeadActive,
                    candidateTopK, [&]() {
                        FastllmCudaSetDevice(device);
                        Linear(slotHidden,
                               weight["dflash.candidate_selector.hidden_projection.weight"],
                               *GetEmptyData(), selectorHidden);
                        ToDataType(selectorHidden, DataType::FLOAT32);
                    });
            } else {
            Data fullLogits;
            Data replicatedHidden;
            if (draftDevices.size() == 1) {
                RunDFlashLmHead(device, lmHeadHidden, DFlashLmHead(), *GetEmptyData(), fullLogits, useShortlist);
                ToDataType(fullLogits, DataType::FLOAT32);
                fullLogits.Reshape({lmHeadRows, fullLogits.dims.back()});
            } else {
                AssertInFastLLM(
                    threadTpWeightsPrepared.load(std::memory_order_acquire) &&
                        threadTpPreparedDevices == draftDevices &&
                        DFlashLmHead().multiDeviceData &&
                        !threadTpLmHeadScheme.empty(),
                    "DFlash TP draft requires prepared target lm_head shards.\n");
                replicatedHidden.CopyFrom(lmHeadHidden);
                PrepareMultiCudaReplicatedData(
                    replicatedHidden, draftDevices, true);
            }

            // Independent of candidate top-k. On TP, use rank 0's head worker
            // stream: generic CUDA temporary arenas are shared per device, so
            // overlapping this projection with that rank's head on the scheduler
            // stream would race. Queue it before the worker join/top-k readback.
            bool selectorProjected = false;
            auto projectSelectorOnWorker = [&](Qwen3CudaDirectRunner &runner) {
                qwen3cuda::Qwen3CudaLinear(runner, slotHidden,
                    weight["dflash.candidate_selector.hidden_projection.weight"],
                    *GetEmptyData(), selectorHidden);
                qwen3cuda::Qwen3CudaToDataType(runner, selectorHidden, DataType::FLOAT32);
                selectorProjected = true; // rank 0 only; read after WorkerGroup joins.
            };
            if (draftDevices.size() == 1) {
                FastllmCudaSetDevice(device);
                Linear(slotHidden,
                       weight["dflash.candidate_selector.hidden_projection.weight"],
                       *GetEmptyData(), selectorHidden);
                ToDataType(selectorHidden, DataType::FLOAT32);
            }
            if (draftDevices.size() == 1) {
                bool usedCudaFastTopK = Qwen35TryCudaDFlashTopK(
                    fullLogits, candidateTopK, device, lmHeadRows,
                    1, slots, dflashSelectorTopK);
                if (!usedCudaFastTopK) {
                    Data allTopK;
                    TopK(fullLogits, allTopK, dflashSelectorTopK);
                    Split(allTopK, 0, 1, runtimeBlockSize, candidateTopK);
                }
            } else {
                // DFlash only consumes the global top-k logits.  Selecting the
                // local top-k on each vocab shard first is exact, avoids copying a
                // [slots, vocab] FP32 tensor over PCIe, and gives every producer
                // stream an explicit completion boundary before its temporaries
                // can be recycled by the scheduler thread.
                Data &lmHead = DFlashLmHead();
                Data &lmHeadBias =
                    GetThreadTensorParallelBias("lm_head.weight.tp_bias");
                auto tryCudaFastTopK = [&]() -> bool {
                    const int tpSize = (int)draftDevices.size();
                    std::vector<int> globalOffsets(tpSize, -1);
                    for (int rank = 0; rank < tpSize; rank++) {
                        int localDevice = draftDevices[rank];
                        auto schemeIt =
                            threadTpLmHeadScheme.find(localDevice);
                        auto weightIt =
                            lmHead.multiDeviceDatas.find(localDevice);
                        if (schemeIt == threadTpLmHeadScheme.end() ||
                            schemeIt->second.size() != 1 ||
                            weightIt == lmHead.multiDeviceDatas.end() ||
                            weightIt->second == nullptr ||
                            weightIt->second->dims.empty() ||
                            weightIt->second->dims[0] !=
                                schemeIt->second[0].second -
                                    schemeIt->second[0].first) {
                            return false;
                        }
                        globalOffsets[rank] = schemeIt->second[0].first;
                    }

                    std::vector<Data> localPacked(tpSize);
                    std::vector<Data> localScratch(tpSize);
                    std::vector<int> ready(tpSize, 0);
                    std::vector<std::exception_ptr> fastErrors(tpSize);
                    threadTpWorkerGroup.Run(draftDevices, [&](int rank) {
                        int localDevice = draftDevices[rank];
                        auto hiddenIt =
                            replicatedHidden.multiDeviceDatas.find(localDevice);
                        auto weightIt =
                            lmHead.multiDeviceDatas.find(localDevice);
                        auto biasIt =
                            lmHeadBias.multiDeviceDatas.find(localDevice);
                        AssertInFastLLM(
                            hiddenIt != replicatedHidden.multiDeviceDatas.end() &&
                                hiddenIt->second != nullptr &&
                                weightIt != lmHead.multiDeviceDatas.end() &&
                                weightIt->second != nullptr &&
                                biasIt != lmHeadBias.multiDeviceDatas.end() &&
                                biasIt->second != nullptr,
                            "DFlash fast top-k is missing local lm_head data.\n");
                        FastllmCudaSetDevice(localDevice);
                        Qwen3CudaDirectRunner &runner = Qwen35DFlashThreadLocalRunner(localDevice);
                        Data localLogits;
                        RunDFlashLmHead(localDevice, *hiddenIt->second, *weightIt->second,
                                      *biasIt->second, localLogits, useShortlist);

                        ::fastllm::Qwen3CudaPrepareLocalOutput(
                            localPacked[rank], localDevice);
                        localPacked[rank].dataType = DataType::INT32;
                        localPacked[rank].UpdateUnitSize();
                        localPacked[rank].Resize(
                            {2 * lmHeadRows * dflashSelectorTopK});
                        localPacked[rank].Allocate(false);

                        size_t scratchBytes =
                            FastllmCudaDFlashTopKScratchBytes(lmHeadRows);
                        ::fastllm::Qwen3CudaPrepareLocalOutput(
                            localScratch[rank], localDevice);
                        localScratch[rank].dataType = DataType::INT8;
                        localScratch[rank].UpdateUnitSize();
                        localScratch[rank].Resize({(int)scratchBytes});
                        localScratch[rank].Allocate(false);

                        bool selected = Qwen35DFlashShardTopK(
                            runner, localLogits, localPacked[rank], localScratch[rank],
                            dflashSelectorTopK, globalOffsets[rank]);
                        if (rank == 0) projectSelectorOnWorker(runner);
                        FastllmCudaSyncCurrentThreadStream();
                        ready[rank] = selected ? 1 : 0;
                    }, fastErrors);
                    for (auto &error : fastErrors) {
                        if (error) {
                            std::rethrow_exception(error);
                        }
                    }
                    for (int rank = 0; rank < tpSize; rank++) {
                        if (ready[rank] == 0) {
                            return false;
                        }
                    }

                    const size_t packedBytes =
                        (size_t)2 * lmHeadRows * dflashSelectorTopK *
                        sizeof(int);
                    FastllmCudaSetDevice(device);
                    Data gathered;
                    ::fastllm::Qwen3CudaPrepareLocalOutput(gathered, device);
                    gathered.dataType = DataType::INT32;
                    gathered.UpdateUnitSize();
                    gathered.Resize(
                        {tpSize, 2 * lmHeadRows * dflashSelectorTopK});
                    gathered.Allocate(false);

                    std::vector<int> copied(tpSize, 0);
                    for (int rank = 0; rank < tpSize; rank++) {
                        copied[rank] = FastllmCudaMemcpyPeerAsyncCurrentThread(
                            device,
                            (uint8_t*)gathered.cudaData +
                                (size_t)rank * packedBytes,
                            draftDevices[rank], localPacked[rank].cudaData,
                            packedBytes) ? 1 : 0;
                    }
                    bool needCopyFallback = false;
                    for (int rank = 0; rank < tpSize; rank++) {
                        needCopyFallback =
                            needCopyFallback || copied[rank] == 0;
                    }
                    if (needCopyFallback) {
                        FastllmCudaSyncCurrentThreadStream();
                        for (int rank = 0; rank < tpSize; rank++) {
                            if (copied[rank] == 0) {
                                FastllmCudaMemcpyBetweenDevices(
                                    device,
                                    (uint8_t*)gathered.cudaData +
                                        (size_t)rank * packedBytes,
                                    draftDevices[rank],
                                    localPacked[rank].cudaData,
                                    packedBytes);
                            }
                        }
                        FastllmCudaSetDevice(device);
                    }

                    ::fastllm::Qwen3CudaPrepareLocalOutput(
                        candidateTopK, device);
                    candidateTopK.dataType = DataType::FLOAT32;
                    candidateTopK.UpdateUnitSize();
                    candidateTopK.Resize(
                        {slots, dflashSelectorTopK * 2});
                    candidateTopK.Allocate(false);
                    if (!FastllmCudaDFlashMergeTopK(
                            gathered, candidateTopK, tpSize, lmHeadRows,
                            1, slots, dflashSelectorTopK)) {
                        FastllmCudaSyncCurrentThreadStream();
                        return false;
                    }
                    FastllmCudaSyncCurrentThreadStream();
                    candidateTopK.ToDevice(DataDevice::CPU);
                    return candidateTopK.cpuData != nullptr;
                };

                bool usedCudaFastTopK = tryCudaFastTopK();
                if (!usedCudaFastTopK) {
                std::vector<Data> localTopKs(draftDevices.size());
                std::vector<std::vector<float> > hostTopKs(
                    draftDevices.size(),
                    std::vector<float>((size_t)lmHeadRows *
                                       dflashSelectorTopK * 2));
                std::vector<std::exception_ptr> errors(draftDevices.size());
                threadTpWorkerGroup.Run(draftDevices, [&](int rank) {
                    int localDevice = draftDevices[rank];
                    auto hiddenIt = replicatedHidden.multiDeviceDatas.find(localDevice);
                    auto weightIt = lmHead.multiDeviceDatas.find(localDevice);
                    auto biasIt = lmHeadBias.multiDeviceDatas.find(localDevice);
                    AssertInFastLLM(
                        hiddenIt != replicatedHidden.multiDeviceDatas.end() &&
                            hiddenIt->second != nullptr &&
                            weightIt != lmHead.multiDeviceDatas.end() &&
                            weightIt->second != nullptr &&
                            biasIt != lmHeadBias.multiDeviceDatas.end() &&
                            biasIt->second != nullptr,
                        "DFlash TP draft is missing local lm_head data.\n");
                    FastllmCudaSetDevice(localDevice);
                    Qwen3CudaDirectRunner &runner = Qwen35DFlashThreadLocalRunner(localDevice);
                    Data localLogits;
                    RunDFlashLmHead(localDevice, *hiddenIt->second, *weightIt->second,
                                      *biasIt->second, localLogits, useShortlist);
                    qwen3cuda::Qwen3CudaToDataType(
                        runner, localLogits, DataType::FLOAT32);
                    qwen3cuda::Qwen3CudaTopK(
                        runner, localLogits, localTopKs[rank],
                        dflashSelectorTopK);
                    if (rank == 0 && !selectorProjected)
                        projectSelectorOnWorker(runner);
                    FastllmCudaSyncCurrentThreadStream();
                    FastllmCudaCopyFromDeviceToHost(
                        hostTopKs[rank].data(), localTopKs[rank].cudaData,
                        hostTopKs[rank].size() * sizeof(float));
                }, errors);
                for (auto &error : errors) {
                    if (error) {
                        std::rethrow_exception(error);
                    }
                }

                auto localToGlobal = [&](int rank, int localId) {
                    int localOffset = 0;
                    auto schemeIt = threadTpLmHeadScheme.find(draftDevices[rank]);
                    AssertInFastLLM(
                        schemeIt != threadTpLmHeadScheme.end(),
                        "DFlash TP draft is missing the lm_head split scheme.\n");
                    for (auto &range : schemeIt->second) {
                        int length = range.second - range.first;
                        if (localId >= localOffset &&
                            localId < localOffset + length) {
                            return range.first + localId - localOffset;
                        }
                        localOffset += length;
                    }
                    AssertInFastLLM(false,
                                    "DFlash local top-k id is out of range.\n");
                    return -1;
                };
                std::vector<float> mergedTopK(
                    (size_t)slots * dflashSelectorTopK * 2);
                for (int row = 0; row < slots; row++) {
                    std::vector<std::pair<float, int> > candidates;
                    candidates.reserve(draftDevices.size() *
                                       dflashSelectorTopK);
                    for (int rank = 0; rank < (int)draftDevices.size(); rank++) {
                        for (int candidate = 0;
                             candidate < dflashSelectorTopK; candidate++) {
                            size_t offset =
                                ((size_t)(row + 1) * dflashSelectorTopK +
                                 candidate) * 2;
                            int localId =
                                (int)(hostTopKs[rank][offset] + 1.0e-3f);
                            candidates.push_back({
                                hostTopKs[rank][offset + 1],
                                localToGlobal(rank, localId)});
                        }
                    }
                    std::sort(candidates.begin(), candidates.end(),
                              [](const auto &left, const auto &right) {
                                  return left.first != right.first ?
                                      left.first > right.first :
                                      left.second < right.second;
                              });
                    for (int candidate = 0;
                         candidate < dflashSelectorTopK; candidate++) {
                        size_t offset =
                            ((size_t)row * dflashSelectorTopK + candidate) * 2;
                        mergedTopK[offset] =
                            (float)candidates[candidate].second;
                        mergedTopK[offset + 1] = candidates[candidate].first;
                    }
                }
                candidateTopK.CopyFrom(Data(
                    DataType::FLOAT32,
                    {slots, dflashSelectorTopK * 2}, mergedTopK));
                }
            }
            } // !useTp2HostHead
            if (deviceSelection) {
                FastllmCudaDFlashSelect((const float *)candidateTopK.cudaData, (const float *)selectorHidden.cudaData,
                    compute->selectorBooks, (uint8_t *)compute->selectorBooks + compute->bookBytes, deviceSelection,
                    (float *)compute->transitionScores.cudaData, slots, dflashSelectorTopK, dflashSelectorRank);
            }
        };
        if (full) {
            auto &graph = selectOnDevice ? compute->selectedProposal : compute->proposal;
            graph.Run(runDraft, true);
            bool &loggedFlag = selectOnDevice ? compute->loggedSelected : compute->logged;
            if (graph.exec && !loggedFlag) {
                printf("[DFlash] full GPU proposal graph ready: device=%d layers=%d rows=%d selector=%s.\n",
                       device, dflashLayers, blockSize, selectOnDevice ? "cuda" : "cpu");
                loggedFlag = true;
            }
            if (selectOnDevice) {
                auto &out = *context.deviceProposal;
                if (out.hostTokens && out.hostIds && out.hostProbs) {
                    FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                        out.hostTokens, out.tokens.cudaData, size_t(slots) * sizeof(int));
                    FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                        out.hostIds, out.ids.cudaData, size_t(slots) * dflashSelectorTopK * sizeof(int));
                    FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                        out.hostProbs, out.probs.cudaData, size_t(slots) * dflashSelectorTopK * sizeof(float));
                }
                FastllmCudaEventRecordCurrentThread(out.ready);
                out.pending = true;
                if (!allowDeviceProposal || greedy) {
                    std::vector<int> tokens;
                    MaterializeDFlashDeviceProposal(context, tokens);
                    return tokens;
                }
                return {}; // The scheduler owns the anchor. The request owns the remaining rows on GPU.
            }
            std::vector<float> candidates(size_t(slots) * dflashSelectorTopK * 2);
            std::vector<float> selector(size_t(slots) * dflashSelectorRank);
            FastllmCudaCopyFromDeviceToHost(candidates.data(), candidateTopK.cudaData, candidates.size() * sizeof(float));
            FastllmCudaCopyFromDeviceToHost(selector.data(), selectorHidden.cudaData, selector.size() * sizeof(float));
            return SelectDFlashDraftTokens(candidates.data(), selector.data(), anchorToken, generationConfig, context);
        }
        runDraft();
        if (devices.size() <= 1) candidateTopK.ToDevice(DataDevice::CPU);
        if (useShortlist) MapDFlashShortlistCandidates(candidateTopK);
        selectorHidden.ToDevice(DataDevice::CPU);
        AssertInFastLLM(
            candidateTopK.Count(0) ==
                    (uint64_t)slots * dflashSelectorTopK * 2 &&
            selectorHidden.Count(0) ==
                    (uint64_t)slots * dflashSelectorRank,
            "DFlash selector tensor shape mismatch.\n");
        return SelectDFlashDraftTokens(
            (const float*)candidateTopK.cpuData,
            (const float*)selectorHidden.cpuData,
            anchorToken, generationConfig, context);
    }

    namespace {
        struct Qwen35DFlashAsyncBatchBuf {
            void *pinned = nullptr;
            size_t cap = 0;
            int dev = -1;
            void *stream = nullptr;
            void *startEv = nullptr;
            void *ev = nullptr;
            void *kvPinned[2] = {nullptr, nullptr};
            size_t kvCap = 0;
            int kvSlot = 0;
            std::vector<std::weak_ptr<Qwen35DFlashDeviceProposal>> activeConsumers;

            void RetainConsumers() {
                for (auto &entry : activeConsumers) {
                    if (auto proposal = entry.lock()) proposal->RetainBatchResult();
                }
                activeConsumers.clear();
            }
            ~Qwen35DFlashAsyncBatchBuf() {
                if (dev >= 0) FastllmCudaSetDevice(dev);
                RetainConsumers();
                if (ev) FastllmCudaEventDestroy(ev);
                if (startEv) FastllmCudaEventDestroy(startEv);
                if (stream) FastllmCudaStreamDestroy(stream);
                if (pinned) FastllmCudaHostFree(pinned);
                if (kvPinned[0]) FastllmCudaHostFree(kvPinned[0]);
                if (kvPinned[1]) FastllmCudaHostFree(kvPinned[1]);
            }
        };
        Qwen35DFlashAsyncBatchBuf &GetThreadLocalDFlashAsyncBatchBuf() {
            static thread_local Qwen35DFlashAsyncBatchBuf abuf;
            return abuf;
        }
    }

    DFlashDeviceProposalView DraftWeights::GetDFlashDeviceProposalView(const DFlashContext &context) const {
        DFlashDeviceProposalView v{};
        if (auto *p = context.deviceProposal.get()) {
            if (p->extPending) {
                v.tokensCuda = p->extTokensCuda;
                v.hostTokens = p->extHostTokens;
                v.hostIds = p->extHostIds;
                v.hostProbs = p->extHostProbs;
                v.readyEvent = p->extReady;
                v.slots = p->extSlots;
                v.topK = p->extTopK;
                v.pending = true;
            } else {
                v.tokensCuda = p->tokens.cudaData;
                v.hostTokens = p->hostTokens;
                v.hostIds = p->hostIds;
                v.hostProbs = p->hostProbs;
                v.readyEvent = p->ready;
                v.slots = p->slots;
                v.topK = p->topK;
                v.pending = p->pending;
            }
        }
        return v;
    }

    void DraftWeights::ClearDFlashDeviceProposalPending(DFlashContext &context) const {
        if (context.deviceProposal) {
            context.deviceProposal->pending = false;
            context.deviceProposal->extPending = false;
        }
    }

    void DraftWeights::MaterializeDFlashDeviceProposal(DFlashContext &context, std::vector<int> &outTokens) const {
        auto *p = context.deviceProposal.get();
        if (!p || (!p->pending && !p->extPending)) return;
        if (p->extPending) {
            if (p->extReady) FastllmCudaEventSynchronize(p->extReady);
            const size_t candCount = size_t(p->extSlots) * p->extTopK;
            outTokens.resize(p->extSlots);
            context.proposalTokens.resize(p->extSlots);
            context.proposalCandidateIds.resize(candCount);
            context.proposalCandidateProbs.resize(candCount);
            std::memcpy(outTokens.data(), p->extHostTokens, size_t(p->extSlots) * sizeof(int));
            std::memcpy(context.proposalTokens.data(), p->extHostTokens, size_t(p->extSlots) * sizeof(int));
            std::memcpy(context.proposalCandidateIds.data(), p->extHostIds, candCount * sizeof(int));
            std::memcpy(context.proposalCandidateProbs.data(), p->extHostProbs, candCount * sizeof(float));
            p->extPending = false;
            return;
        }
        if (p->ready) FastllmCudaEventSynchronize(p->ready);
        const size_t candCount = size_t(p->slots) * p->topK;
        outTokens.resize(p->slots);
        context.proposalTokens.resize(p->slots);
        context.proposalCandidateIds.resize(candCount);
        context.proposalCandidateProbs.resize(candCount);
        if (p->hostTokens && p->hostIds && p->hostProbs) {
            std::memcpy(outTokens.data(), p->hostTokens, size_t(p->slots) * sizeof(int));
            std::memcpy(context.proposalTokens.data(), p->hostTokens, size_t(p->slots) * sizeof(int));
            std::memcpy(context.proposalCandidateIds.data(), p->hostIds, candCount * sizeof(int));
            std::memcpy(context.proposalCandidateProbs.data(), p->hostProbs, candCount * sizeof(float));
        } else {
            FastllmCudaCopyFromDeviceToHost(outTokens.data(), p->tokens.cudaData, size_t(p->slots) * sizeof(int));
            context.proposalTokens = outTokens;
            FastllmCudaCopyFromDeviceToHost(context.proposalCandidateIds.data(), p->ids.cudaData, candCount * sizeof(int));
            FastllmCudaCopyFromDeviceToHost(context.proposalCandidateProbs.data(), p->probs.cudaData, candCount * sizeof(float));
        }
        p->pending = false;
    }

    void DraftWeights::SetDFlashBatchPendingProposals(const DFlashDraftBatchAsync &state) const {
        if (!state.active || !state.resultsCuda || !state.pinnedHost || !state.doneEvent) return;
        const int batch = state.batch;
        const int slots = state.slots;
        const int topK = state.topK;
        const size_t tokenCount = size_t(batch) * slots;
        const size_t candidatesPerRequest = size_t(slots) * topK;
        const size_t candidateCount = size_t(batch) * candidatesPerRequest;
        const auto *devTokensBase = static_cast<const int32_t *>(state.resultsCuda);
        const int *hostBase = state.pinnedHost;
        auto &abuf = GetThreadLocalDFlashAsyncBatchBuf();
        abuf.activeConsumers.clear();
        abuf.activeConsumers.reserve(batch);
        for (int b = 0; b < batch; ++b) {
            auto *ctx = state.contexts[b];
            if (!ctx) continue;
            if (!ctx->deviceProposal) {
                ctx->deviceProposal = std::make_shared<Qwen35DFlashDeviceProposal>();
            }
            auto &p = *ctx->deviceProposal;
            p.pending = false;
            p.extTokensCuda = devTokensBase + size_t(b) * slots;
            p.extHostTokens = hostBase + size_t(b) * slots;
            const size_t offset = tokenCount + size_t(b) * candidatesPerRequest;
            p.extHostIds = hostBase + offset;
            p.extHostProbs = reinterpret_cast<const float *>(hostBase + offset + candidateCount);
            p.extReady = state.doneEvent;
            p.extSlots = slots;
            p.extTopK = topK;
            p.extPending = true;
            abuf.activeConsumers.emplace_back(ctx->deviceProposal);
        }
    }

    std::vector<std::vector<int> > DraftWeights::FinishDFlashDraftBatchAsync(DFlashDraftBatchAsync &state) {
        AssertInFastLLM(state.active && state.pinnedHost && state.doneEvent,
                        "DFlash async draft batch is not active.");
        FastllmCudaSetDevice(state.device);
        FastllmCudaEventSynchronize(state.doneEvent);
        const int batch = state.batch;
        const int slots = state.slots;
        const int topK = state.topK;
        const size_t tokenCount = size_t(batch) * slots;
        const size_t candidatesPerRequest = size_t(slots) * topK;
        const size_t candidateCount = size_t(batch) * candidatesPerRequest;
        const int *result = state.pinnedHost;
        std::vector<std::vector<int>> drafts(batch);
        for (int b = 0; b < batch; ++b) {
            auto &ctx = *state.contexts[b];
            drafts[b].assign(result + b * slots, result + (b + 1) * slots);
            ctx.proposalTokens = drafts[b];
            const size_t offset = tokenCount + b * candidatesPerRequest;
            ctx.proposalCandidateIds.assign(result + offset, result + offset + candidatesPerRequest);
            ctx.proposalCandidateProbs.resize(candidatesPerRequest);
            memcpy(ctx.proposalCandidateProbs.data(), result + offset + candidateCount,
                   candidatesPerRequest * sizeof(float));
        }
        state.active = false;
        state.contexts.clear();
        return drafts;
    }

    std::vector<std::vector<int> > DraftWeights::RunDFlashDraftBatch(
            int device, const std::vector<int> &devices,
            const std::vector<int> &anchorTokens,
            const std::vector<const GenerationConfig*> &generationConfigs,
            const std::vector<DFlashContext*> &contexts,
            DFlashDraftBatchAsync *asyncOut) {
        const int batch = (int)contexts.size();
        AssertInFastLLM(
            batch > 0 && (int)anchorTokens.size() == batch &&
                (int)generationConfigs.size() == batch,
            "DFlash batched draft input size mismatch.\n");
        // A terminal request can still emit target tokens after its last complete
        // draft block. Keep the other batch lanes eligible and preserve their order.
        if (std::any_of(contexts.begin(), contexts.end(), [&](const DFlashContext *ctx) {
                return ctx && !Qwen35DFlashDraftFitsContext(max_positions, dflashCheckpointBlockSize, ctx->committedTokens);
            })) {
            std::vector<int> lanes, activeAnchors;
            std::vector<const GenerationConfig*> activeConfigs;
            std::vector<DFlashContext*> activeContexts;
            std::vector<std::vector<int>> proposals(batch);
            for (int b = 0; b < batch; ++b) {
                auto *ctx = contexts[b];
                AssertInFastLLM(ctx && generationConfigs[b], "DFlash batch has a missing request.");
                if (!Qwen35DFlashDraftFitsContext(max_positions, dflashCheckpointBlockSize, ctx->committedTokens)) {
                    ctx->proposalTokens.clear();
                    ctx->proposalCandidateIds.clear();
                    ctx->proposalCandidateProbs.clear();
                    ClearDFlashDeviceProposalPending(*ctx);
                    continue;
                }
                lanes.push_back(b);
                activeAnchors.push_back(anchorTokens[b]);
                activeConfigs.push_back(generationConfigs[b]);
                activeContexts.push_back(ctx);
            }
            if (!lanes.empty()) {
                auto active = RunDFlashDraftBatch(device, devices, activeAnchors, activeConfigs, activeContexts);
                for (size_t i = 0; i < lanes.size(); ++i) proposals[lanes[i]] = std::move(active[i]);
            }
            return proposals;
        }
        const auto embedItEarly = weight.weight.find(language_prefix + "embed_tokens.weight");
        const bool peerCudaEmbedEarly = embedItEarly != weight.weight.end() &&
            embedItEarly->second.dataDevice == DataDevice::CUDA &&
            embedItEarly->second.cudaData != nullptr &&
            !embedItEarly->second.dataDeviceIds.empty() &&
            embedItEarly->second.dataDeviceIds[0] != device;
        if (batch == 1 && !dflashTpPeerHeadActive &&
            ((!peerCudaEmbedEarly && devices.size() <= 1 && (asyncOut == nullptr)) ||
             !generationConfigs[0] ||
             generationConfigs[0]->IsSimpleGreedy() || !Qwen35CudaGraphEnabled())) {
            AssertInFastLLM(contexts[0] != nullptr &&
                                generationConfigs[0] != nullptr,
                            "DFlash single draft input is null.\n");
            return {RunDFlashDraft(device, devices, anchorTokens[0],
                                   *generationConfigs[0], *contexts[0])};
        }

        if (!(dflashWeightsPrepared && dflashWeightsPreparedDevice == device && dflashTpBackboneDecisionMade)) {
            PrepareDFlashWeightsForDevice(device);
        }
        const bool useShortlist = !dflashDraftTokenIds.empty() &&
            std::all_of(generationConfigs.begin(), generationConfigs.end(),
                [](const GenerationConfig *config) { return config && config->IsSimpleGreedy(); });
        AssertInFastLLM(HasDFlashWeights(),
                        "DFlash draft weights are incomplete.\n");
        const int runtimeBlockSize = dflashRuntimeBlockSize;
        const int blockSize = dflashCheckpointBlockSize;
        const int slots = runtimeBlockSize - 1;
        const int totalTokens = batch * blockSize;
        const int cacheAllocationUnit = Qwen35DFlashCacheAllocationUnit(
            dflashSlidingWindow, blockSize);
        int stackCachedTokens[16], stackCacheStarts[16];
        std::vector<int> heapCachedTokens, heapCacheStarts;
        int *cachedTokens = stackCachedTokens, *cacheStarts = stackCacheStarts;
        if (batch > 16) {
            heapCachedTokens.resize(batch); heapCacheStarts.resize(batch);
            cachedTokens = heapCachedTokens.data(); cacheStarts = heapCacheStarts.data();
        }
        for (int b = 0; b < batch; ++b) {
            AssertInFastLLM(
                contexts[b] != nullptr && generationConfigs[b] != nullptr &&
                    (int)contexts[b]->draftKeyValues.size() == dflashLayers &&
                    Qwen35DFlashDraftFitsContext(
                        max_positions, dflashCheckpointBlockSize,
                        contexts[b]->committedTokens),
                "DFlash batched draft context is incomplete.\n");
            cachedTokens[b] =
                contexts[b]->draftKeyValues[0].first.dims.size() == 3 ?
                    contexts[b]->draftKeyValues[0].first.dims[1] : 0;
            cacheStarts[b] = contexts[b]->committedTokens - cachedTokens[b];
        }

        FastllmCudaSetDevice(device);
        if (!(dflashRopeInvFreq.dataDevice == DataDevice::CUDA &&
              dflashRopeInvFreq.dataDeviceIds.size() == 1 && dflashRopeInvFreq.dataDeviceIds[0] == device &&
              dflashRopeInvFreq.dims.size() == 1 && dflashRopeInvFreq.dims[0] == dflashHeadDim / 2 &&
              dflashRopeInvFreqTheta == dflashRopeTheta)) {
            PrepareDFlashRotary(device);
        }

        static thread_local std::vector<float> tokenValues, positionValues;
        tokenValues.assign(totalTokens, (float)dflashMaskTokenId);
        positionValues.resize(totalTokens);
        for (int b = 0; b < batch; ++b) {
            const int offset = b * blockSize;
            tokenValues[offset] = (float)anchorTokens[b];
            for (int token = 0; token < blockSize; ++token) {
                positionValues[offset + token] =
                    (float)(contexts[b]->committedTokens + token);
            }
        }

        Data &embedWeight = weight[language_prefix + "embed_tokens.weight"];
        Data *draftEmbedWeight = &embedWeight;
        if (embedWeight.multiDeviceData) {
            auto embedIt = embedWeight.multiDeviceDatas.find(device);
            if (embedIt != embedWeight.multiDeviceDatas.end() &&
                embedIt->second != nullptr) {
                draftEmbedWeight = embedIt->second;
            }
        }
        const bool useCudaEmbedding =
            (GetCudaEmbedding() || draftEmbedWeight->IsMappedCudaEmbedding()) && !GetLowMemMode() &&
            draftEmbedWeight->dataDevice == DataDevice::CUDA &&
            draftEmbedWeight->cudaData != nullptr &&
            !draftEmbedWeight->dataDeviceIds.empty() &&
            draftEmbedWeight->dataDeviceIds[0] == device;
        Qwen35DFlashComputeWorkspace *graph = nullptr;
        Qwen35DFlashComputeWorkspace *books = nullptr;
        const bool sampled = std::all_of(generationConfigs.begin(), generationConfigs.end(),
            [](const GenerationConfig *cfg) { return !cfg->IsSimpleGreedy(); });
        const bool useImplicitAttention = Qwen35EnvDefaultEnabled("FASTLLM_CUDA_DFLASH_IMPLICIT_ATTENTION");
        const bool peerDraftHead = !useShortlist && dflashPeerHeadCache && dflashPeerHeadCache->rootDevice == device;
        const bool graphTp = devices.size() > 1 &&
            ((threadTpWeightsPrepared.load(std::memory_order_acquire) &&
              threadTpPreparedDevices == devices && !threadTpLmHeadScheme.empty()) ||
             (peerDraftHead && dflashTpPairedMlpPrepared && dflashTpPreparedDevices == devices)) &&
            (!dflashTpBackbonePrepared || dflashTpPairedMlpPrepared) && FastllmCudaPeerAccessInit(devices);
        const bool nativeHostType = embedWeight.dataType == FLOAT16 || embedWeight.dataType == BFLOAT16 ||
            embedWeight.dataType == FLOAT32;
        const bool peerCudaEmbedding = !useCudaEmbedding &&
            draftEmbedWeight->dataDevice == DataDevice::CUDA &&
            draftEmbedWeight->cudaData != nullptr &&
            !draftEmbedWeight->dataDeviceIds.empty() &&
            draftEmbedWeight->dataDeviceIds[0] != device && nativeHostType;
        const bool hostLookup = peerCudaEmbedding ||
            (embedWeight.lockInCPU && embedWeight.dataDevice == CPU && embedWeight.cpuData && nativeHostType);
        if ((devices.size() <= 1 || graphTp) && dflashHeadDim == 128 && (useCudaEmbedding || hostLookup) && !useShortlist && sampled &&
            Qwen35EnvDefaultEnabled("FASTLLM_CUDA_GRAPH") && useImplicitAttention &&
            FastllmCudaDFlashGraphAttentionSupported(dflashHeads, dflashKvHeads, blockSize, dflashSlidingWindow)) {
            auto &workspace = GetQwen35CudaGraphWorkspace(this, device);
            auto &sharedBooks = workspace.dflashBatchBooks;
            Qwen35DFlashComputeWorkspace::PrepareSharedSelectorBooks(sharedBooks, device,
                weight["dflash.candidate_selector.predecessor_codebook"],
                weight["dflash.candidate_selector.successor_codebook"], DFlashLmHead().dims[0],
                dflashSelectorRank, dflashSelectorTopK);
            if (sharedBooks->selectorBooks) {
                books = sharedBooks.get();
                auto &state = workspace.dflashBatches[{batch, runtimeBlockSize}];
                if (!state) {
                    state = std::make_shared<Qwen35DFlashComputeWorkspace>();
                    state->device = device;
                    state->PrepareTransitionScores(batch, slots, dflashSelectorTopK);
                    state->proposal.reserveBatchedScratch = true;
                    state->PrepareRanks(devices);
                }
                graph = state.get();
            }
        }
        std::optional<Qwen35ScopedGenericExecutor> scopedExecutor;
        if (!(graph && graph->proposal.exec != nullptr)) {
            scopedExecutor.emplace("cuda:" + std::to_string(device));
        }
        const size_t candidateCount = size_t(batch) * slots * dflashSelectorTopK;
        const size_t tokenCount = size_t(batch) * slots;
        const size_t viewsBytes = size_t(batch) * dflashLayers * sizeof(FastllmDFlashKvView);
        const size_t selectionOffset = viewsBytes + 2 * totalTokens * sizeof(float);
        Data hostRows;
        size_t embeddingOffset = 0;
        Qwen35DFlashBatchReadback *batchPacket = nullptr;
        void *directAsyncKvSrc = nullptr;
        size_t directAsyncKvBytes = 0;
        if (graph) {
            // The packet owns both the GPU proposal and its CPU snapshot. If a
            // request was postponed, a new draft uses separate eager storage.
            Data &results = batchPacket ? batchPacket->results : graph->batchResults;
            const size_t verifyCount = batchPacket ? size_t(batch) * (slots + 1) : 0;
            const int resultsWords = int(tokenCount + 2 * candidateCount + verifyCount);
            if (!(results.dataDevice == DataDevice::CUDA && results.cudaData && !results.multiDeviceData &&
                  results.dataType == INT32 && results.dims.size() == 1 && results.dims[0] == resultsWords &&
                  results.dataDeviceIds.size() == 1 && results.dataDeviceIds[0] == device)) {
                graph->PrepareTensor(results, device, INT32, {resultsWords});
            }
            if (batchPacket) {
                auto &verify = batchPacket->verifyIds;
                verify.FakeFrom(results, batchPacket->WordCount() * sizeof(int));
                verify.dataType = FLOAT32;
                verify.UpdateUnitSize();
                verify.Resize({1, batch * (slots + 1)});
                batchPacket->anchors = anchorTokens;
            }
            static thread_local std::vector<uint8_t> packet;
            size_t packetBytes = selectionOffset + batch * sizeof(FastllmDFlashSelection);
            packet.resize(packetBytes);
            if (!useCudaEmbedding) {
                // Copy just this round's rows in the existing input upload.
                // Replay reads them at a fixed offset, including new anchor IDs.
                Data hostInputIds(DataType::FLOAT32, std::vector<int>{1, totalTokens}, tokenValues);
                if (peerCudaEmbedding) {
                    Qwen35ReadPeerDraftEmbedding(hostInputIds, *draftEmbedWeight, hostRows);
                } else {
                    Qwen35CpuEmbeddingDirect(hostInputIds, embedWeight, hostRows, embedWeight.dataType);
                }
                embeddingOffset = (packet.size() + 15) & ~size_t(15);
                packetBytes = embeddingOffset + hostRows.GetBytes();
                packet.resize(packetBytes);
                memcpy(packet.data() + embeddingOffset, hostRows.cpuData, hostRows.GetBytes());
            }
            const int lmHeadVocab = DFlashLmHead().dims[0];
            for (int b = 0; b < batch; ++b) {
                for (int l = 0; l < dflashLayers; ++l) {
                    auto &kv = contexts[b]->draftKeyValues[l];
                    for (Data *c : {&kv.first, &kv.second}) {
                        AssertInFastLLM(c->dims.size() == 3 && c->dims[0] == dflashKvHeads &&
                            c->dims[1] == cachedTokens[b] && c->dims[2] == dflashHeadDim &&
                            c->dataType == FLOAT16 && c->dataDeviceIds.size() == 1 &&
                            c->dataDeviceIds.front() == device,
                            "Invalid DFlash batch cache layout.");
                        if (c->expansionDims.size() < 2 || c->dims[1] + blockSize > c->expansionDims[1]) {
                            const Data append(FLOAT16, {dflashKvHeads, blockSize, dflashHeadDim});
                            Qwen35EnsureDraftSequenceCacheCapacity(*c, append, cacheAllocationUnit);
                        }
                    }
                    FastllmDFlashKvView view{kv.first.cudaData, kv.second.cudaData,
                        int(kv.first.strides[0]), int(kv.second.strides[0]), cachedTokens[b]};
                    memcpy(packet.data() + (size_t(l) * batch + b) * sizeof(view), &view, sizeof(view));
                }
                int *dst = static_cast<int *>(results.cudaData);
                FastllmDFlashSelection sel{};
                if (batchPacket) sel.verifyIds = static_cast<float *>(batchPacket->verifyIds.cudaData) + b * (slots + 1);
                sel.anchor = anchorTokens[b];
                sel.vocab = lmHeadVocab;
                sel.temperature = std::max(1.e-5f, generationConfigs[b]->temperature);
                sel.tokens = dst + b * slots;
                sel.candidateIds = dst + tokenCount + size_t(b)*slots*dflashSelectorTopK;
                sel.probabilities = reinterpret_cast<float *>(sel.candidateIds + candidateCount);
                for (int j = 0; j < slots; ++j) sel.uniforms[j] = Qwen35DFlashSelectorUniform();
                memcpy(packet.data()+selectionOffset+b*sizeof(sel), &sel, sizeof(sel));
            }
            memcpy(packet.data()+viewsBytes,tokenValues.data(),totalTokens*sizeof(float));
            memcpy(packet.data()+viewsBytes+totalTokens*sizeof(float),positionValues.data(),totalTokens*sizeof(float));
            if (!(graph->kvViews.dataDevice == DataDevice::CUDA && graph->kvViews.cudaData && !graph->kvViews.multiDeviceData &&
                  graph->kvViews.dataType == INT8 && graph->kvViews.dims.size() == 1 &&
                  graph->kvViews.dims[0] == int(packetBytes) &&
                  graph->kvViews.dataDeviceIds.size() == 1 && graph->kvViews.dataDeviceIds[0] == device)) {
                graph->PrepareTensor(graph->kvViews, device, INT8, {int(packetBytes)});
            }
            auto &abufCheck = GetThreadLocalDFlashAsyncBatchBuf();
            if (asyncOut != nullptr && !batchPacket && graph->proposal.exec != nullptr &&
                abufCheck.dev == device && abufCheck.stream && abufCheck.startEv && abufCheck.ev && abufCheck.pinned) {
                if (abufCheck.kvCap < packetBytes) {
                    if (abufCheck.kvPinned[0]) FastllmCudaHostFree(abufCheck.kvPinned[0]);
                    if (abufCheck.kvPinned[1]) FastllmCudaHostFree(abufCheck.kvPinned[1]);
                    const size_t allocBytes = std::max<size_t>(packetBytes, 4096);
                    abufCheck.kvPinned[0] = FastllmCudaHostMalloc(allocBytes);
                    abufCheck.kvPinned[1] = FastllmCudaHostMalloc(allocBytes);
                    abufCheck.kvCap = (abufCheck.kvPinned[0] && abufCheck.kvPinned[1]) ? allocBytes : 0;
                }
                if (abufCheck.kvCap >= packetBytes) {
                    abufCheck.kvSlot ^= 1;
                    directAsyncKvSrc = abufCheck.kvPinned[abufCheck.kvSlot];
                    directAsyncKvBytes = packetBytes;
                    memcpy(directAsyncKvSrc, packet.data(), packetBytes);
                }
            }
            if (!directAsyncKvSrc) {
                if (abufCheck.dev == device && abufCheck.ev) {
                    FastllmCudaCurrentThreadStreamWaitEvent(abufCheck.ev);
                }
                FastllmCudaCopyMtpHostInput(graph->kvViews.cudaData, packet.data(), packetBytes);
            }
            if (!graph->tokenIds.isFake) {
                graph->tokenIds.FakeFrom(graph->kvViews,viewsBytes);
                graph->positions.FakeFrom(graph->kvViews,viewsBytes+totalTokens*sizeof(float));
                for (Data *view : {&graph->tokenIds, &graph->positions}) {
                    view->dataType=FLOAT32; view->UpdateUnitSize(); view->Resize({1,totalTokens});
                }
            }
        }
        std::optional<Data> eagerInputIds, eagerPositions;
        if (!graph) {
            eagerInputIds.emplace(DataType::FLOAT32, std::vector<int>{1, totalTokens}, tokenValues);
            eagerPositions.emplace(DataType::FLOAT32, std::vector<int>{1, totalTokens}, positionValues);
        }
        const std::string draftQuantMode = Qwen35DraftQuantMode();
        const bool sm70DraftPackEligible = graph && !books->preparedLinears &&
            !GetLowMemMode() &&
            (FastllmCudaRuntimeArch() == 70 || (devices.size() == 1 && FastllmCudaRuntimeArch() == 120)) &&
            ((devices.size() == 1 && totalTokens <= 32) ||
             (graphTp && devices.size() >= 2 && totalTokens <= 8));
        // Only the historical TP4 path (devices.size() > 2 && quantMode == "nvfp4") may
        // quantize FP16 draft weights to E4M3. TP1, TP2, and explicit DRAFT_QUANT=off keep
        // native FP16 weights exact (served via FastllmCudaDFlashProjectDenseFp16Sm70) while
        // still losslessly repacking any already-native FP8_E4M3 weights from the loader.
        const bool allowLossyFp16TrunkPack =
            graphTp && devices.size() > 2 && totalTokens <= 8 && draftQuantMode == "nvfp4";
        if (sm70DraftPackEligible) {
            for (int l = 0; l < dflashLayers; ++l) {
                const auto prefix = "dflash.layers." + std::to_string(l) + ".";
                for (const char *suffix : {"self_attn.mergeqkv.weight", "self_attn.o_proj.weight",
                        "mlp.gateup_proj.weight", "mlp.down_proj.weight",
                        "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight"}) {
                    auto found = weight.weight.find(prefix + suffix);
                    if (found == weight.weight.end()) continue;
                    auto &w = found->second;
                    if (w.multiDeviceData) books->PrepareShards(w, allowLossyFp16TrunkPack);
                    else books->PrepareLinear(w, allowLossyFp16TrunkPack);
                }
            }
            auto &headW = DFlashLmHead();
            if (headW.multiDeviceData) books->PrepareShards(headW, allowLossyFp16TrunkPack);
            else if (headW.cudaData) books->PrepareLinear(headW, allowLossyFp16TrunkPack);
            books->preparedLinears = true;
        }
        auto project = [&](Data &input, Data &w, const Data &bias, Data &output) {
            if (books && bias.dims.empty() && books->Project(input, w, output)) return;
            RunDFlashLinear(input, w, bias, output);
        };
        if (!graph) eagerPositions->ToDevice(DataDevice::CUDA, {device}, true);
        Data &ropePositions = graph ? graph->positions : *eagerPositions;
        const bool canDraftTagU64 = graph && graphTp && batch == 1 &&
            (devices.size() == 2 || devices.size() == 4) &&
            FastllmCudaRuntimeArch() == 70 && !useShortlist &&
            dflashPeerHeadCache && dflashPeerHeadCache->rootDevice == device &&
            dflashPeerHeadCache->devices == devices &&
            qwen4::FastllmInitSm70Tp4DraftSync(devices);
        auto computeDraft = [&](Data &candidateTopK, Data &selectorHidden) {
        struct TagU64Guard {
            Qwen35DFlashComputeWorkspace *g = nullptr;
            const std::vector<int> *devs = nullptr;
            ~TagU64Guard() { if (g && devs) g->EndTagU64Sync(*devs); }
        } tagU64Guard;
        if (canDraftTagU64) {
            graph->BeginTagU64Sync(devices);
            tagU64Guard.g = graph;
            tagU64Guard.devs = &devices;
        }
        Data hiddenStates, attentionScratch;
        Data preNormalized;
        bool hasPreNormalized = false;
        if (graph && !useCudaEmbedding) {
            // An in-place conversion could free a pointer inside the shared upload.
            Data staged;
            Data &view = hostRows.dataType == BFLOAT16 ? hiddenStates : staged;
            view.FakeFrom(graph->kvViews, embeddingOffset);
            view.dataType = hostRows.dataType;
            view.Resize(hostRows.dims);
            if (hostRows.dataType != BFLOAT16) ToDataType(view, hiddenStates, BFLOAT16);
        } else if (graph) {
            if (dflashLayers > 0 && draftEmbedWeight &&
                qwen4::FastllmSm70DraftEmbedRmsNormBf16(
                    graph->tokenIds, *draftEmbedWeight,
                    weight["dflash.layers.0.input_layernorm.weight"],
                    dflashRmsNormEps, hiddenStates, preNormalized)) {
                hasPreNormalized = true;
            } else
            {
                Embedding(graph->tokenIds, *draftEmbedWeight, hiddenStates);
            }
        } else if (useCudaEmbedding) {
            eagerInputIds->ToDevice(DataDevice::CUDA, {device}, true);
            Embedding(*eagerInputIds, *draftEmbedWeight, hiddenStates);
        } else if (peerCudaEmbedding) {
            Qwen35ReadPeerDraftEmbedding(*eagerInputIds, *draftEmbedWeight, hiddenStates);
            hiddenStates.ToDevice(DataDevice::CUDA, {device}, true);
        } else {
            Qwen35CpuEmbeddingDirect(*eagerInputIds, embedWeight, hiddenStates,
                                     nativeHostType ? embedWeight.dataType : BFLOAT16);
            hiddenStates.ToDevice(DataDevice::CUDA, {device}, true);
        }
        if (hiddenStates.dataType != DataType::BFLOAT16) {
            ToDataType(hiddenStates, DataType::BFLOAT16);
        }

        std::vector<std::optional<Data> > attentionMasks(batch);
        auto ensureAttentionMask = [&](int b) -> Data& {
            if (!attentionMasks[b].has_value()) {
                const int totalKeys = cachedTokens[b] + blockSize;
                std::vector<float> maskValues(
                    (size_t)blockSize * totalKeys, 0.0f);
                for (int query = 0; query < blockSize; ++query) {
                    const int queryPosition =
                        contexts[b]->committedTokens + query;
                    for (int keyIndex = 0; keyIndex < totalKeys;
                         ++keyIndex) {
                        const int keyPosition = keyIndex < cachedTokens[b] ?
                            cacheStarts[b] + keyIndex :
                            contexts[b]->committedTokens +
                                keyIndex - cachedTokens[b];
                        const bool paddedDraftKey =
                            keyIndex >= cachedTokens[b] + runtimeBlockSize;
                        if (paddedDraftKey ||
                            std::abs(queryPosition - keyPosition) >=
                                dflashSlidingWindow) {
                            maskValues[(size_t)query * totalKeys +
                                       keyIndex] = 1.0f;
                        }
                    }
                }
                attentionMasks[b].emplace(
                    DataType::FLOAT32,
                    std::vector<int>{1, blockSize, totalKeys}, maskValues);
                ToDataType(*attentionMasks[b], DataType::FLOAT16);
                attentionMasks[b]->ToDevice(
                    DataDevice::CUDA, {device}, true);
            }
            return *attentionMasks[b];
        };

        auto isNvfp4DraftBatch = [&](const Data &w) -> bool {
            if (devices.size() > 1) return false;
            const auto it = dflashNvfp4ViewWeights.find(w.name);
            const Data &eff = (it == dflashNvfp4ViewWeights.end()) ? w : it->second;
            return eff.dataType == DataType::NVFP4_BLOCK_16;
        };
        auto dynamicConvolve = [&](const Data &source,
                                   Data &dynamicProjection,
                                   Data &baseKernel,
                                   int side,
                                   Data &output, Data *residual = nullptr,
                                   DataType outType = DataType::BFLOAT16) {
            if (Qwen35TryDFlashDynamicConv(device, source, dynamicProjection, baseKernel, side,
                    blockSize, dflashConvGroupSize, dflashConvKernelSize, output, residual, outType)) return;
            Data bfSource;
            const Data *srcPtr = &source;
            if (source.dataType != DataType::BFLOAT16) {
                ToDataType(source, bfSource, DataType::BFLOAT16);
                srcPtr = &bfSource;
            }
            RunDFlashDynamicConvolutionFallback(*srcPtr, dynamicProjection, baseKernel, side, blockSize, output);
            if (residual) AddTo(*residual, output);
        };

        bool headAlreadyBroadcast = false;
        bool headBroadcastIsFp16 = false;
        Data *fusedHeadFp16 = nullptr;
        for (int layerIndex = 0; layerIndex < dflashLayers;
             ++layerIndex) {
            const std::string prefix = "dflash.layers." +
                std::to_string(layerIndex) + ".";
            Data localNormalized, attentionDynamic, attentionInput;
            if (!hasPreNormalized) {
                RMSNorm(hiddenStates,
                        weight[prefix + "input_layernorm.weight"],
                        dflashRmsNormEps, localNormalized);
            }
            Data &attnNorm = hasPreNormalized ? preNormalized : localNormalized;
            hasPreNormalized = false;
            project(attnNorm,
                   weight[prefix +
                          "attention_conv.kernel_projection.weight"],
                   *GetEmptyData(), attentionDynamic);
            Data query, key, value, mergedQkv;
            bool fusedQkvPrepared = false;
            const FastllmDFlashKvView *fusedKvView = nullptr;
            auto mergedQkvIt = weight.weight.find(
                prefix + "self_attn.mergeqkv.weight");
            const DataType attnInType = (mergedQkvIt != weight.weight.end() && isNvfp4DraftBatch(mergedQkvIt->second))
                ? DataType::FLOAT16 : DataType::BFLOAT16;
            dynamicConvolve(
                attnNorm, attentionDynamic,
                weight[prefix + "attention_conv.base_kernel"], 0,
                attentionInput, nullptr, attnInType);
            if (mergedQkvIt != weight.weight.end()) {
                const int qChannels = dflashHeads * dflashHeadDim;
                const int kvChannels = dflashKvHeads * dflashHeadDim;
                project(attentionInput, mergedQkvIt->second,
                       *GetEmptyData(), mergedQkv);
                for (auto item : {
                         std::make_pair(&query, dflashHeads),
                         std::make_pair(&key, dflashKvHeads),
                         std::make_pair(&value, dflashKvHeads)}) {
                    ::fastllm::Qwen3CudaPrepareLocalOutput(
                        *item.first, device);
                    item.first->dataType = DataType::FLOAT16;
                    item.first->UpdateUnitSize();
                    item.first->Resize(
                        {item.second, totalTokens, dflashHeadDim});
                    item.first->Allocate(false);
                }
                if (graph && FastllmCudaDFlashCanWriteProposalKv(batch)) {
                    fusedKvView = reinterpret_cast<const FastllmDFlashKvView *>(graph->kvViews.cudaData) +
                                  size_t(layerIndex) * batch;
                }
                fusedQkvPrepared = FastllmCudaDFlashPrepareQKVFused(
                    mergedQkv,
                    weight[prefix + "self_attn.q_norm.weight"],
                    weight[prefix + "self_attn.k_norm.weight"],
                    ropePositions, dflashRopeInvFreq,
                    query, key, value, totalTokens, dflashHeads,
                    dflashKvHeads, dflashHeadDim, dflashRmsNormEps, fusedKvView, blockSize);
                if (!fusedQkvPrepared) {
                    for (Data *output : {&query, &key, &value}) {
                        output->FreeSpace();
                        output->dims.clear();
                        output->strides.clear();
                        output->expansionDims.clear();
                    }
                    Split(mergedQkv, -1, 0, qChannels, query);
                    Split(mergedQkv, -1, qChannels,
                          qChannels + kvChannels, key);
                    Split(mergedQkv, -1, qChannels + kvChannels,
                          qChannels + 2 * kvChannels, value);
                }
            } else {
                Linear(attentionInput,
                       weight[prefix + "self_attn.q_proj.weight"],
                       *GetEmptyData(), query);
                Linear(attentionInput,
                       weight[prefix + "self_attn.k_proj.weight"],
                       *GetEmptyData(), key);
                Linear(attentionInput,
                       weight[prefix + "self_attn.v_proj.weight"],
                       *GetEmptyData(), value);
            }
            if (!fusedQkvPrepared) {
                query.Reshape(
                    {1, totalTokens, dflashHeads, dflashHeadDim});
                key.Reshape(
                    {1, totalTokens, dflashKvHeads, dflashHeadDim});
                value.Reshape(
                    {1, totalTokens, dflashKvHeads, dflashHeadDim});
                RMSNorm(query,
                        weight[prefix + "self_attn.q_norm.weight"],
                        dflashRmsNormEps, query);
                RMSNorm(key,
                        weight[prefix + "self_attn.k_norm.weight"],
                        dflashRmsNormEps, key);
                AssertInFastLLM(FastllmCudaDFlashApplyRope(query, ropePositions, dflashRopeInvFreq),
                                      "DFlash RoPE input is unsupported.\n");
                AssertInFastLLM(FastllmCudaDFlashApplyRope(key, ropePositions, dflashRopeInvFreq),
                                      "DFlash RoPE input is unsupported.\n");
                PermuteSelf(query, {0, 2, 1, 3});
                PermuteSelf(key, {0, 2, 1, 3});
                PermuteSelf(value, {0, 2, 1, 3});
                query.Reshape(
                    {dflashHeads, totalTokens, dflashHeadDim});
                key.Reshape(
                    {dflashKvHeads, totalTokens, dflashHeadDim});
                value.Reshape(
                    {dflashKvHeads, totalTokens, dflashHeadDim});
                ToDataType(query, DataType::FLOAT16);
                ToDataType(key, DataType::FLOAT16);
                ToDataType(value, DataType::FLOAT16);
            }

            Data attentionHeads(DataType::BFLOAT16);
            ::fastllm::Qwen3CudaPrepareLocalOutput(attentionHeads, device);
            attentionHeads.Resize(
                {1, totalTokens, dflashHeads * dflashHeadDim});
            attentionHeads.Allocate(false);
            const size_t attentionRowBytes =
                (size_t)dflashHeads * dflashHeadDim *
                attentionHeads.unitSize / attentionHeads.unitSizeDiv;
            if (graph) {
                const auto *views = reinterpret_cast<const FastllmDFlashKvView *>(graph->kvViews.cudaData);
                attentionHeads.dataType = isNvfp4DraftBatch(weight[prefix + "self_attn.o_proj.weight"])
                    ? DataType::FLOAT16 : DataType::BFLOAT16;
                attentionHeads.UpdateUnitSize();
                ::fastllm::Qwen3CudaPrepareLocalOutput(attentionScratch, device);
                const bool skipWriteKv = fusedQkvPrepared && fusedKvView != nullptr;
                FastllmCudaDFlashGraphAttention(query, key, value, views + size_t(layerIndex)*batch,
                    attentionScratch, attentionHeads, runtimeBlockSize, dflashSlidingWindow,
                    1.0f / std::sqrt(float(dflashHeadDim)), batch, skipWriteKv);
            } else {
            std::vector<Data> requestQueries(batch), requestKeys(batch),
                              requestValues(batch), requestAttentions(batch);
            for (int b = 0; b < batch; ++b) {
                const int begin = b * blockSize;
                Split(query, 1, begin, begin + blockSize,
                      requestQueries[b]);
                Split(key, 1, begin, begin + blockSize,
                      requestKeys[b]);
                Split(value, 1, begin, begin + blockSize,
                      requestValues[b]);
                Data &keyCache =
                    contexts[b]->draftKeyValues[layerIndex].first;
                Data &valueCache =
                    contexts[b]->draftKeyValues[layerIndex].second;
                AssertInFastLLM(
                    keyCache.dims.size() == 3 &&
                        valueCache.dims.size() == 3 &&
                        keyCache.dims[1] == cachedTokens[b] &&
                        valueCache.dims[1] == cachedTokens[b],
                    "DFlash batched draft KV cache is out of sync.\n");
                const int oldKeyTokens = keyCache.dims[1];
                const int oldValueTokens = valueCache.dims[1];
                Qwen35AppendDraftSequenceCache(
                    keyCache, requestKeys[b], cacheAllocationUnit);
                Qwen35AppendDraftSequenceCache(
                    valueCache, requestValues[b], cacheAllocationUnit);

                ::fastllm::Qwen3CudaPrepareLocalOutput(
                    requestAttentions[b], device);
                requestAttentions[b].dataType = DataType::FLOAT16;
                requestAttentions[b].UpdateUnitSize();
                requestAttentions[b].Resize(
                    {dflashHeads, blockSize, dflashHeadDim});
                requestAttentions[b].Allocate(false);
                bool implicitAttention =
                    useImplicitAttention &&
                    FastllmCudaDFlashAttention(
                        requestQueries[b], keyCache, valueCache,
                        requestAttentions[b],
                        dflashHeads / dflashKvHeads,
                        1.0f / std::sqrt((float)dflashHeadDim),
                        runtimeBlockSize, dflashSlidingWindow);
                if (!implicitAttention) {
                    Attention(requestQueries[b], keyCache, valueCache,
                              ensureAttentionMask(b),
                              requestAttentions[b],
                              dflashHeads / dflashKvHeads,
                              1.0f / std::sqrt((float)dflashHeadDim), 2);
                }
                Qwen35ResizeDraftSequenceCache(
                    keyCache, oldKeyTokens);
                Qwen35ResizeDraftSequenceCache(
                    valueCache, oldValueTokens);
                PermuteSelf(requestAttentions[b], {1, 0, 2});
                requestAttentions[b].Reshape(
                    {1, blockSize,
                     dflashHeads * dflashHeadDim});
                ToDataType(requestAttentions[b], DataType::BFLOAT16);
                FastllmCudaCopyFromDeviceToDevice(
                    (uint8_t*)attentionHeads.cudaData +
                        (size_t)begin * attentionRowBytes,
                    requestAttentions[b].cudaData,
                    (size_t)blockSize * attentionRowBytes);
            }

            }
            Data attentionOutput, convolvedAttention;
            project(attentionHeads,
                   weight[prefix + "self_attn.o_proj.weight"],
                   *GetEmptyData(), attentionOutput);
            if (!(dflashConvKernelSize == 2 &&
                  FastllmCudaDFlashConvAddRmsNorm(
                      attentionOutput, attentionDynamic,
                      weight[prefix + "attention_conv.base_kernel"],
                      hiddenStates,
                      weight[prefix + "post_attention_layernorm.weight"],
                      localNormalized, blockSize, dflashConvGroupSize, dflashRmsNormEps))) {
                dynamicConvolve(
                    attentionOutput, attentionDynamic,
                    weight[prefix + "attention_conv.base_kernel"], 1,
                    convolvedAttention, &hiddenStates);
                RMSNorm(hiddenStates,
                        weight[prefix + "post_attention_layernorm.weight"],
                        dflashRmsNormEps, localNormalized);
            }
            Data mlpDynamic, mlpInput;
            project(localNormalized,
                   weight[prefix +
                          "mlp_conv.kernel_projection.weight"],
                   *GetEmptyData(), mlpDynamic);
            Data mlpOutput, convolvedMlp;
            auto gateupIt = weight.weight.find(
                prefix + "mlp.gateup_proj.weight");
            const DataType mlpInType = (gateupIt != weight.weight.end() && isNvfp4DraftBatch(gateupIt->second))
                ? DataType::FLOAT16 : DataType::BFLOAT16;
            auto downIt = weight.weight.find(
                prefix + "mlp.down_proj.weight");
            const bool willShardedMlp = gateupIt != weight.weight.end() && downIt != weight.weight.end() &&
                graph && graphTp && dflashTpPairedMlpPrepared &&
                Qwen35DFlashHasTpShards(gateupIt->second, devices) &&
                Qwen35DFlashHasTpShards(downIt->second, devices);
            bool mlpAlreadyBroadcast = false;
            if (willShardedMlp && graph->tagU64Active && mlpInType == DataType::BFLOAT16 &&
                gateupIt->second.dataType != NVFP4_BLOCK_16 &&
                qwen4::FastllmSm70Tp4DraftDynConvBroadcast(
                    localNormalized, mlpDynamic, weight[prefix + "mlp_conv.base_kernel"], mlpInput,
                    0, blockSize, dflashConvGroupSize, dflashConvKernelSize, device)) {
                mlpAlreadyBroadcast = true;
            } else
            dynamicConvolve(
                localNormalized, mlpDynamic,
                weight[prefix + "mlp_conv.base_kernel"], 0,
                mlpInput, nullptr, mlpInType);
            bool pairedTpMlp = false;
            bool deferredMlpRootWait = false;
            Data *deferredMlpLocalPartial = nullptr;
            if (gateupIt != weight.weight.end() && downIt != weight.weight.end()) {
                if (willShardedMlp) {
                    const bool tryDeferRootWait = (dflashConvKernelSize == 2 && graph && graph->tagU64Active &&
                                                   batch == 1 && blockSize == 8 && embed_dim == 2048);
                    deferredMlpRootWait = graph->ShardedMlp(
                        devices, mlpInput, gateupIt->second, downIt->second, mlpOutput, *books,
                        mlpAlreadyBroadcast, tryDeferRootWait, &deferredMlpLocalPartial);
                    pairedTpMlp = true;
                } else {
                    pairedTpMlp = RunDFlashTensorParallelMlp(device, mlpInput, gateupIt->second,
                                                            downIt->second, mlpOutput);
                }
            }
            if (!pairedTpMlp) {
                Data gate, up, gateup;
                bool fusedGateupPrepared = false;
                if (gateupIt != weight.weight.end()) {
                    const bool downIsNvfp4 = isNvfp4DraftBatch(weight[prefix + "mlp.down_proj.weight"]);
                    // A native NVFP4 gate/up can preserve the down projection's
                    // rounding boundary inside the fused backend operation.
                    if (books && (!downIsNvfp4 || gateupIt->second.dataType == DataType::NVFP4_BLOCK_16) &&
                        books->ProjectSwiglu(mlpInput, gateupIt->second, gate)) {
                        fusedGateupPrepared = true;
                    } else {
                        if (!books || !books->Project(mlpInput, gateupIt->second, gateup)) {
                            RunDFlashGateupLinear(
                                device, mlpInput, gateupIt->second, gateup);
                        }
                        ::fastllm::Qwen3CudaPrepareLocalOutput(gate, device);
                        gate.dataType = downIsNvfp4 ? DataType::FLOAT16 : DataType::BFLOAT16;
                        gate.UpdateUnitSize();
                        gate.Resize(
                            {1, totalTokens, dflashIntermediateSize});
                        gate.Allocate(false);
                        fusedGateupPrepared =
                            FastllmCudaDFlashPrepareGateup(
                                gateup, gate, totalTokens,
                                dflashIntermediateSize);
                        if (!fusedGateupPrepared) {
                            gate.FreeSpace();
                            gate.dims.clear();
                            gate.strides.clear();
                            gate.expansionDims.clear();
                            Split(gateup, -1, 0,
                                  dflashIntermediateSize, gate);
                            Split(gateup, -1, dflashIntermediateSize,
                                  2 * dflashIntermediateSize, up);
                        }
                    }
                } else {
                    RunDFlashLinear(
                        mlpInput,
                        weight[prefix + "mlp.gate_proj.weight"],
                        *GetEmptyData(), gate);
                    RunDFlashLinear(
                        mlpInput,
                        weight[prefix + "mlp.up_proj.weight"],
                        *GetEmptyData(), up);
                }
                if (!fusedGateupPrepared) {
                    ToDataType(gate, DataType::FLOAT16);
                    ToDataType(up, DataType::FLOAT16);
                    Silu(gate, gate);
                    MulTo(gate, up);
                    ToDataType(gate, DataType::BFLOAT16);
                }
                project(gate,
                       weight[prefix + "mlp.down_proj.weight"],
                       *GetEmptyData(), mlpOutput);
            }
            Data &nextNormW = (layerIndex + 1 < dflashLayers)
                ? weight["dflash.layers." + std::to_string(layerIndex + 1) + ".input_layernorm.weight"]
                : weight["dflash.norm.weight"];
            bool fusedMlpPostDone = false;
            const bool canFusedHeadTransport =
                (layerIndex + 1 == dflashLayers && batch == 1 && blockSize == 8 && slots == 7 &&
                 embed_dim == 2048 && !useShortlist && graph && graphTp && graph->tagU64Active &&
                 (devices.size() == 2 || devices.size() == 4) &&
                 dflashPeerHeadCache &&
                 dflashPeerHeadCache->rootDevice == device &&
                 dflashPeerHeadCache->devices == devices);
            const bool canFusedHeadBcastBf16 =
                canFusedHeadTransport && dflashPeerHeadCache->UsesSm70Bf16Head();
            const bool canFusedHeadBcastFp16 =
                canFusedHeadTransport && dflashPeerHeadCache->UsesSm70QuantizedFp16Head();
            const bool canFusedHeadBcast = canFusedHeadBcastBf16 || canFusedHeadBcastFp16;
            Data *fusedHeadFp16Dst = canFusedHeadBcastFp16 ? &graph->headFp16 : nullptr;
            if (deferredMlpRootWait && deferredMlpLocalPartial) {
                const bool doHeadBcast = canFusedHeadBcast;
                if (qwen4::FastllmSm70Tp4DraftRootWaitSumConvAddRmsNorm(
                        *deferredMlpLocalPartial, mlpOutput, mlpDynamic, weight[prefix + "mlp_conv.base_kernel"],
                        hiddenStates, nextNormW, preNormalized,
                        blockSize, dflashConvGroupSize, dflashRmsNormEps, doHeadBcast, fusedHeadFp16Dst)) {
                    hasPreNormalized = true;
                    if (doHeadBcast) {
                        headAlreadyBroadcast = true;
                        headBroadcastIsFp16 = (fusedHeadFp16Dst != nullptr);
                        fusedHeadFp16 = fusedHeadFp16Dst;
                    }
                    fusedMlpPostDone = true;
                } else {
                    Qwen35DFlashComputeWorkspace::PrepareTensor(mlpOutput, device, BFLOAT16, deferredMlpLocalPartial->dims);
                    AssertInFastLLM(qwen4::FastllmSm70Tp4DraftRootWaitSumBf16(
                                        deferredMlpLocalPartial->cudaData, mlpOutput.cudaData, mlpOutput.Count(0)),
                                    "DFlash TP4 TagU64 MLP root wait+sum fallback failed.");
                }
            }
            if (!fusedMlpPostDone && canFusedHeadBcast && dflashConvKernelSize == 2 &&
                graph && graph->tagU64Active &&
                qwen4::FastllmSm70Tp4DraftConvAddRmsNormBroadcast(
                    mlpOutput, mlpDynamic, weight[prefix + "mlp_conv.base_kernel"],
                    hiddenStates, nextNormW, preNormalized,
                    blockSize, dflashConvGroupSize, dflashRmsNormEps, fusedHeadFp16Dst)) {
                hasPreNormalized = true;
                headAlreadyBroadcast = true;
                headBroadcastIsFp16 = (fusedHeadFp16Dst != nullptr);
                fusedHeadFp16 = fusedHeadFp16Dst;
            } else if (!fusedMlpPostDone)
            if (dflashConvKernelSize == 2 &&
                FastllmCudaDFlashConvAddRmsNorm(
                    mlpOutput, mlpDynamic,
                    weight[prefix + "mlp_conv.base_kernel"],
                    hiddenStates, nextNormW, preNormalized,
                    blockSize, dflashConvGroupSize, dflashRmsNormEps)) {
                hasPreNormalized = true;
            } else {
                dynamicConvolve(
                    mlpOutput, mlpDynamic,
                    weight[prefix + "mlp_conv.base_kernel"], 1,
                    convolvedMlp, &hiddenStates);
            }
        }

        if (!hasPreNormalized) {
            RMSNorm(hiddenStates, weight["dflash.norm.weight"],
                    dflashRmsNormEps, hiddenStates);
        }
        Data &finalNormed = hasPreNormalized ? preNormalized : hiddenStates;
        Data slotHidden(finalNormed.dataType);
        const size_t hiddenRowBytes =
            (size_t)embed_dim * slotHidden.unitSize / slotHidden.unitSizeDiv;
        if (batch == 1 && finalNormed.cudaData != nullptr &&
            finalNormed.dims.size() == 3 && finalNormed.dims[0] == 1 &&
            finalNormed.dims[1] == blockSize && finalNormed.dims[2] == embed_dim &&
            finalNormed.strides.size() == 3 && finalNormed.strides[2] == 1 &&
            finalNormed.strides[1] == (uint64_t)embed_dim) {
            slotHidden.FakeFrom(finalNormed, hiddenRowBytes);
            slotHidden.Resize({1, slots, embed_dim});
        } else {
            ::fastllm::Qwen3CudaPrepareLocalOutput(slotHidden, device);
            slotHidden.Resize({1, batch * slots, embed_dim});
            slotHidden.Allocate(false);
            AssertInFastLLM(FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(slotHidden.cudaData,
                slots * hiddenRowBytes, (uint8_t *)finalNormed.cudaData + hiddenRowBytes, blockSize * hiddenRowBytes,
                slots * hiddenRowBytes, batch), "DFlash slot copy failed.");
        }

        // Only proposal positions feed the selector. The first position is the
        // already-known token and padding has no vocabulary distribution.
        const int totalLmHeadRows = batch * slots;
        const std::vector<int> draftDevices =
            devices.empty() ? std::vector<int>{device} : devices;
        auto projectSelector = [&]() {
            if (qwen4::TrySm70LinearBf16Fp16ToFp32(
                    slotHidden, weight["dflash.candidate_selector.hidden_projection.weight"],
                    selectorHidden, device)) return;
            Linear(slotHidden, weight["dflash.candidate_selector.hidden_projection.weight"],
                   *GetEmptyData(), selectorHidden);
            ToDataType(selectorHidden, DataType::FLOAT32);
        };
        const bool useGraphTpPeerHead =
            (!useShortlist &&
             dflashPeerHeadCache &&
             dflashPeerHeadCache->rootDevice == device &&
             dflashPeerHeadCache->devices == draftDevices);
        const bool useTp2HostHead =
            (!useGraphTpPeerHead && draftDevices.size() == 1 && !useShortlist &&
             dflashPeerHeadCache &&
             dflashPeerHeadCache->rootDevice == device);
        const bool graphTpHead = graph && draftDevices.size() > 1 && !useGraphTpPeerHead;
        if (useGraphTpPeerHead) {
            auto &cache = *dflashPeerHeadCache;
            const int world = cache.worldSize;
            const int topK = dflashSelectorTopK;
            const size_t packedBytes = (size_t)2 * totalLmHeadRows * topK * sizeof(int);
            const size_t scratchBytes = FastllmCudaDFlashTopKScratchBytes(totalLmHeadRows);
            Data convHidden;
            Data *srcHidden = &slotHidden;
            const DataType wantType = cache.UsesSm70Bf16Head() ? DataType::BFLOAT16 : DataType::FLOAT16;
            bool headBroadcastMatchesSrc = false;
            if (wantType == DataType::FLOAT16 && headBroadcastIsFp16 && fusedHeadFp16 &&
                fusedHeadFp16->dataType == DataType::FLOAT16 &&
                fusedHeadFp16->cudaData != nullptr &&
                fusedHeadFp16->dims == slotHidden.dims) {
                srcHidden = fusedHeadFp16;
                headBroadcastMatchesSrc = headAlreadyBroadcast;
            } else if (slotHidden.dataType != wantType) {
                convHidden.CopyFrom(slotHidden);
                qwen3cuda::Qwen3CudaToDataType(Qwen35DFlashThreadLocalRunner(device), convHidden, wantType);
                srcHidden = &convHidden;
            } else {
                headBroadcastMatchesSrc = headAlreadyBroadcast && !headBroadcastIsFp16;
            }
            Data gathered;
            Qwen35DFlashComputeWorkspace::PrepareTensor(gathered, device, DataType::INT32,
                {world, 2 * totalLmHeadRows * topK});
            std::vector<Data> peerPacked(world), peerScratch(world);
            auto runHeadRank = [&](size_t r, Data &localHidden) {
                const int peer = draftDevices[r];
                auto &runner = Qwen35DFlashThreadLocalRunner(peer);
                Data &headR = *cache.heads[r];
                Data localLogits;
                bool projected = false;
                if (cache.useSm70Packed) {
                    projected = FastllmCudaDFlashProjectSm70(localHidden, *cache.sm70PackedHeads[r], headR, localLogits, true);
                } else if (cache.useSm70DenseFp16) {
                    projected = FastllmCudaDFlashProjectDenseFp16Sm70(localHidden, headR, localLogits, true);
                }
                if (!projected) {
                    Data halfIn;
                    Data *fp16Ptr = &localHidden;
                    if (localHidden.dataType != DataType::FLOAT16) {
                        halfIn.CopyFrom(localHidden);
                        qwen3cuda::Qwen3CudaToDataType(runner, halfIn, DataType::FLOAT16);
                        fp16Ptr = &halfIn;
                    }
                    qwen3cuda::Qwen3CudaLinear(runner, *fp16Ptr, headR, *GetEmptyData(), localLogits);
                }
                localLogits.Reshape({totalLmHeadRows, localLogits.dims.back()});
                Qwen35DFlashComputeWorkspace::PrepareTensor(peerScratch[r], peer, DataType::INT8, {int(scratchBytes)});
                if (r == 0) {
                    Data localPacked0;
                    localPacked0.FakeFrom(gathered, 0);
                    localPacked0.Resize({2 * totalLmHeadRows * topK});
                    AssertInFastLLM(Qwen35DFlashShardTopK(runner, localLogits, localPacked0, peerScratch[0], topK, 0),
                                    "DFlash TP graph root draft head top-k failed.");
                    projectSelector();
                } else {
                    Qwen35DFlashComputeWorkspace::PrepareTensor(peerPacked[r], peer, DataType::INT32, {2 * totalLmHeadRows * topK});
                    AssertInFastLLM(Qwen35DFlashShardTopK(runner, localLogits, peerPacked[r], peerScratch[r], topK, cache.offsets[r]),
                                    "DFlash TP graph peer draft head top-k failed.");
                    if (graph && graph->tagU64Active) {
                        AssertInFastLLM(qwen4::FastllmSm70Tp4DraftPeerPush(int(r), peerPacked[r].cudaData, packedBytes),
                                        "DFlash TP4 TagU64 peer top-k push failed.");
                    } else
                    if (!FastllmCudaDFlashCopyFromPeer(
                            static_cast<uint8_t *>(gathered.cudaData) + r * packedBytes,
                            peerPacked[r].cudaData, packedBytes)) {
                        AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                            static_cast<uint8_t *>(gathered.cudaData) + r * packedBytes,
                            peerPacked[r].cudaData, packedBytes), "DFlash TP graph peer top-k copy failed.");
                    }
                }
            };
            if (graph && graphTp && graph->tagU64Active &&
                (draftDevices.size() == 2 || draftDevices.size() == 4)) {
                const size_t hBytes = srcHidden->GetBytes();
                FastllmCudaSetDevice(device);
                if (!headBroadcastMatchesSrc) {
                    AssertInFastLLM(qwen4::FastllmSm70Tp4DraftBroadcast(srcHidden->cudaData, hBytes),
                                    "DFlash TP4 TagU64 head broadcast failed.");
                }
                for (size_t r = 1; r < draftDevices.size(); ++r) {
                    const int peer = draftDevices[r];
                    auto &rank = graph->ranks.at(peer);
                    FastllmCudaSetDevice(peer);
                    std::optional<FastllmCudaAllocationRecorder> recorder;
                    if (FastllmCudaGraphPreparationActive()) recorder.emplace(&rank.allocations);
                    Data localHidden;
                    Qwen35DFlashComputeWorkspace::PrepareTensor(localHidden, peer, srcHidden->dataType, srcHidden->dims);
                    AssertInFastLLM(qwen4::FastllmSm70Tp4DraftPeerWaitLoad(int(r), localHidden.cudaData, hBytes),
                                    "DFlash TP4 TagU64 head peer wait failed.");
                    runHeadRank(r, localHidden);
                }
                FastllmCudaSetDevice(device);
                runHeadRank(0, *srcHidden);
                AssertInFastLLM(qwen4::FastllmSm70Tp4DraftRootWaitRecv(
                                    static_cast<uint8_t *>(gathered.cudaData) + packedBytes, packedBytes),
                                "DFlash TP4 TagU64 head root wait recv failed.");
            } else
            if (graph && graphTp) {
                graph->RunRanks(draftDevices, *srcHidden, runHeadRank);
            } else {
                FastllmCudaSetDevice(device);
                FastllmCudaSyncCurrentThreadStream();
                for (size_t r = 1; r < draftDevices.size(); ++r) {
                    const int peer = draftDevices[r];
                    FastllmCudaSetDevice(peer);
                    Data localHidden;
                    Qwen35DFlashComputeWorkspace::PrepareTensor(localHidden, peer, srcHidden->dataType, srcHidden->dims);
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        localHidden.cudaData, srcHidden->cudaData, srcHidden->GetBytes()),
                        "DFlash TP eager draft head input copy failed.");
                    runHeadRank(r, localHidden);
                    FastllmCudaSyncCurrentThreadStream();
                }
                FastllmCudaSetDevice(device);
                runHeadRank(0, *srcHidden);
            }
            ::fastllm::Qwen3CudaPrepareLocalOutput(candidateTopK, device);
            candidateTopK.dataType = DataType::FLOAT32;
            candidateTopK.UpdateUnitSize();
            candidateTopK.Resize({totalLmHeadRows, topK * 2});
            candidateTopK.Allocate(false);
            AssertInFastLLM(
                FastllmCudaDFlashMergeTopK(gathered, candidateTopK, world, totalLmHeadRows, 0, totalLmHeadRows, topK),
                "DFlash TP graph draft head merge top-k failed.");
            if (!graph) candidateTopK.ToDevice(DataDevice::CPU);
        } else if (useTp2HostHead) {
            RunDFlashTp2HostDraftHead(device, slotHidden, totalLmHeadRows, graph != nullptr,
                                      dflashTpPeerHeadActive, candidateTopK, projectSelector);
        } else if (draftDevices.size() == 1) {
            Data fullLogits;
            // Reuse an already prepared NVFP4 proposal head on a single Blackwell GPU.
            // The exact FP16 projection remains available when draft quantization is off.
            const bool hasDraftHead = FastllmCudaRuntimeArch() == 120 && !dflashNvfp4DraftLmHead.dims.empty() &&
                dflashNvfp4DraftLmHead.cudaData && draftQuantMode != "off";
            auto &target = DFlashLmHead();
            const int columns = target.dims.size() == 2 ? target.dims[0] : 0;
            if (graph && books && batch == 1 && !hasDraftHead && !useShortlist &&
                    fastq4::MappedExperts::active() && !std::getenv("FASTLLM_DRAFT_QUANT") &&
                    slotHidden.dataType == BFLOAT16 && totalLmHeadRows > 4 && totalLmHeadRows <= 8 &&
                    slotHidden.dims.back() == 2048 && target.dataType == FP8_E4M3 &&
                    target.blockK == 128 && target.blockM == 128 && !target.IsRepacked &&
                    target.cudaData && columns > 0 && columns == int(books->bookBytes / (2 * dflashSelectorRank)) && target.dims[1] == 2048 &&
                    !target.extraCudaData.empty() && target.extraCudaData[0]) {
                ::fastllm::Qwen3CudaPrepareLocalOutput(fullLogits, device);
                fullLogits.dataType = BFLOAT16;
                fullLogits.UpdateUnitSize();
                fullLogits.Resize({totalLmHeadRows, columns});
                fullLogits.Allocate(false);
                auto *selection = reinterpret_cast<const FastllmDFlashSelection *>(
                    static_cast<uint8_t *>(graph->kvViews.cudaData) + selectionOffset);
                FastQ4DraftHead(slotHidden.cudaData, target.cudaData, target.extraCudaData[0],
                                fullLogits.cudaData, totalLmHeadRows, columns, selection);
            } else if (hasDraftHead || useShortlist || !books ||
                !books->Project(slotHidden, target, fullLogits, true)) {
                RunDFlashLmHead(device, slotHidden, DFlashLmHead(), *GetEmptyData(), fullLogits, useShortlist);
            }
            fullLogits.Reshape(
                {totalLmHeadRows, fullLogits.dims.back()});
            bool usedCudaFastTopK = Qwen35TryCudaDFlashTopK(
                fullLogits, candidateTopK, device, totalLmHeadRows,
                0, totalLmHeadRows, dflashSelectorTopK);
            if (!usedCudaFastTopK && fullLogits.dataType != DataType::FLOAT32) {
                ToDataType(fullLogits, DataType::FLOAT32);
                usedCudaFastTopK = Qwen35TryCudaDFlashTopK(fullLogits, candidateTopK, device,
                    totalLmHeadRows, 0, totalLmHeadRows, dflashSelectorTopK);
            }
            if (!usedCudaFastTopK) TopK(fullLogits, candidateTopK, dflashSelectorTopK);
            if (!graph) candidateTopK.ToDevice(DataDevice::CPU);
        } else {
            AssertInFastLLM(
                threadTpWeightsPrepared.load(std::memory_order_acquire) &&
                    threadTpPreparedDevices == draftDevices &&
                    DFlashLmHead().multiDeviceData &&
                    !threadTpLmHeadScheme.empty(),
                "DFlash TP batched draft requires prepared lm_head shards.\n");
            Data replicatedHidden;
            if (!graph) {
                replicatedHidden.CopyFrom(slotHidden);
                PrepareMultiCudaReplicatedData(replicatedHidden, draftDevices, true);
            }
            Data &lmHead = DFlashLmHead();
            Data &lmHeadBias =
                GetThreadTensorParallelBias("lm_head.weight.tp_bias");
            const int tpSize = (int)draftDevices.size();
            std::vector<Data> localPacked(tpSize), localScratch(tpSize);
            std::vector<int> globalOffsets(tpSize, -1), ready(tpSize, 0);
            for (int rank = 0; rank < tpSize; ++rank) {
                auto schemeIt = threadTpLmHeadScheme.find(
                    draftDevices[rank]);
                auto weightIt = lmHead.multiDeviceDatas.find(
                    draftDevices[rank]);
                AssertInFastLLM(
                    schemeIt != threadTpLmHeadScheme.end() &&
                        schemeIt->second.size() == 1 &&
                        weightIt != lmHead.multiDeviceDatas.end() &&
                        weightIt->second != nullptr,
                    "DFlash batched top-k has an invalid lm_head shard.\n");
                globalOffsets[rank] = schemeIt->second[0].first;
            }
            const size_t packedBytes =
                (size_t)2 * totalLmHeadRows * dflashSelectorTopK *
                sizeof(int);
            Data gathered;
            auto prepareGathered = [&]() {
                Qwen35DFlashComputeWorkspace::PrepareTensor(gathered, device, INT32,
                    {tpSize, 2 * totalLmHeadRows * dflashSelectorTopK});
            };
            FastllmCudaSetDevice(device);
            if (graph) prepareGathered();
            // Both vocabulary shards use the same row scales. Broadcast the packet
            // that the original FP8 head consumes and keep BF16 for per-rank fallback.
            Data fp8Input;
            bool shareFp8Input = false;
            if (graph && !useShortlist && !std::getenv("FASTLLM_DRAFT_QUANT"))
                shareFp8Input = FastllmCudaTryPackFp8DraftInput(slotHidden, *lmHead.multiDeviceDatas.at(device), fp8Input);
            auto projectHead = [&](int rank, Data &hidden) {
                const int localDevice = draftDevices[rank];
                auto *bias = lmHeadBias.multiDeviceDatas.at(localDevice);
                AssertInFastLLM(bias != nullptr, "DFlash batched top-k is missing its local bias.");
                Data &weightShard = *lmHead.multiDeviceDatas.at(localDevice);
                FastllmCudaSetDevice(localDevice);
                Qwen3CudaDirectRunner runner(localDevice);
                Data localLogits;
                bool projected = false;
                if (shareFp8Input)
                    projected = FastllmCudaTryFp8DraftScoresFromPacket(hidden, slotHidden.dims, weightShard,
                                                                      *bias, localLogits);
                if (!projected && !shareFp8Input && !useShortlist && bias->dims.empty() && books)
                    projected = books->Project(hidden, weightShard, localLogits);
                if (!projected) {
                    Data localHidden;
                    Data *source = &hidden;
                    if (shareFp8Input) {
                        source = &slotHidden;
                        if (rank > 0) {
                            Qwen35DFlashComputeWorkspace::PrepareTensor(localHidden, localDevice,
                                                                        slotHidden.dataType, slotHidden.dims);
                            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                                localHidden.cudaData, slotHidden.cudaData, slotHidden.GetBytes()),
                                "DFlash TP fallback input transfer failed.");
                            source = &localHidden;
                        }
                    }
                    RunDFlashLmHead(localDevice, *source, weightShard, *bias, localLogits, useShortlist);
                }

                if (graph && rank == 0) {
                    localPacked[rank].FakeFrom(gathered, 0);
                    localPacked[rank].Resize({2 * totalLmHeadRows * dflashSelectorTopK});
                } else {
                    Qwen35DFlashComputeWorkspace::PrepareTensor(localPacked[rank], localDevice, DataType::INT32,
                            {2 * totalLmHeadRows * dflashSelectorTopK});
                }
                const size_t scratchBytes =
                    FastllmCudaDFlashTopKScratchBytes(totalLmHeadRows);
                Qwen35DFlashComputeWorkspace::PrepareTensor(localScratch[rank], localDevice, INT8,
                                                            {int(scratchBytes)});
                ready[rank] = Qwen35DFlashShardTopK(
                    runner, localLogits, localPacked[rank], localScratch[rank],
                    dflashSelectorTopK, globalOffsets[rank]) ? 1 : 0;
                if (graph && rank > 0) {
                    // Publish on the producing stream. Its done event now covers both
                    // top-k and the transfer, so the root can merge immediately on join.
                    auto *dst = static_cast<uint8_t *>(gathered.cudaData) + size_t(rank) * packedBytes;
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        dst, localPacked[rank].cudaData, packedBytes), "DFlash TP candidate transfer failed.");
                }
                if (graph && rank == 0) projectSelector();
            };
            if (graph) {
                graph->RunRanks(devices, shareFp8Input ? fp8Input : slotHidden, projectHead);
            } else {
                std::vector<std::exception_ptr> errors(tpSize);
                threadTpWorkerGroup.Run(draftDevices, [&](int rank) {
                    auto *hidden = replicatedHidden.multiDeviceDatas.at(draftDevices[rank]);
                    AssertInFastLLM(hidden != nullptr, "DFlash batched top-k is missing its local hidden states.");
                    projectHead(rank, *hidden);
                    FastllmCudaSyncCurrentThreadStream();
                }, errors);
                for (auto &error : errors)
                    if (error) std::rethrow_exception(error);
            }
            AssertInFastLLM(
                std::all_of(ready.begin(), ready.end(),
                            [](int value) { return value != 0; }),
                "DFlash batched CUDA top-k failed.\n");

            if (!graph) {
                FastllmCudaSetDevice(device);
                prepareGathered();
                for (int rank = 0; rank < tpSize; ++rank) {
                    auto *dst = static_cast<uint8_t *>(gathered.cudaData) + size_t(rank) * packedBytes;
                    if (!FastllmCudaMemcpyPeerAsyncCurrentThread(device, dst, draftDevices[rank],
                                                                localPacked[rank].cudaData, packedBytes)) {
                        FastllmCudaSyncCurrentThreadStream();
                        FastllmCudaMemcpyBetweenDevices(device, dst, draftDevices[rank],
                                                        localPacked[rank].cudaData, packedBytes);
                        FastllmCudaSetDevice(device);
                    }
                }
            }
            ::fastllm::Qwen3CudaPrepareLocalOutput(candidateTopK, device);
            candidateTopK.dataType = DataType::FLOAT32;
            candidateTopK.UpdateUnitSize();
            candidateTopK.Resize(
                {totalLmHeadRows, dflashSelectorTopK * 2});
            candidateTopK.Allocate(false);
            AssertInFastLLM(
                FastllmCudaDFlashMergeTopK(
                    gathered, candidateTopK, tpSize, totalLmHeadRows,
                    0, totalLmHeadRows, dflashSelectorTopK),
                "DFlash batched CUDA top-k merge failed.\n");
            if (!graph) {
                FastllmCudaSyncCurrentThreadStream();
                candidateTopK.ToDevice(DataDevice::CPU);
            }
        }

        if (useShortlist) MapDFlashShortlistCandidates(candidateTopK);
        if (!graphTpHead && !useTp2HostHead && !useGraphTpPeerHead) projectSelector();
        if (graph) {
            const auto *selection = reinterpret_cast<const FastllmDFlashSelection *>(
                (uint8_t *)graph->kvViews.cudaData + selectionOffset);
            FastllmCudaDFlashSelect((const float*)candidateTopK.cudaData,(const float*)selectorHidden.cudaData,
                books->selectorBooks,(const uint8_t*)books->selectorBooks+books->bookBytes,selection,
                (float*)graph->transitionScores.cudaData,slots,dflashSelectorTopK,dflashSelectorRank,batch);
        }
        };
        if (graph) {
            // One proposal runs at a time under mtpCacheMutex. All peer streams
            // rejoin the root PTDS. Drain a previous caller only when switching
            // host threads, so different shapes can pin the same temporary blocks.
            const auto caller = std::this_thread::get_id();
            if (books->batchDraftThread != caller) {
                if (books->batchDraftThread != std::thread::id{}) ForceDeviceSync();
                books->batchDraftThread = caller;
            }
            auto &abuf = GetThreadLocalDFlashAsyncBatchBuf();
            abuf.RetainConsumers();
            const auto &results = batchPacket ? batchPacket->results : graph->batchResults;
            const size_t asyncBytes = (tokenCount + 2 * candidateCount) * sizeof(int);
            if (asyncOut) {
                if (abuf.cap < asyncBytes) {
                    if (abuf.pinned) FastllmCudaHostFree(abuf.pinned);
                    abuf.cap = std::max<size_t>(asyncBytes, 65536);
                    abuf.pinned = FastllmCudaHostMalloc(abuf.cap);
                    if (!abuf.pinned) abuf.cap = 0;
                }
                if (abuf.dev != device) {
                    if (abuf.dev >= 0) FastllmCudaSetDevice(abuf.dev);
                    if (abuf.ev) { FastllmCudaEventDestroy(abuf.ev); abuf.ev = nullptr; }
                    if (abuf.startEv) { FastllmCudaEventDestroy(abuf.startEv); abuf.startEv = nullptr; }
                    if (abuf.stream) { FastllmCudaStreamDestroy(abuf.stream); abuf.stream = nullptr; }
                    FastllmCudaSetDevice(device);
                    abuf.stream = FastllmCudaStreamCreateHighPriority();
                    abuf.startEv = FastllmCudaEventCreate();
                    abuf.ev = FastllmCudaEventCreate();
                    abuf.dev = device;
                }
            }
            if (batch == 1 && graph->splitPeerGraphsReady && graph->proposal.exec != nullptr &&
                !graph->proposal.disabled) {
                for (size_t r = 1; r < graph->splitPeerDevices.size(); ++r) {
                    const int peer = graph->splitPeerDevices[r];
                    if (peer >= 0 && peer < 8) {
                        auto &rk = graph->ranks.at(peer);
                        dflashSplitPeerExecs[peer] = rk.peerExec;
                        dflashSplitPeerStreams[peer] = rk.peerStream;
                        dflashSplitPeerStartEvs[peer] = rk.peerStartEv;
                        dflashSplitPeerL0DoneEvs[peer] = rk.peerL0DoneEv;
                    }
                }
                dflashSplitPeerReady = true;
            }
            bool ranOnDraftStream = false;
            if (asyncOut != nullptr && !batchPacket && graph->proposal.exec != nullptr) {
                if (abuf.pinned && abuf.stream && abuf.startEv && abuf.ev) {
                    FastllmCudaEventRecordCurrentThread(abuf.startEv);
                    FastllmCudaStreamWaitEvent(abuf.stream, abuf.startEv);
                    if (directAsyncKvSrc) {
                        FastllmCudaCopyFromPinnedHostToDeviceAsync(
                            graph->kvViews.cudaData, directAsyncKvSrc, directAsyncKvBytes, abuf.stream);
                    }
                    AssertInFastLLM(FastllmCudaGraphLaunchOnStream(graph->proposal.exec, abuf.stream),
                                    "DFlash batch async draft graph replay failed.");
                    if (graph->splitPeerGraphsReady && !dflashSplitPeersLaunched) graph->LaunchSplitPeers();
                    if (FastllmCudaCopyFromDeviceToPinnedHostAsync(abuf.pinned, results.cudaData, asyncBytes, abuf.stream)) {
                        FastllmCudaEventRecord(abuf.ev, abuf.stream);
                        asyncOut->active = true;
                        asyncOut->device = device;
                        asyncOut->batch = batch;
                        asyncOut->slots = slots;
                        asyncOut->topK = dflashSelectorTopK;
                        asyncOut->resultsCuda = results.cudaData;
                        asyncOut->pinnedHost = static_cast<const int *>(abuf.pinned);
                        asyncOut->doneEvent = abuf.ev;
                        asyncOut->contexts = contexts;
                        return {};
                    }
                    // The proposal already ran. Its result must be ready before
                    // retrying the readback on the per-thread stream.
                    FastllmCudaStreamSynchronize(abuf.stream);
                    ranOnDraftStream = true;
                }
            }
            if (!ranOnDraftStream) {
                FastllmCudaGraphScratchGroup scratchGroup(books);
                graph->skipSplitPeerLaunch = dflashSplitPeersLaunched;
                graph->proposal.Run([&] {
                    Data candidateTopK, selectorHidden;
                    computeDraft(candidateTopK, selectorHidden);
                }, true, graphTp ? graph : nullptr);
                graph->skipSplitPeerLaunch = false;
                if (batch == 1 && graph->splitPeerGraphsReady && graph->proposal.exec != nullptr &&
                    !graph->proposal.disabled) {
                    for (size_t r = 1; r < graph->splitPeerDevices.size(); ++r) {
                        const int peer = graph->splitPeerDevices[r];
                        if (peer >= 0 && peer < 8) {
                            auto &rk = graph->ranks.at(peer);
                            dflashSplitPeerExecs[peer] = rk.peerExec;
                            dflashSplitPeerStreams[peer] = rk.peerStream;
                            dflashSplitPeerStartEvs[peer] = rk.peerStartEv;
                            dflashSplitPeerL0DoneEvs[peer] = rk.peerL0DoneEv;
                        }
                    }
                    dflashSplitPeerReady = true;
                }
            }
            if (graphTp && !graph->logged && (graph->proposal.exec || graph->proposal.disabled)) {
                graph->logged = true;
                fprintf(graph->proposal.exec ? stdout : stderr,
                        "[Qwen3.5 DFlash2] full draft CUDA graph %s: batch=%d draft=%d tp=%zu.\n",
                        graph->proposal.exec ? "captured" : "disabled", batch, slots, devices.size());
            }
            if (batchPacket && batchPacket->Submit(results.cudaData)) {
                for (int b = 0; b < batch; ++b) {
                    contexts[b]->batchReadback = graph->readback;
                    contexts[b]->readbackRow = b;
                }
                return std::vector<std::vector<int>>(batch);
            }
            if (asyncOut != nullptr) {
                if (abuf.pinned && abuf.ev &&
                    FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(abuf.pinned, results.cudaData, asyncBytes)) {
                    FastllmCudaEventRecordCurrentThread(abuf.ev);
                    asyncOut->active = true;
                    asyncOut->device = device;
                    asyncOut->batch = batch;
                    asyncOut->slots = slots;
                    asyncOut->topK = dflashSelectorTopK;
                    asyncOut->resultsCuda = results.cudaData;
                    asyncOut->pinnedHost = static_cast<const int *>(abuf.pinned);
                    asyncOut->doneEvent = abuf.ev;
                    asyncOut->contexts = contexts;
                    return {};
                }
            }
            std::vector<int> result(tokenCount + 2 * candidateCount);
            FastllmCudaCopyFromDeviceToHost(result.data(), results.cudaData,
                                            result.size() * sizeof(int));
            std::vector<std::vector<int>> drafts(batch);
            const size_t candidatesPerRequest = size_t(slots) * dflashSelectorTopK;
            for (int b = 0; b < batch; ++b) {
                auto &ctx = *contexts[b];
                drafts[b].assign(result.begin() + b * slots, result.begin() + (b + 1) * slots);
                ctx.proposalTokens = drafts[b];
                const size_t offset = tokenCount + b * candidatesPerRequest;
                ctx.proposalCandidateIds.assign(result.begin() + offset, result.begin() + offset + candidatesPerRequest);
                ctx.proposalCandidateProbs.resize(candidatesPerRequest);
                memcpy(ctx.proposalCandidateProbs.data(), result.data() + offset + candidateCount,
                       candidatesPerRequest * sizeof(float));
            }
            return drafts;
        }
        Data candidateTopK, selectorHidden;
        computeDraft(candidateTopK, selectorHidden);
        selectorHidden.ToDevice(DataDevice::CPU);
        AssertInFastLLM(
            candidateTopK.Count(0) ==
                    (uint64_t)batch * slots * dflashSelectorTopK * 2 &&
            selectorHidden.Count(0) ==
                    (uint64_t)batch * slots * dflashSelectorRank,
            "DFlash batched selector tensor shape mismatch.\n");
        const float *topKData =
            (const float*)candidateTopK.cpuData;
        const float *hiddenData =
            (const float*)selectorHidden.cpuData;
        std::vector<std::vector<int> > drafts(batch);
        for (int b = 0; b < batch; ++b) {
            drafts[b] = SelectDFlashDraftTokens(
                topKData +
                    (size_t)b * slots * dflashSelectorTopK * 2,
                hiddenData + (size_t)b * slots * dflashSelectorRank,
                anchorTokens[b], *generationConfigs[b], *contexts[b]);
        }
        return drafts;
    }


}
