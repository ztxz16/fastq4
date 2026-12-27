#include "core/environment.h"
#include "devices/cuda/linear_policy.cuh"
#include "core/generation.h"
#include "core/pages.h"
#include "core/weights.h"
#include "qwen4_ple_history.h"
#include "devices/cuda/mapped-experts.h"
#include "../../app/pool.h"
#include "qwen_dflash_runtime.h"
#include <climits>
#include <cuda_runtime_api.h>
#include "qwen4_exp.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/qwen4-compact-head.h"
#include "devices/cuda/cuda-gguf-projections.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_tp.h"
#include "qwen4_exp_hybrid.h"
#include "models/qwen4_paged_cache.h"
#include "devices/cpu/alivethreadpool.h"
#include "devices/disk/diskdevice.h"
#include "executor.h"
#include "gguf.h"
#include "json11.hpp"
#include "utils.h"
#include "moe_cache_config.h"
#include "utils/cuda_cache_budget.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/moe-exchange.h"
#include "devices/cuda/cudaworkspace.h"
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/sampling_api.cuh"
#include "cuda-mtp.cuh"
#include "devices/cuda/cuda-moe-policy.h"
#include "devices/cuda/cuda-moe-activation.h"
#include "devices/cuda/cuda-device-scope.h"
#include "devices/cuda/cuda-moe-prefill.h"
#include "devices/cuda/moe-prefetch.h"
#include "multicuda.cuh"
#include "devices/numas/numasdevice.h"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "qwen4_exp_helpers.h"

namespace q4core {
    void Float32ToFloat16(float *, uint16_t *, int);

    namespace {
        constexpr uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;
        constexpr uint64_t kSplitMixM1 = 0xBF58476D1CE4E5B9ULL;
        constexpr uint64_t kSplitMixM2 = 0x94D049BB133111EBULL;
        bool Qwen4EnvFlagEnabled(const char *name, bool fallback = false) {
            const char *value = ::q4core::Environment(name);
            if (value == nullptr || value[0] == '\0') {
                return fallback;
            }
            return std::strcmp(value, "0") != 0 &&
                   std::strcmp(value, "false") != 0 &&
                   std::strcmp(value, "FALSE") != 0 &&
                   std::strcmp(value, "off") != 0 &&
                   std::strcmp(value, "OFF") != 0;
        }

        size_t PleCacheBytes() {
            constexpr size_t defaultBytes = 64u << 20;
            const char *value = Environment("FASTQ4_PLE_CACHE_BYTES");
            if (!value || !*value) return defaultBytes;
            char *end = nullptr;
            const auto bytes = std::strtoll(value, &end, 10);
            if (*end || bytes > INT_MAX) return defaultBytes;
            return bytes > 0 ? size_t(bytes) : 0;
        }

        uint64_t Qwen4SplitMix64(uint64_t value) {
            value += kSplitMixGamma;
            value = ((value ^ (value >> 30)) * kSplitMixM1);
            value = ((value ^ (value >> 27)) * kSplitMixM2);
            return value ^ (value >> 31);
        }

        bool Qwen4IsPrime(int64_t value) {
            if (value < 2) {
                return false;
            }
            if ((value & 1) == 0) {
                return value == 2;
            }
            for (int64_t divisor = 3; divisor * divisor <= value; divisor += 2) {
                if (value % divisor == 0) {
                    return false;
                }
            }
            return true;
        }

        float Qwen4DictFloat(const std::map<std::string, std::string> &dicts,
                             const std::string &key, float defaultValue) {
            auto it = dicts.find(key);
            if (it == dicts.end() || it->second.empty() || it->second == "None") {
                return defaultValue;
            }
            return (float)std::atof(it->second.c_str());
        }

        void Qwen4AddOne(Data &data) {
            // GGUF contains the effective gamma, including HF's +1 offset.
            if (data.dims.empty() || data.isGGUFData) {
                return;
            }
            data.ToDevice(DataDevice::CPU);
            ToDataType(data, DataType::FLOAT32);
            float *values = reinterpret_cast<float *>(data.cpuData);
            for (int i = 0; i < data.Count(0); i++) {
                values[i] += 1.0f;
            }
        }

    }

    std::string Qwen4ExpModel::SelectSpecialWeightDevice(
            const std::string &weightName, int layerId) const {
        if (Qwen4StartsWith(weightName, kQwen4MtpExpertPrefix)) {
            // Parent loading streams CUDA shards without NUMA registration;
            // each rank executes its own shard outside the target expert cache.
            if (threadTpState && threadTpState->mtpGpuExperts) return "cuda";
            if (threadTpOwner && threadTpOwner->mtpGpuExperts)
                return "cuda:" + std::to_string(threadTpOwner->devices[threadTpRank]);
        }
        // The small draft stack runs repeatedly between target windows.
        // Keep its experts beside the draft stack, outside the target's
        // bounded expert cache. A pipeline uses its final GPU; TP uses
        // resident shards selected above.
        if (threadTpState == nullptr && threadTpRank < 0 &&
            Qwen4StartsWith(weightName, kQwen4MtpExpertPrefix) &&
            Qwen4CudaOnlyDeviceMap(deviceMap)) {
            const std::string device = SelectDeviceFromMap(deviceMap, block_cnt, block_cnt);
            if (device == "cuda" || device.compare(0, 5, "cuda:") == 0) {
                std::map<int, int> ratios;
                if (ParseDeviceIds(device, "cuda", ratios).size() <= 1)
                    return device;
            }
        }
        return ModelRuntime::SelectSpecialWeightDevice(weightName, layerId);
    }

    void Qwen4ExpModel::SetNvfp4PrefillMode(Nvfp4PrefillMode mode) {
        ModelRuntime::SetMoeAtype(DataType::DATA_AUTO_NONE);
        nvfp4Prefill = mode;
    }

    void Qwen4ExpModel::SetMoeAtype(DataType type) {
        if (type == DataType::FP4_E2M1) {
            SetNvfp4PrefillMode(Nvfp4PrefillMode::Ordered);
        } else {
            ModelRuntime::SetMoeAtype(type);
            nvfp4Prefill = Nvfp4PrefillMode::Disabled;
        }
    }

    void Qwen4ExpModel::InitParams() {
        // The public checkpoint is multimodal and stores text settings below
        // text_config.  fastq4's common initializer consumes flat keys.
        std::map<std::string, std::string> flattened;
        for (const auto &item : this->weight.dicts) {
            if (!Qwen4StartsWith(item.first, "text_config.")) {
                continue;
            }
            std::string key = item.first.substr(std::strlen("text_config."));
            flattened[key] = item.second;
            if (Qwen4StartsWith(key, "rope_parameters.")) {
                flattened[key.substr(std::strlen("rope_parameters."))] = item.second;
            }
        }
        for (const auto &item : flattened) {
            if (this->weight.dicts.find(item.first) == this->weight.dicts.end()) {
                this->weight.dicts[item.first] = item.second;
            }
        }

        ModelRuntime::InitParams();

        this->num_experts = Qwen4DictInt(weight.dicts, "num_experts", 512);
        this->num_experts_per_tok = Qwen4DictInt(weight.dicts, "num_experts_per_tok", 10);
        this->norm_topk_prob = true;
        this->routed_scaling_factor = Qwen4DictFloat(weight.dicts, "routed_scaling_factor", 1.0f);
        this->num_key_value_heads = Qwen4DictInt(weight.dicts, "num_key_value_heads", 2);
        this->head_dim = Qwen4DictInt(weight.dicts, "head_dim", 256);
        this->num_k_heads = Qwen4DictInt(weight.dicts, "linear_num_key_heads", 16);
        this->num_v_heads = Qwen4DictInt(weight.dicts, "linear_num_value_heads", 48);
        this->head_k_dim = Qwen4DictInt(weight.dicts, "linear_key_head_dim", 128);
        this->head_v_dim = Qwen4DictInt(weight.dicts, "linear_value_head_dim", 128);
        this->linearConvKernel = Qwen4DictInt(weight.dicts, "linear_conv_kernel_dim", 4);
        this->rms_norm_eps = Qwen4DictFloat(weight.dicts, "rms_norm_eps", 1e-6f);
        this->max_positions = Qwen4DictInt(weight.dicts, "max_position_embeddings", 262144);
        this->hcCount = Qwen4DictInt(weight.dicts, "hc_count", 4);
        this->hcLowRank = Qwen4DictInt(weight.dicts, "hc_lowrank", 320);
        this->pleEmbedDim = Qwen4DictInt(weight.dicts, "ple_embed_dim", this->embed_dim);
        this->pleConvKernel = Qwen4DictInt(weight.dicts, "ple_conv_kernel_size", 4);
        this->ngramSize = Qwen4DictInt(weight.dicts, "ngram_size", 3);
        this->headsPerNgram = Qwen4DictInt(weight.dicts, "heads_per_ngram", 8);
        this->ngramHeads = (this->ngramSize - 1) * this->headsPerNgram;
        this->ngramHeadDim = this->pleEmbedDim / this->ngramHeads;
        this->ngramVocabBase = Qwen4DictInt(weight.dicts, "ngram_vocab_size_base", 20000000);
        this->ngramShardCount = Qwen4DictInt(weight.dicts, "split_ngram_parts", 128);
        this->eos_token_id = Qwen4DictInt(weight.dicts, "eos_token_id", 248044);
        this->eosToken = Qwen4DictInt(weight.dicts, "ple_eos_token_id", this->eos_token_id);
        this->pleSeed = Qwen4DictInt(weight.dicts, "seed", 1234);
        this->indexerHeads = Qwen4DictInt(weight.dicts, "indexer_n_heads", 4);
        this->indexerKvHeads = Qwen4DictInt(weight.dicts, "indexer_kv_heads", 1);
        this->indexerHeadDim = Qwen4DictInt(weight.dicts, "indexer_head_dim", 128);
        this->indexerBudget = Qwen4DictInt(weight.dicts, "indexer_budget", 2048);
        this->indexerCompressRatio = Qwen4DictInt(weight.dicts, "indexer_compress_ratio", 4);

        InitThreadTp();
        if (threadTpRank < 0) InitExecutionMode();

        auto parseIntegerArray = [&](const std::string &key,
                                     std::vector<int> &values) {
            auto iterator = this->weight.dicts.find(key);
            if (iterator == this->weight.dicts.end() ||
                iterator->second.empty() || iterator->second[0] != '[') {
                return;
            }
            std::string error;
            const json11::Json array =
                json11::Json::parse(iterator->second, error);
            if (!error.empty() || !array.is_array()) {
                return;
            }
            std::vector<int> parsed;
            for (const auto &item : array.array_items()) {
                parsed.push_back(item.int_value());
            }
            values.swap(parsed);
        };
        parseIntegerArray("mrope_section", this->mropeSections);

        this->visionDepth = Qwen4DictInt(
            weight.dicts, "vision_config.depth", 0);
        this->visionHiddenSize = Qwen4DictInt(
            weight.dicts, "vision_config.hidden_size", 0);
        this->visionNumHeads = Qwen4DictInt(
            weight.dicts, "vision_config.num_heads", 0);
        this->visionIntermediateSize = Qwen4DictInt(
            weight.dicts, "vision_config.intermediate_size", 0);
        this->visionPatchSize = Qwen4DictInt(
            weight.dicts, "vision_config.patch_size", 16);
        this->visionTemporalPatchSize = Qwen4DictInt(
            weight.dicts, "vision_config.temporal_patch_size", 2);
        this->visionSpatialMergeSize = Qwen4DictInt(
            weight.dicts, "vision_config.spatial_merge_size", 2);
        this->visionOutHiddenSize = Qwen4DictInt(
            weight.dicts, "vision_config.out_hidden_size", this->embed_dim);
        this->visionNumPositionEmbeddings = Qwen4DictInt(
            weight.dicts, "vision_config.num_position_embeddings", 0);
        this->visionNumGridPerSide = this->visionNumPositionEmbeddings > 0
            ? (int)(std::sqrt((double)this->visionNumPositionEmbeddings) + 0.5)
            : 0;
        this->visionHeadDim = this->visionNumHeads > 0
            ? this->visionHiddenSize / this->visionNumHeads : 0;
        this->imageTokenId = Qwen4DictInt(
            weight.dicts, "image_token_id", -1);
        this->videoTokenId = Qwen4DictInt(
            weight.dicts, "video_token_id", -1);
        this->visionDeepstackIndexes.clear();
        parseIntegerArray("vision_config.deepstack_visual_indexes",
                          this->visionDeepstackIndexes);

        this->rotary_dim = (int)(this->head_dim *
            Qwen4DictFloat(weight.dicts, "partial_rotary_factor", 0.25f) + 1e-5f);
        if (this->mropeSections.size() != 3 ||
            this->mropeSections[0] + this->mropeSections[1] +
                    this->mropeSections[2] != this->rotary_dim / 2) {
            const int base = this->rotary_dim / 6;
            this->mropeSections = {
                base, base, this->rotary_dim / 2 - base * 2};
        }
        this->rope_base = Qwen4DictFloat(weight.dicts, "rope_theta", 10000000.0f);

        this->linearLayers.assign(this->block_cnt, true);
        for (int layer = 0; layer < this->block_cnt; layer++) {
            this->linearLayers[layer] = ((layer + 1) % 4 != 0);
        }
        auto layerTypesIt = this->weight.dicts.find("layer_types");
        if (layerTypesIt != this->weight.dicts.end()) {
            std::string error;
            json11::Json values = json11::Json::parse(layerTypesIt->second, error);
            if (error.empty() && values.is_array() &&
                values.array_items().size() == (size_t)this->block_cnt) {
                for (int layer = 0; layer < this->block_cnt; layer++) {
                    this->linearLayers[layer] =
                        values.array_items()[layer].string_value() == "linear_attention";
                }
            }
        }
        for (int layer = 0; layer < this->block_cnt; layer++) {
            if (!this->IsLinearAttentionLayer(layer)) {
                this->kvCacheId = layer;
                break;
            }
        }

        // ple_layer_ids are one-indexed.  The released checkpoint has one PLE
        // at decoder layer 2, i.e. C++ layer index 1.
        this->pleLayer = 1;
        auto pleLayersIt = this->weight.dicts.find("ple_layer_ids");
        if (pleLayersIt != this->weight.dicts.end()) {
            std::string error;
            json11::Json values = json11::Json::parse(pleLayersIt->second, error);
            if (error.empty() && values.is_array() && !values.array_items().empty()) {
                this->pleLayer = values.array_items()[0].int_value() - 1;
            }
        }

        Q4Check(this->hcCount > 1 && this->embed_dim > 0,
                        "Qwen4-Exp invalid hyper-connection configuration.");
        Q4Check(this->ngramHeads > 0 &&
                        this->pleEmbedDim % this->ngramHeads == 0,
                        "Qwen4-Exp invalid PLE embedding dimensions.");
        Q4Check(this->num_v_heads % this->num_k_heads == 0,
                        "Qwen4-Exp GDN value heads must be divisible by key heads.");
        Q4Check(this->indexerKvHeads == 1 &&
                        this->indexerBudget % this->indexerCompressRatio == 0,
                        "Qwen4-Exp QSA requires one KV head and a divisible token budget.");

        const float linearInvScale =
            1.0f / std::sqrt((float)this->head_k_dim);
        Data linearInvScaleData(
            DataType::FLOAT32, {this->head_k_dim},
            std::vector<float>(this->head_k_dim, linearInvScale));
        this->linearInvScaleData.CopyFrom(linearInvScaleData);

        const bool ggufModel = weight.dicts["gguf_architecture"] == "qwen4exp";
        if (ggufModel) {
            auto integers = [&](const std::string &name, size_t count) {
                std::string error;
                const auto array = json11::Json::parse(weight.dicts[name], error);
                Q4Check(error.empty() && array.is_array() && array.array_items().size() == count,
                                "Qwen4 GGUF invalid PLE metadata: " + name);
                std::vector<uint64_t> values;
                for (const auto &item : array.array_items()) {
                    const double number = item.number_value();
                    Q4Check(item.is_number() && number >= 0 && number <= 9007199254740991.0 &&
                                    number == std::floor(number), "Qwen4 GGUF PLE integer is not exactly representable.");
                    values.push_back((uint64_t)number);
                }
                return values;
            };
            Q4Check(ngramSize >= 2 && ngramSize <= 3 && pleLayer >= 0 && pleLayer < block_cnt,
                            "Qwen4 GGUF has an unsupported PLE layout.");
            pleMultipliers = integers("ple_layer_multipliers", ngramSize);
            const auto offsets = integers("ple_head_offsets", ngramHeads);
            const auto sizes = integers("ple_head_vocab_sizes", ngramHeads);
            pleHeadOffsets.assign(offsets.begin(), offsets.end());
            pleHeadVocabSizes.assign(sizes.begin(), sizes.end());
            for (int head = 0; head < ngramHeads; head++) {
                Q4Check(sizes[head] > 0 && offsets[head] + sizes[head] <= INT32_MAX,
                                "Qwen4 GGUF PLE head range is invalid.");
            }
        } else {
            // Rebuild HF hash metadata without truncating uint64 multipliers
            // through the int32 parameter representation.
            this->pleMultipliers.clear();
            uint64_t unigramVocab = (uint64_t)Qwen4DictInt(weight.dicts, "vocab_size", 248320);
            uint64_t maxLong = (uint64_t)std::numeric_limits<int64_t>::max();
            uint64_t multiplierMax = maxLong / std::max<uint64_t>(unigramVocab, 1);
            uint64_t halfBound = std::max<uint64_t>(1, multiplierMax / 2);
            uint64_t baseSeed = (uint64_t)this->pleSeed; // PLE index is zero here.
            for (int index = 0; index < this->ngramSize; index++) {
                uint64_t value = baseSeed + kSplitMixGamma * (uint64_t)(index + 1);
                this->pleMultipliers.push_back(
                    2 * (Qwen4SplitMix64(value) % halfBound) + 1);
            }

            this->pleHeadVocabSizes.clear();
            this->pleHeadOffsets.clear();
            int64_t candidate = (int64_t)this->ngramVocabBase - 1;
            int64_t offset = 0;
            for (int head = 0; head < this->ngramHeads; head++) {
                do {
                    candidate++;
                } while (!Qwen4IsPrime(candidate));
                this->pleHeadVocabSizes.push_back(candidate);
                this->pleHeadOffsets.push_back(offset);
                offset += candidate;
            }
        }

        this->weights.clear();
        this->biass.clear();
        this->preparedWeights.store(false, std::memory_order_release);
        this->ggufWeightsRestored = false;
        this->mtpWeightsStatus.store(-1, std::memory_order_release);

        auto mergeGgufIndexer = [&](const std::string &indexer) {
            this->weightMergeRules.push_back(WeightMergeRule({WeightMergeRuleSingle(
                {indexer + "index_q_proj.weight", indexer + "index_k_proj.weight"},
                indexer + "index_qk_proj.weight", std::string("linear"))}));
        };
        for (int layer = 0; layer < this->block_cnt; layer++) {
            if (ggufModel && !IsLinearAttentionLayer(layer)) {
                mergeGgufIndexer(languagePrefix + "layers." + std::to_string(layer) + ".self_attn.indexer.");
            }
            const std::string mlp = languagePrefix + "layers." +
                                    std::to_string(layer) + ".mlp.";
            const std::string sharedGate = mlp + "shared_expert.gate_proj.weight";
            const std::string sharedUp = mlp + "shared_expert.up_proj.weight";
            const std::string sharedGateUp = mlp + "shared_expert.gateup_proj.weight";
            this->weightMergeRules.push_back(WeightMergeRule({
                WeightMergeRuleSingle({sharedGate, sharedUp}, sharedGateUp,
                                      std::string("linearSwiglu"))}));

            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string expertPrefix = mlp + "experts." +
                                                 std::to_string(expert) + ".";
                const std::string gate = expertPrefix + "gate_proj.weight";
                const std::string up = expertPrefix + "up_proj.weight";
                const std::string gateUp = expertPrefix + "gateup_proj.weight";
                const std::string down = expertPrefix + "down_proj.weight";
                this->weightMergeRules.push_back(WeightMergeRule({
                    WeightMergeRuleSingle({gate, up}, gateUp,
                                          std::string("linearSwiglu"))}));
                this->AddSpecialWeight(gateUp, "linearSwiglu", layer);
                this->AddSpecialWeight(down, "linearColumn", layer);
                this->moeLinears.insert(gate);
                this->moeLinears.insert(up);
                this->moeLinears.insert(down);
            }
        }
        if (engineOptions.mtp > 0) {
            if (ggufModel) mergeGgufIndexer("mtp.layers.0.self_attn.indexer.");
            const std::string mlp = "mtp.layers.0.mlp.";
            const std::string sharedGate =
                mlp + "shared_expert.gate_proj.weight";
            const std::string sharedUp =
                mlp + "shared_expert.up_proj.weight";
            this->weightMergeRules.push_back(WeightMergeRule({
                WeightMergeRuleSingle(
                    {sharedGate, sharedUp},
                    mlp + "shared_expert.gateup_proj.weight",
                    std::string("linearSwiglu"))}));
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string expertPrefix = mlp + "experts." +
                    std::to_string(expert) + ".";
                const std::string gate = expertPrefix + "gate_proj.weight";
                const std::string up = expertPrefix + "up_proj.weight";
                const std::string gateUp =
                    expertPrefix + "gateup_proj.weight";
                const std::string down = expertPrefix + "down_proj.weight";
                this->weightMergeRules.push_back(WeightMergeRule({
                    WeightMergeRuleSingle(
                        {gate, up}, gateUp,
                        std::string("linearSwiglu"))}));
                // MTP follows the last target layer's placement policy. This
                // keeps the standard --moe_device behavior while pure CUDA
                // naturally leaves all draft experts on the GPU.
                this->AddSpecialWeight(
                    gateUp, "linearSwiglu", this->block_cnt - 1);
                this->AddSpecialWeight(
                    down, "linearColumn", this->block_cnt - 1);
                this->moeLinears.insert(gate);
                this->moeLinears.insert(up);
                this->moeLinears.insert(down);
            }
        }
        if (weight.dicts.count("dflash.model_path")) {
            dflash = std::make_unique<QwenDFlashRuntime>(*this, engineOptions.block, engineOptions.dspine2);
        }

    }

    std::map<std::string, std::vector<std::pair<std::string, DataType>>>
    Qwen4ExpModel::GetTensorMap(const std::vector<std::string> &tensorNames) {
        std::map<std::string, std::vector<std::pair<std::string, DataType>>> result;
        std::vector<std::string> ordinary;
        const bool compactNvfp4Experts = std::any_of(
            tensorNames.begin(), tensorNames.end(), [](const std::string &name) {
                if (name.find(".mlp.experts.") == std::string::npos) {
                    return false;
                }
                // Scalar safetensors (including weight_scale_2) are omitted
                // from GetSortedItemNames().  The planar block-scale tensor is
                // non-scalar and therefore is the reliable model-map marker.
                return Qwen4EndsWith(name, ".weight_scale") ||
                       Qwen4EndsWith(name, ".weight_scale_2");
            });
        const bool scaledFp8Ple = std::any_of(
            tensorNames.begin(), tensorNames.end(), [](const std::string &name) {
                return name.find(
                    "ple_embedding.ngram_embedding.weight_scale") !=
                    std::string::npos;
            });
        const bool loadMtp = !dflash && engineOptions.mtp > 0;
        if (dflash) result = dflash->MapExternalWeights(tensorNames);
        for (const std::string &name : tensorNames) {
            if (result.count(name)) continue;
            const bool mtpWeight = Qwen4StartsWith(name, "mtp.");
            if (name != "lm_head.weight" &&
                !Qwen4StartsWith(name, languagePrefix) &&
                !Qwen4StartsWith(name, visualPrefix) &&
                !(mtpWeight && loadMtp)) {
                // MTP remains opt-in so normal inference keeps its established
                // memory footprint. Vision weights are loaded when present so
                // the public conditional-generation checkpoint is complete.
                continue;
            }
            if (Qwen4StartsWith(name, visualPrefix)) {
                // ModelOpt explicitly excludes model.visual.* from NVFP4.
                // Keep only matrix weights on fastq4's standard FP16 Linear
                // path; biases, norms and positional embeddings stay FP32,
                // as required by the generic CUDA/CPU operation contracts.
                const bool visualLinear =
                    name == visualPrefix + "patch_embed.proj.weight" ||
                    name.find(".attn.qkv.weight") != std::string::npos ||
                    name.find(".attn.proj.weight") != std::string::npos ||
                    name.find(".mlp.linear_fc1.weight") != std::string::npos ||
                    name.find(".mlp.linear_fc2.weight") != std::string::npos ||
                    name.find(".merger.linear_fc1.weight") != std::string::npos ||
                    name.find(".merger.linear_fc2.weight") != std::string::npos ||
                    (name.find(".deepstack_merger_list.") != std::string::npos &&
                     (Qwen4EndsWith(name, ".linear_fc1.weight") ||
                      Qwen4EndsWith(name, ".linear_fc2.weight")));
                const DataType visualType = visualLinear
                    ? DataType::FLOAT16 : DataType::DATA_AUTO_NONE;
                result[name].push_back({name, visualType});
                continue;
            }
            int packedExpertLayer = -1;
            bool packedExpertIsGate = false;
            if (Qwen4ParsePackedExpertName(name, languagePrefix, block_cnt,
                                           packedExpertLayer, packedExpertIsGate)) {
                if (packedExpertLayer == block_cnt) {
                    // ModelOpt leaves the packed MTP experts in BF16. Keep the
                    // source precision and split the expert axis after loading;
                    // these tensors must not inherit the target's NVFP4 layout.
                    result[name].push_back({name, DataType::BFLOAT16});
                } else {
                    this->moeLinears.insert(name);
                    result[name].push_back({name, DataType::DATA_AUTO_LINEAR});
                }
                continue;
            }
            if (name.find("ple_embedding.layer_multipliers") != std::string::npos ||
                name.find("ple_embedding.ngram_heads_offsets") != std::string::npos ||
                name.find("ple_embedding.ngram_heads_vocab_sizes") != std::string::npos) {
                continue;
            }
            if (name.find("ple_embedding.ngram_embedding.shard_") != std::string::npos &&
                Qwen4EndsWith(name, ".weight")) {
                // Older Qwen4-Exp checkpoints store an unscaled E4M3 payload
                // plus one common scalar.  Official Qwen3.8-Flash-Next NVFP4
                // checkpoints instead keep the large CPU-offloaded PLE table
                // in BF16 and omit that scalar.  Preserve either source
                // representation so the table is neither expanded nor
                // requantized while loading.
                result[name].push_back({
                    name,
                    scaledFp8Ple ? DataType::FP8_E4M3 : DataType::BFLOAT16});
                this->ngramWeights.insert(name);
                continue;
            }
            if (name.find("ple_embedding.ngram_embedding.weight_scale") != std::string::npos) {
                result[name].push_back({name, DataType::FLOAT32});
                continue;
            }
            ordinary.push_back(name);
        }
        auto mapped = ModelRuntime::GetTensorMap(ordinary);
        if (compactNvfp4Experts) {
            PrepareHybridExpertLoad();
            for (auto &source : mapped) {
                for (auto &target : source.second) {
                    if (this->moeLinears.find(target.first) !=
                        this->moeLinears.end()) {
                        target.second =
                            DataType::NVFP4_BLOCK_16_E4M3;
                    }
                }
            }
        }
        result.insert(mapped.begin(), mapped.end());
        return result;
    }

    void Qwen4ExpModel::OnWeightLoaded(
            const std::string &weightName,
            const std::set<std::string> &finishedWeightNames) {
        if (moeExchangeLoad) StageHybridExpert(weightName);
        int packedLayer = -1;
        bool packedIsGate = false;
        const bool isPackedExpert = Qwen4ParsePackedExpertName(
            weightName, languagePrefix, block_cnt, packedLayer, packedIsGate);
        const std::string packedPrefix = isPackedExpert
            ? (packedLayer == block_cnt
                   ? kQwen4MtpExpertPrefix
                   : languagePrefix + "layers." + std::to_string(packedLayer) + ".mlp.experts.")
            : std::string();
        const std::string packedGateName = isPackedExpert ? packedPrefix + "gate_up_proj" : std::string();
        const std::string packedDownName = isPackedExpert ? packedPrefix + "down_proj" : std::string();
        // Streaming TP GPU expert layers are sharded directly from the 3D CPU
        // tensors inside OnWeightLoadGroupFinished without an intermediate CPU unpack.
        if (!isPackedExpert || StreamingThreadTpExpertLayer(weightName) >= 0 ||
            finishedWeightNames.count(packedGateName) == 0 ||
            finishedWeightNames.count(packedDownName) == 0) {
            // TP needs host weights; routed experts have their own placement path.
            if (threadTpState || threadTpRank >= 0 ||
                weightName.find(".mlp.experts.") != std::string::npos ||
                (weightName != "lm_head.weight" &&
                 !Qwen4StartsWith(weightName, languagePrefix) &&
                 !Qwen4StartsWith(weightName, "mtp."))) {
                return;
            }
            // GPU experts can retain their source layout until warmup repacks
            // them. Streaming all dense weights now would overlap those sources
            // and consume the headroom needed by loading and repacking.
            // Keep the host-memory optimization for CPU/NUMA/disk experts.
            for (int i = 0; i < this->block_cnt; ++i) {
                const std::string moeDevice = this->SelectMoeDeviceForLayer(i);
                if (moeDevice == "cuda" || Qwen4StartsWith(moeDevice, "cuda:") ||
                    moeDevice == "multicuda" || Qwen4StartsWith(moeDevice, "multicuda:")) {
                    return;
                }
            }
            auto found = this->weight.weight.find(weightName);
            if (found == this->weight.weight.end()) return;
            Data &data = found->second;
            // Norms, embeddings and PLE metadata still have CPU consumers.
            if (!data.isModelWeight || data.isFake || data.isDiskWeight ||
                data.dataDevice != DataDevice::CPU || data.cpuData == nullptr ||
                data.dims.size() != 2 ||
                this->weight.GetWeightType(weightName) != WeightType::LINEAR) {
                return;
            }
            int layer = this->block_cnt - 1;
            const std::string layersPrefix = languagePrefix + "layers.";
            if (Qwen4StartsWith(weightName, layersPrefix)) {
                const char *start = weightName.c_str() + layersPrefix.size();
                char *end = nullptr;
                const long parsed = std::strtol(start, &end, 10);
                if (end == start || *end != '.' || parsed < 0 ||
                    parsed >= this->block_cnt) return;
                layer = (int)parsed;
            }
            const std::string device = SelectDeviceFromMap(
                this->deviceMap, layer + 1, this->block_cnt);
            if (device != "cuda" && !Qwen4StartsWith(device, "cuda:")) return;
            std::map<int, int> ratios;
            const std::vector<int> devices = ParseDeviceIds(device, "cuda", ratios);
            // ToDevice resolves bare "cuda"; splitting still needs the host source.
            if (devices.size() > 1 || (!devices.empty() &&
                (devices[0] < 0 || devices[0] >= Q4CudaGetDeviceCount()))) return;
            for (const auto &rule : this->weightMergeRules) {
                if (rule.allInputs.count(weightName)) return;
            }
            // Merged outputs also reach this callback. Release their host storage
            // now instead of retaining all dense weights until warmup.
            const int previousDevice = Q4CudaGetDevice();
            // Long-lived weights should not fill the reusable workspace pool.
            // Preserve an explicitly configured model-weight slab.
            if (Q4CudaGetWeightSlabBytes() == 0) data.directMemory = true;
            data.ToDevice(DataDevice::CUDA, devices);
            Q4CudaSetDevice(previousDevice);
            return;
        }
        auto gate = this->weight.weight.find(packedGateName);
        auto down = this->weight.weight.find(packedDownName);
        if (gate == this->weight.weight.end() ||
            down == this->weight.weight.end()) {
            return;
        }
        const Data &gateUp = gate->second;
        const Data &downProj = down->second;
        Q4Check(
            gateUp.dims.size() == 3 && downProj.dims.size() == 3 &&
            this->num_experts > 0 &&
            gateUp.dims[0] == this->num_experts &&
            downProj.dims[0] == this->num_experts &&
            downProj.dims[1] > 0 && downProj.dims[2] > 0 &&
            gateUp.dims[1] == 2 * downProj.dims[2] &&
            gateUp.dims[2] == downProj.dims[1],
            "Qwen4-Exp packed expert shapes are inconsistent.\n");
        for (const Data *source : {&gateUp, &downProj}) {
            Q4Check(
                source->dataDevice == DataDevice::CPU &&
                source->cpuData != nullptr &&
                (source->dataType == DataType::FLOAT16 ||
                 source->dataType == DataType::BFLOAT16 ||
                 source->dataType == DataType::FLOAT32),
                "Qwen4-Exp packed experts require CPU floating-point weights.\n");
        }
        for (int expert = 0; expert < this->num_experts; expert++) {
            for (const Data *source : {&gateUp, &downProj}) {
                const bool isGate = source == &gateUp;
                const std::string name = packedPrefix + std::to_string(expert) +
                    (isGate ? ".gateup_proj.weight" : ".down_proj.weight");
                Q4Check(this->weight.weight.count(name) == 0,
                    "Qwen4-Exp checkpoint mixes packed and separate experts.\n");
                Data &target = this->weight.weight[name];
                target = Data(source->dataType,
                              {source->dims[1], source->dims[2]});
                target.Allocate();
                std::memcpy(target.cpuData,
                            source->cpuData + target.GetBytes() * expert,
                            target.GetBytes());
                target.name = name;
                target.weightType = WeightType::LINEAR;
                target.isModelWeight = true;
                target.CalcWeightSum();
                MoveSpecialWeightToCudaIfNeeded(name, target);
            }
        }
        this->weight.weight.erase(packedGateName);
        this->weight.weight.erase(packedDownName);
    }

    void Qwen4ExpModel::RestoreGdnOutputWeight(Data &out, int tpSize) {
        Q4Check(out.dataDevice == DataDevice::CPU && out.cpuData &&
                        out.dims.size() == 2 && out.dims[1] == num_v_heads * head_v_dim &&
                        tpSize > 0 && num_k_heads % tpSize == 0,
                        "Qwen4 GGUF GDN output projection has an invalid layout.");
        if (out.dataType == DataType::DATA_GGUF_FORMAT && out.ggmlType >= 0 &&
            !out.IsRepacked && ggml_is_quantized((ggml_type)out.ggmlType) &&
            (num_k_heads / tpSize * head_v_dim) %
                std::max(32, (int)ggml_blck_size((ggml_type)out.ggmlType)) == 0) {
            // Preserve complete quantization blocks, including their scales.
            // TP selects an aligned interval within each tiled value group.
            return;
        }
        if (out.dataType != DataType::FLOAT16) {
            std::vector<float> values((size_t)out.dims[0] * out.dims[1]);
            if (out.dataType == DataType::FLOAT32) {
                std::memcpy(values.data(), out.cpuData, values.size() * sizeof(float));
            } else {
                Q4Check(out.dataType == DataType::DATA_GGUF_FORMAT &&
                                out.ggmlType >= 0 && !out.IsRepacked,
                                "Qwen4 GGUF GDN output type cannot be restored.");
                const auto toFloat = ggml_type_to_float((ggml_type)out.ggmlType);
                Q4Check(toFloat != nullptr, "Qwen4 GGUF GDN output type cannot be decoded.");
                toFloat(out.cpuData, values.data(), values.size());
            }
            Data dense(DataType::FLOAT16, out.dims);
            dense.Allocate();
            // Match GGUF's FP16 import conversion for unaligned TP layouts.
            Float32ToFloat16(values.data(), (uint16_t *)dense.cpuData, values.size());
            dense.name = out.name;
            dense.isGGUFData = true;
            out.CopyFrom(dense);
        }
        const int perKey = num_v_heads / num_k_heads;
        const size_t rowBytes = out.dims[1] * sizeof(uint16_t);
        const size_t headBytes = head_v_dim * sizeof(uint16_t);
        std::vector<uint8_t> row(rowBytes);
        for (int r = 0; r < out.dims[0]; r++) {
            uint8_t *source = out.cpuData + r * rowBytes;
            for (int head = 0; head < num_v_heads; head++) {
                const int tiled = (head % perKey) * num_k_heads + head / perKey;
                std::memcpy(row.data() + head * headBytes, source + tiled * headBytes, headBytes);
            }
            std::memcpy(source, row.data(), rowBytes);
        }
    }

    void Qwen4ExpModel::RestoreGgufWeights() {
        if (ggufWeightsRestored || weight.dicts["gguf_architecture"] != "qwen4exp") return;
        // GGUF's GDN value heads are tiled [value-within-group, key-head],
        // while fastq4 uses the HF grouped order. Restore rows once before
        // TP splitting or CUDA upload. Packed output columns stay tiled;
        // RunGdnOutputProjection permutes the much smaller activation.
        const int perKey = num_v_heads / num_k_heads;
        auto restoreRows = [&](Data &data, int offset, int headDim) {
            Q4Check(data.dataDevice == DataDevice::CPU && data.cpuData &&
                            !data.dims.empty() && offset >= 0 &&
                            offset + num_v_heads * headDim <= data.dims[0],
                            "Qwen4 GGUF GDN row layout is invalid.");
            const size_t rowBytes = data.GetBytes() / data.dims[0];
            const size_t headBytes = rowBytes * headDim;
            std::vector<uint8_t> rows(num_v_heads * headBytes);
            for (int head = 0; head < num_v_heads; head++) {
                const int tiled = (head % perKey) * num_k_heads + head / perKey;
                std::memcpy(rows.data() + head * headBytes,
                    data.cpuData + offset * rowBytes + tiled * headBytes, headBytes);
            }
            std::memcpy(data.cpuData + offset * rowBytes, rows.data(), rows.size());
        };
        for (int layer = 0; layer < block_cnt; layer++) {
            const std::string prefix = languagePrefix + "layers." + std::to_string(layer) + ".";
            auto &gate = weight[prefix + "mlp.shared_expert_gate.weight"];
            if (gate.dims.size() == 1) gate.Reshape({1, embed_dim});
            if (layer == pleLayer) {
                Data &conv = weight[prefix + "ple.conv1d.weight"];
                Q4Check(conv.dims.size() == 2 && conv.dims[1] == pleConvKernel,
                                "Qwen4 GGUF PLE convolution has an invalid layout.");
                conv.Reshape({conv.dims[0], 1, conv.dims[1]});
            }
            if (!IsLinearAttentionLayer(layer)) continue;
            const std::string linear = prefix + "linear_attn.";
            auto get = [&](const char *suffix) -> Data & {
                auto it = weight.weight.find(linear + suffix);
                Q4Check(it != weight.weight.end() && it->second.isGGUFData,
                                "Qwen4 GGUF GDN weight is missing: " + linear + suffix);
                return it->second;
            };
            restoreRows(get("in_proj_qkv.weight"), 2 * num_k_heads * head_k_dim, head_v_dim);
            restoreRows(get("in_proj_z.weight"), 0, head_v_dim);
            restoreRows(get("in_proj_a.weight"), 0, 1);
            restoreRows(get("in_proj_b.weight"), 0, 1);
            restoreRows(get("conv1d.weight"), 2 * num_k_heads * head_k_dim, head_v_dim);
            restoreRows(get("dt_bias"), 0, 1);
            Data &a = get("A_log");
            restoreRows(a, 0, 1);
            Q4Check(a.dataType == DataType::FLOAT32, "Qwen4 GGUF ssm_a must be FP32.");
            float *values = reinterpret_cast<float *>(a.cpuData);
            for (uint64_t i = 0; i < a.Count(0); i++) {
                Q4Check(std::isfinite(values[i]) && values[i] < 0,
                                "Qwen4 GGUF ssm_a contains an invalid decay.");
                values[i] = std::log(-values[i]);
            }
            int tpSize = 1;
            if (threadTpState) tpSize = threadTpState->devices.size();
            RestoreGdnOutputWeight(get("out_proj.weight"), tpSize);
        }
        ggufWeightsRestored = true;
    }

    void Qwen4ExpModel::OnModelWeightsLoaded() {
        RestoreGgufWeights();
        // Hybrid GGUF restores the backbone before the parallel MTP reads.
        // Only the final load notification guarantees the projection and gate are ready.
        auto eh = weight.weight.find("mtp.eh_proj.weight");
        if (ggufWeightsRestored && eh != weight.weight.end()) {
            const auto &input = eh->second;
            Q4Check(input.dataType == FLOAT16 && input.cpuData &&
                            input.dims == std::vector<int>({embed_dim, 2 * embed_dim}),
                            "Invalid Qwen4 MTP GGUF input projection.");
            // llama.cpp concatenates the embedding and hidden projections along the input axis.
            const size_t rowBytes = sizeof(uint16_t) * embed_dim;
            int half = 0;
            for (const char *name : {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}) {
                weight.AddEmptyWeight(name, {embed_dim, embed_dim}, FLOAT16);
                Data &out = weight[name];
                out.Allocate();
                for (int row = 0; row < embed_dim; ++row) {
                    memcpy(out.cpuData + row * rowBytes, input.cpuData + (2 * row + half) * rowBytes, rowBytes);
                }
                ++half;
            }
            weight.weight.erase("mtp.eh_proj.weight");
            auto gate = weight.weight.find("mtp.layers.0.mlp.shared_expert_gate.weight");
            if (gate != weight.weight.end() && gate->second.dims.size() == 1)
                gate->second.Reshape({1, embed_dim});
        }
        RestoreQwenGGUFVisionPatch(*this, visualPrefix);
        if (this->ngramDevice != "disk") {
            if (MoeCudaCacheRequested()) {
                PrepareWeights();
            }
            return;
        }

        const std::string embeddingPrefix = languagePrefix + "layers." +
            std::to_string(this->pleLayer) +
            ".ple.ple_embedding.ngram_embedding.";
        int64_t totalRows = 0;
        DataType dataType = DataType::FLOAT32;
        std::vector<DiskWeightPart> parts;
        for (int shardIndex = 0; shardIndex < this->ngramShardCount;
             shardIndex++) {
            const std::string name = embeddingPrefix + "shard_" +
                std::to_string(shardIndex) + ".weight";
            auto it = this->weight.weight.find(name);
            Q4Check(it != this->weight.weight.end(),
                            "Qwen4-Exp disk PLE is missing shard metadata: " +
                                name + "\n");
            const Data &shard = it->second;
            Q4Check(
                shard.isDiskWeight && shard.cpuData == nullptr &&
                    shard.dims.size() == 2 && shard.dims[0] > 0 &&
                    shard.dims[1] == this->ngramHeadDim &&
                    !shard.diskWeightParts.empty(),
                "Qwen4-Exp disk PLE shard has invalid metadata: " + name +
                    "\n");
            if (shardIndex == 0) {
                dataType = shard.dataType;
            } else {
                Q4Check(shard.dataType == dataType,
                                "Qwen4-Exp disk PLE shards have mixed dtypes.\n");
            }
            totalRows += shard.dims[0];
            parts.insert(parts.end(), shard.diskWeightParts.begin(),
                         shard.diskWeightParts.end());
        }
        Q4Check(
            totalRows > 0 && totalRows <= std::numeric_limits<int>::max(),
            "Qwen4-Exp disk PLE table is too large for int32 row indices.\n");
        // Validate before narrowing the hashed row IDs in AppendPLEDiskRows.
        for (int head = 0; head < ngramHeads; ++head) {
            const auto offset = pleHeadOffsets.at(head);
            const auto size = pleHeadVocabSizes.at(head);
            Q4Check(offset >= 0 && size > 0 && offset <= totalRows - size,
                    "Qwen4-Exp PLE head range exceeds the disk table.");
        }

        this->pleNgramDiskWeight.dataType = dataType;
        if (dataType == DataType::DATA_GGUF_FORMAT) {
            const Data &first = weight[embeddingPrefix + "shard_0.weight"];
            Q4Check(ngramShardCount == 1 && first.ggmlTensor,
                            "Qwen4 GGUF requires one contiguous PLE tensor.");
            pleNgramDiskWeight.isGGUFData = true;
            pleNgramDiskWeight.ggmlType = first.ggmlType;
            if (pleNgramDiskWeight.ggmlTensor == nullptr) pleNgramDiskWeight.ggmlTensor = new ggml_tensor();
            *static_cast<ggml_tensor *>(pleNgramDiskWeight.ggmlTensor) =
                *static_cast<ggml_tensor *>(first.ggmlTensor);
        }
        this->pleNgramDiskWeight.UpdateUnitSize();
        this->pleNgramDiskWeight.Resize(
            {(int)totalRows, this->ngramHeadDim});
        this->pleNgramDiskWeight.name = embeddingPrefix + "weight";
        this->pleNgramDiskWeight.isModelWeight = true;
        this->pleNgramDiskWeight.weightType = WeightType::EMBEDDING;
        this->pleNgramDiskWeight.dataDevice = DataDevice::CPU;
        this->pleNgramDiskWeight.isDiskWeight = true;
        this->pleNgramDiskWeight.diskWeightParts = std::move(parts);
        // A zero cache budget still uses the shared reader and batch deduplication.
        const int ioThreads = std::clamp(int(std::thread::hardware_concurrency()), 8, 32);
        pleDiskReader = std::make_shared<DiskEmbeddingRowReader>(
            pleNgramDiskWeight, PleCacheBytes(), ioThreads);
        if (MoeCudaCacheRequested()) {
            PrepareWeights();
        }
    }

    bool Qwen4ExpModel::IsLinearAttentionLayer(int layer) const {
        return layer >= 0 && layer < (int)this->linearLayers.size() &&
               this->linearLayers[layer];
    }

    bool Qwen4ExpModel::HasDFlashDraft() const {
        return dflash || (threadTpOwner && threadTpOwner->hasDFlash);
    }

    size_t Qwen4ExpModel::DiskExpertPoolBytes() const {
        // A real prefill can visit every expert even when a homogeneous
        // warmup visits only a few. One disk layer is live at a time.
        size_t peak = 0;
        for (const auto &layer : weights) {
            size_t live = 0;
            auto account = [&](size_t payload) {
                if (!payload) return;
                constexpr size_t limit = size_t(1) << 38;
                if (payload > limit || fastq4::memory::detail::blockBytes(payload) > limit - live)
                    throw std::length_error("disk expert layer exceeds host pool capacity");
                live += fastq4::memory::detail::blockBytes(payload);
            };
            for (const auto *w : layer) {
                if (!w || !w->isDiskWeight) continue;
                account(w->GetBytes());
                account(w->scales.size() * sizeof(float));
                // PrepareNVFP4LinearScales expands one float per scale block.
                if (w->dataType == NVFP4_BLOCK_16_E4M3 && w->dims.size() == 2 &&
                    w->blockK > 0 && w->blockM > 0) {
                    const size_t rows = (size_t(w->dims[0]) + w->blockK - 1) / w->blockK;
                    const size_t cols = (size_t(w->dims[1]) + w->blockM - 1) / w->blockM;
                    account(rows * cols * sizeof(float));
                }
            }
            peak = std::max(peak, live);
        }
        return peak;
    }

    size_t Qwen4ExpModel::DraftCacheBytes(int chunkRows) const {
        return dflash ? dflash->DFlashCacheBytes(chunkRows) : 0;
    }

    bool Qwen4ExpModel::HasMtpWeights() const {
        if (engineOptions.mtp <= 0) {
            return false;
        }
        const int status = this->mtpWeightsStatus.load(std::memory_order_acquire);
        if (status >= 0) {
            return status != 0;
        }
        const std::vector<std::string> required = {
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.hyper_connection_mixer.hc_norm.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
            "mtp.layers.0.mlp.gate.weight",
            "mtp.layers.0.mlp.shared_expert.gateup_proj.weight",
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            "mtp.layers.0.mlp.shared_expert_gate.weight"
        };
        for (const std::string &name : required) {
            const auto it = this->weight.weight.find(name);
            if (it == this->weight.weight.end() || it->second.dims.empty()) {
                return false;
            }
        }
        const bool hasPackedMtpExperts =
            this->weight.weight.find(kMtpPackedGateName) != this->weight.weight.end() &&
            this->weight.weight.find(kMtpPackedDownName) != this->weight.weight.end();
        if (!hasPackedMtpExperts) {
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string prefix = "mtp.layers.0.mlp.experts." +
                    std::to_string(expert) + ".";
                if (this->weight.weight.find(prefix + "gateup_proj.weight") ==
                        this->weight.weight.end() ||
                    this->weight.weight.find(prefix + "down_proj.weight") ==
                        this->weight.weight.end()) {
                    return false;
                }
            }
        }
        return true;
    }

    void Qwen4ExpModel::InitExecutionMode() {
        std::vector<std::string> placements;
        const std::string fallback = GetExecutor()->GetFirstDeviceType();
        for (int layer = 0; layer < block_cnt; ++layer) {
            auto main = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
            if (main.empty()) main = fallback;
            auto moe = SelectMoeDeviceForLayer(layer);
            placements.push_back(main);
            placements.push_back(moe.empty() ? main : moe);
        }
        const char *requested = ::q4core::Environment("FASTQ4_EXECUTION_MODE");
        executionMode = ResolveExecutionMode(requested, placements);
        std::vector<CudaPrefillStage> stages;
        if (deviceMap.size() > 1 && BuildCudaPrefillStages(deviceMap, block_cnt, stages)) {
            // Single-chunk prefill also transfers hidden states between adjacent stages.
            for (size_t i = 1; i < stages.size(); ++i)
                Q4CudaPeerAccessInit({stages[i - 1].device, stages[i].device});
        }
        std::printf("[fastq4] FASTQ4_EXECUTION_MODE=%s -> %s (Qwen4)\n",
            requested ? requested : "auto", ExecutionModeName(executionMode));
    }

    void Qwen4ExpModel::PrepareMappedEmbedding(const std::vector<int> &devices) {
        if (devices.empty() || embeddingRegistration || GetCudaEmbedding() || GetLowMemMode() ||
            (!GetBackendOptions().cudaGraph && !(threadTpState && engineOptions.dspine2)) ||
            Q4CudaGraphIsCapturingFast()) return;
        const auto name = languagePrefix + "embed_tokens.weight";
        auto found = weight.weight.find(name);
        if (found == weight.weight.end()) return;
        Data &source = found->second;
        if (source.dataDevice != CPU || !source.cpuData || source.multiDeviceData ||
            source.cudaData || source.isFake || source.dims.size() != 2 || source.dims[1] != embed_dim ||
            source.dims[0] <= 0 || source.IsRepacked || source.isDiskWeight) return;
        const bool packed = source.dataType == DATA_GGUF_FORMAT &&
            GGUFSupportsCudaEmbedding((ggml_type)source.ggmlType) &&
            source.dims[1] % ggml_blck_size((ggml_type)source.ggmlType) == 0;
        if (!packed && source.dataType != BFLOAT16 && source.dataType != FLOAT16 &&
            source.dataType != FLOAT32) return;

        CudaDeviceScope restore;
        Q4CudaSetDevice(devices.front());
        // Direct GGUF imports can have packed bytes and no dense strides.
        const size_t bytes = packed ? source.expansionBytes : source.GetBytes();
        if (!bytes) return;
        std::shared_ptr<void> owner;
        if (Q4CudaHostRegister(source.cpuData, bytes)) {
            owner = std::shared_ptr<void>(source.cpuData, Q4CudaHostUnregister);
        } else {
            if (!engineOptions.strict) return;
            // The loader's backing pages may not be registerable. Strict
            // replay needs a stable device pointer before graph capture.
            void *host = nullptr;
            const auto status = cudaHostAlloc(&host, bytes, cudaHostAllocMapped);
            if (status != cudaSuccess) {
                cudaGetLastError();
                throw std::runtime_error(std::string("strict embedding allocation failed: ") +
                                         cudaGetErrorString(status));
            }
            owner = std::shared_ptr<void>(host, [](void *p) { cudaFreeHost(p); });
            std::memcpy(host, source.cpuData, bytes);
            std::fprintf(stderr, "fastq4 strict embedding using mapped copy (%.1f MiB)\n",
                         double(bytes) / 1048576);
        }
        // Validate every alias before publishing any. A failed mapping must
        // leave all ranks on CPU lookup, including on non-UVA systems.
        std::vector<void *> aliases;
        for (int device : devices) {
            Q4CudaSetDevice(device);
            void *alias = Q4CudaHostDevicePointer(owner.get());
            if (!alias || (!threadTpState && !aliases.empty() && alias != aliases.front())) {
                if (engineOptions.strict) throw std::runtime_error("strict embedding device mapping failed");
                return;
            }
            aliases.push_back(alias);
        }
        for (size_t i = 0; i < (threadTpState ? devices.size() : 1); ++i) {
            auto &rank = threadTpState ? *threadTpState->ranks[i] : *this;
            auto &table = rank.weight[name];
            table.weightType = WeightType::EMBEDDING;
            table.lockInCPU = false;
            table.cudaDataBorrowed = true;
            table.mappedHostEmbedding = true;
            table.cudaData = aliases[i];
            table.dataDevice = CUDA;
            table.dataDeviceIds = {devices[i]};
            rank.embeddingRegistration = owner;
        }
        embeddingRegistration = std::move(owner);
        std::printf("[fastq4] Qwen4: CUDA lookup of %.2f MiB host embedding on %zu device(s).\n",
                    bytes / 1048576.0, devices.size());
    }

    void Qwen4ExpModel::PrepareWeights() {
        if (this->preparedWeights.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> guard(this->prepareMutex);
        if (this->preparedWeights.load(std::memory_order_relaxed)) {
            return;
        }

        // The first target GEMV may repack a GGUF vocabulary in place.
        if (dflash && dflash->IsDSpine2() && !threadTpState && threadTpRank < 0 && engineOptions.tp == 1)
            dflash->EnsureBound(*this, Q4CudaGetDevice());
        this->weights.assign(this->block_cnt, {});
        this->biass.assign(this->block_cnt, {});
        this->qsaKeyNormValues.clear();
        for (int layer = 0; layer < this->block_cnt; layer++) {
            this->weights[layer].push_back(nullptr);
            this->weights[layer].push_back(nullptr);
            this->biass[layer].push_back(nullptr);
            this->biass[layer].push_back(nullptr);
            const std::string experts = languagePrefix + "layers." +
                std::to_string(layer) + ".mlp.experts.";
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string prefix = experts + std::to_string(expert) + ".";
                this->weights[layer].push_back(&this->weight[prefix + "gateup_proj.weight"]);
                this->weights[layer].push_back(&this->weight[prefix + "down_proj.weight"]);
                this->biass[layer].push_back(nullptr);
                this->biass[layer].push_back(nullptr);
            }

            for (const std::string &connection : {
                     "attn_hyper_connection", "mlp_hyper_connection"}) {
                const std::string connectionPrefix =
                    languagePrefix + "layers." + std::to_string(layer) +
                    "." + connection + ".";
                Qwen4AddOne(this->weight[
                    connectionPrefix + "hc_norm.weight"]);
            }
            if (!this->IsLinearAttentionLayer(layer)) {
                const std::string attention = languagePrefix + "layers." +
                    std::to_string(layer) + ".self_attn.";
                Qwen4AddOne(this->weight[attention + "q_norm.weight"]);
                Qwen4AddOne(this->weight[attention + "k_norm.weight"]);
                Qwen4AddOne(this->weight[attention + "indexer.q_layernorm.weight"]);
                Data &indexKeyNorm = this->weight[
                    attention + "indexer.k_layernorm.weight"];
                Qwen4AddOne(indexKeyNorm);
                Q4Check(
                    indexKeyNorm.dataType == DataType::FLOAT32 &&
                    indexKeyNorm.dataDevice == DataDevice::CPU &&
                    indexKeyNorm.cpuData != nullptr &&
                    indexKeyNorm.Count(0) == (uint64_t)this->indexerHeadDim,
                    "Qwen4-Exp indexer key norm has an invalid shape.");
                const float *values =
                    reinterpret_cast<const float *>(indexKeyNorm.cpuData);
                this->qsaKeyNormValues[layer].assign(
                    values, values + this->indexerHeadDim);
            }
            if (layer == this->pleLayer) {
                const std::string ple = languagePrefix + "layers." +
                    std::to_string(layer) + ".ple.";
                Qwen4AddOne(this->weight[ple + "norm_key.weight"]);
                Qwen4AddOne(this->weight[ple + "norm_query.weight"]);
                Qwen4AddOne(this->weight[ple + "norm_conv.weight"]);
            }
        }
        Qwen4AddOne(this->weight[languagePrefix +
            "hyper_connection_mixer.hc_norm.weight"]);
        this->mtpMoeWeights.clear();
        this->mtpMoeBiass.clear();
        const bool hasMtpWeights = HasMtpWeights();
        if (hasMtpWeights) {
            for (const std::string &name : {
                     "mtp.pre_fc_norm_embedding.weight",
                     "mtp.pre_fc_norm_hidden.weight",
                     "mtp.hyper_connection_mixer.hc_norm.weight",
                     "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                     "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
                     "mtp.layers.0.self_attn.q_norm.weight",
                     "mtp.layers.0.self_attn.k_norm.weight",
                     "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
                     "mtp.layers.0.self_attn.indexer.k_layernorm.weight"}) {
                Qwen4AddOne(this->weight[name]);
            }
            Data &mtpIndexKeyNorm = this->weight[
                "mtp.layers.0.self_attn.indexer.k_layernorm.weight"];
            Q4Check(
                mtpIndexKeyNorm.dataType == DataType::FLOAT32 &&
                mtpIndexKeyNorm.dataDevice == DataDevice::CPU &&
                mtpIndexKeyNorm.cpuData != nullptr &&
                mtpIndexKeyNorm.Count(0) ==
                    (uint64_t)this->indexerHeadDim,
                "Qwen4-Exp MTP indexer key norm has an invalid shape.");
            const float *mtpNormValues = reinterpret_cast<const float *>(
                mtpIndexKeyNorm.cpuData);
            this->qsaKeyNormValues[this->block_cnt].assign(
                mtpNormValues, mtpNormValues + this->indexerHeadDim);

            this->mtpMoeWeights.assign(2, nullptr);
            this->mtpMoeBiass.assign(2, nullptr);
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string prefix =
                    "mtp.layers.0.mlp.experts." +
                    std::to_string(expert) + ".";
                this->mtpMoeWeights.push_back(
                    &this->weight[prefix + "gateup_proj.weight"]);
                this->mtpMoeWeights.push_back(
                    &this->weight[prefix + "down_proj.weight"]);
                this->mtpMoeBiass.push_back(nullptr);
                this->mtpMoeBiass.push_back(nullptr);
            }
        }
        this->mtpWeightsStatus.store(hasMtpWeights ? 1 : 0, std::memory_order_release);
        PrepareMoEExecutionPlans();
        PrepareHybridExperts(hasMtpWeights);
        if (!threadTpState && threadTpRank < 0 && !GetCudaEmbedding() && !deviceMap.empty() &&
            Qwen4CudaOnlyDeviceMap(deviceMap)) {
            std::vector<int> devices;
            for (const auto &entry : deviceMap) {
                if (entry.second <= 0) continue;
                std::map<int, int> ratios;
                auto ids = ParseDeviceIds(entry.first, "cuda", ratios);
                devices.insert(devices.end(), ids.begin(), ids.end());
            }
            PrepareMappedEmbedding(devices);
        }
        this->preparedWeights.store(true, std::memory_order_release);
    }

    void Qwen4ExpModel::PrepareMtpDraftSubsetHead() {
        if (mtpDraftSubsetAttempted) return;
        const char *path = ::q4core::Environment("FASTQ4_MTP_DRAFT_VOCAB");
        if (!path || !*path) return;
        std::lock_guard<std::mutex> guard(prepareMutex);
        if (mtpDraftSubsetAttempted) return;
        auto require = [](bool ok, const char *message) {
            if (!ok) throw std::runtime_error(message);
        };
        Data &head = weight["lm_head.weight"];
        const bool prepareTp = threadTpState != nullptr && threadTpRank < 0;
        require(head.dataType == DATA_GGUF_FORMAT &&
            (head.ggmlType == GGML_TYPE_Q8_0 || head.ggmlType == GGML_TYPE_Q6_K) &&
            !head.IsRepacked && head.dims.size() == 2 &&
            ((prepareTp && head.cpuData) || (head.dataDevice == CUDA && head.cudaData)) &&
            !head.multiDeviceData,
            "MTP draft vocabulary requires a canonical Q8_0 or Q6_K head before TP sharding.");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto bytes = file ? file.tellg() : std::streampos(-1);
        require(bytes > 0 && size_t(bytes) % sizeof(int32_t) == 0 &&
            size_t(bytes) / sizeof(int32_t) <= size_t(head.dims[0]),
            "Invalid MTP draft vocabulary file; expected little-endian int32 token ids.");
        std::vector<int32_t> ids(size_t(bytes) / sizeof(int32_t));
        file.seekg(0);
        file.read(reinterpret_cast<char *>(ids.data()), size_t(bytes));
        require(bool(file), "Failed to read MTP draft vocabulary.");
        std::vector<bool> seen(head.dims[0], false);
        for (int id : ids) {
            require(id >= 0 && id < head.dims[0] && !seen[id],
                "MTP draft vocabulary contains an invalid or duplicate token id.");
            seen[id] = true;
        }
        const size_t rowBytes = ggml_row_size(static_cast<ggml_type>(head.ggmlType), head.dims[1]);
        require(head.GetBytes() == rowBytes * head.dims[0], "MTP head row layout mismatch.");
        // Requantize only the selected draft rows, before the first verifier
        // can repack the target in place. Never materialize a second shortlist.
        bool nvfp4 = false;
        const char *quant = ::q4core::Environment("FASTQ4_DRAFT_QUANT");
        if (!prepareTp && head.dataDeviceIds.size() == 1 && quant &&
            (!std::strcmp(quant, "nvfp4_head") || !std::strcmp(quant, "nvfp4"))) {
            Qwen4CudaDeviceGuard guard(head.dataDeviceIds);
            if (Q4CudaMarlinNVFP4Supported(int(ids.size()), head.dims[1])) {
                nvfp4 = Q4CudaQuantizeLinearWeightNVFP4Block16Rows(head, mtpDraftSubsetHead, ids);
                if (!nvfp4) {
                    // A failed conversion can leave an empty CUDA destination.
                    mtpDraftSubsetHead.FreeSpace();
                    mtpDraftSubsetHead.dataDevice = CPU;
                    mtpDraftSubsetHead.dataDeviceIds.clear();
                    mtpDraftSubsetHead.blockK = mtpDraftSubsetHead.blockM = -1;
                }
            }
        }
        std::vector<uint8_t> source;
        const uint8_t *canonical = head.cpuData;
        if (!nvfp4 && !canonical) {
            source.resize(head.GetBytes());
            Q4CudaCopyFromDeviceToHost(source.data(), head.cudaData, source.size());
            canonical = source.data();
        }
        auto prepare = [&](Qwen4ExpModel &model, int first, int end,
                           const std::vector<int> &devices) {
            auto &subset = model.mtpDraftSubsetHead;
            if (!nvfp4) {
                subset.dataType = DATA_GGUF_FORMAT;
                subset.ggmlType = head.ggmlType;
                subset.isGGUFData = true;
                subset.Resize({end - first, head.dims[1]});
                subset.Allocate(false);
                for (int row = first; row < end; ++row)
                    std::memcpy(subset.cpuData + size_t(row - first) * rowBytes,
                        canonical + size_t(ids[row]) * rowBytes, rowBytes);
            }
            subset.name = "lm_head.weight.mtp_draft_subset";
            subset.weightType = WeightType::LINEAR;
            subset.isModelWeight = true;
            if (!nvfp4) subset.ToDevice(CUDA, devices);
            model.mtpDraftSubsetIds.assign(ids.begin() + first, ids.begin() + end);
            model.mtpDraftSubsetOffset = first;
            model.mtpDraftSubsetAttempted = true;
        };
        auto prepareRows = [&](Data &map, const std::vector<int> &devices) {
            // Rank zero samples in target token order. Unlisted entries have
            // zero proposal mass. The verifier always keeps its original head.
            map.dataType = INT32;
            map.Resize({head.dims[0]});
            map.Allocate(false);
            auto *rows = reinterpret_cast<int *>(map.cpuData);
            std::fill_n(rows, head.dims[0], -1);
            for (int i = 0; i < int(ids.size()); ++i) rows[ids[i]] = i;
            map.ToDevice(CUDA, devices);
        };
        if (prepareTp) {
            auto &tp = *threadTpState;
            // Keep nonempty, 256-row-aligned shards for the TopK reduction.
            // A tiny subset safely retains the full-vocabulary TP path.
            if (ids.size() / 256 < tp.ranks.size()) {
                for (auto &rank : tp.ranks) rank->mtpDraftSubsetAttempted = true;
                mtpDraftSubsetAttempted = true;
                std::fprintf(stderr, "[Qwen4-Exp MTP] draft vocabulary too small for TP; retaining full head.\n");
                return;
            }
            Qwen4CudaDeviceGuard deviceGuard;
            for (int rank = 0; rank < (int)tp.ranks.size(); ++rank) {
                auto range = qwen4_tp::VocabRange(ids.size(), tp.ranks.size(), rank);
                prepare(*tp.ranks[rank], range.first, range.second, {tp.devices[rank]});
            }
            tp.draftVocabSize = int(ids.size());
            prepareRows(tp.ranks.front()->mtpDraftSubsetRows, {tp.devices.front()});
        } else {
            prepareRows(mtpDraftSubsetRows, head.dataDeviceIds);
            prepare(*this, 0, ids.size(), head.dataDeviceIds);
        }
        mtpDraftSubsetAttempted = true;
        const size_t bytesUsed = nvfp4 ? mtpDraftSubsetHead.GetBytes() : ids.size() * rowBytes;
        std::fprintf(stderr, "[Qwen4-Exp MTP] draft vocabulary %zu/%d, %s, %.2f MiB total, %zu rank(s); full target head retained.\n",
            ids.size(), head.dims[0], nvfp4 ? "NVFP4" : "GGUF", bytesUsed / 1048576.0,
            prepareTp ? threadTpState->ranks.size() : size_t(1));
    }

    void Qwen4ExpModel::PrepareMtpDraftLmHeadWeight() {
        if (this->mtpDraftLmHeadReady || this->mtpDraftLmHeadAttempted) {
            return;
        }
        std::lock_guard<std::mutex> guard(this->prepareMutex);
        if (this->mtpDraftLmHeadReady || this->mtpDraftLmHeadAttempted) {
            return;
        }
        // We get here after the target head has run at least once, so the
        // executor has already placed a pure-CUDA lm_head on its final GPU.
        // Delay quantization until now rather than inspecting the still-lazy
        // model weight during PrepareWeights().
        mtpDraftLmHeadAttempted = true;
        Data &lmHead = weight["lm_head.weight"];
        if (lmHead.dataDevice != CUDA || !lmHead.cudaData || lmHead.dims.size() != 2 ||
            (lmHead.dataType != FLOAT16 && lmHead.dataType != BFLOAT16) ||
            lmHead.dataDeviceIds.empty() || qwen4::IsCompactHead(lmHead)) return;

        bool useNvfp4;
        {
            CudaDeviceScope guard(lmHead.dataDeviceIds);
            if (engineOptions.allowsTp2Mtp3Fusion() && threadTpRank >= 0 && threadTpOwner &&
                !threadTpOwner->hybrid.hostMoe && !dflash && dataType == FLOAT16 &&
                lmHead.dataType == FLOAT16 && lmHead.dims[0] == 124160 && lmHead.dims[1] == 2048 &&
                !weights.empty() && weights[0].size() > 2 && weights[0][2] &&
                weights[0][2]->dataType == FP8_E4M3 && Q4CudaRuntimeArch() == 70) {
                // Share the verifier shard even if in-place packing is disabled or declined.
                if (threadTpOwner->parallelPrefill)
                    qwen4::PrewarmVoltaMtpHead(lmHead, lmHead.dataDeviceIds.front());
                return;
            }
            useNvfp4 = Q4CudaMarlinNVFP4Supported(lmHead.dims[0], lmHead.dims[1]);
        }
        if ((!useNvfp4 && !Qwen4EnvFlagEnabled("FASTQ4_MTP_FP8_DRAFT_HEAD", true)) ||
            lmHead.dims[1] % (useNvfp4 ? 16 : 128) != 0) return;
        const bool quantized = useNvfp4
            ? Q4CudaQuantizeLinearWeightNVFP4Block16(
                  lmHead, this->mtpDraftLmHeadWeight)
            : Q4CudaQuantizeLinearWeightFP8E4M3Block128(
                  lmHead, this->mtpDraftLmHeadWeight);
        if (!quantized) {
            return;
        }
        this->mtpDraftLmHeadWeight.name =
            lmHead.name + (useNvfp4
                ? ".mtp_draft_nvfp4" : ".mtp_draft_fp8");
        this->mtpDraftLmHeadWeight.weightType = WeightType::LINEAR;
        this->mtpDraftLmHeadWeight.isModelWeight = true;
        this->mtpDraftLmHeadReady = true;
        std::printf(
            "[Qwen4-Exp MTP] %s draft lm_head prepared "
            "(source retained: %.2f GB, extra quantized copy: %.2f GB).\n",
            useNvfp4 ? "NVFP4" : "FP8",
            lmHead.GetBytes() / 1.0e9,
            this->mtpDraftLmHeadWeight.GetBytes() / 1.0e9);
        std::fflush(stdout);
    }

    void Qwen4ExpModel::ProjectMtpDraftLogits(Data &hidden, bool useSubset, Data &logits) {
        Data &head = useSubset ? mtpDraftSubsetHead :
            mtpDraftLmHeadReady ? mtpDraftLmHeadWeight : weight["lm_head.weight"];
        if (!useSubset && qwen4::TryBlockFp8Projection(hidden, head, logits, true)) return;
        Data halfInput, projected;
        Data *input = &hidden;
        if ((useSubset && head.dataType == NVFP4_BLOCK_16 && hidden.dataType != FLOAT16) ||
            (!useSubset && mtpDraftLmHeadReady && hidden.dataType == FLOAT32)) {
            ToDataType(hidden, halfInput, FLOAT16);
            input = &halfInput;
        }
        Linear(*input, head, Data(), projected);
        ToDataType(projected, logits, FLOAT32);
    }

} // namespace q4core
