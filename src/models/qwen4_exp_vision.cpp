#include "core/environment.h"
#include "core/generation.h"
#include "core/pages.h"
#include "core/weights.h"
#include "../../app/memory.h"
#include "qwen_dflash_runtime.h"
#include <climits>
#include "qwen4_exp.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_tp.h"
#include "models/qwen4_paged_cache.h"
#include "devices/cpu/alivethreadpool.h"
#include "devices/disk/diskdevice.h"
#include "executor.h"
#include "gguf.h"
#include "json11.hpp"
#include "utils.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/cuda-vision.h"
#include "devices/cuda/cuda-device-scope.h"
#include "multicuda.cuh"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "qwen4_exp_helpers.h"

#include "qwen4_exp_transfer.h"

namespace q4core {
    static inline int Qwen4ClampInt(int value, int low, int high) {
        return std::max(low, std::min(value, high));
    }

    static float Qwen4BicubicWeight(float x) {
        const float a = -0.75f;
        x = std::fabs(x);
        if (x <= 1.0f) {
            return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
        }
        if (x < 2.0f) {
            return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
        }
        return 0.0f;
    }

    static void Qwen4ResizeRgbFrameBicubic(
            const float *source, int sourceHeight, int sourceWidth,
            int targetHeight, int targetWidth, std::vector<float> &target) {
        target.resize((size_t)targetHeight * targetWidth * 3);
        if (sourceHeight == targetHeight && sourceWidth == targetWidth) {
            std::memcpy(target.data(), source,
                        (size_t)sourceHeight * sourceWidth * 3 * sizeof(float));
            return;
        }
        const float scaleY = (float)sourceHeight / targetHeight;
        const float scaleX = (float)sourceWidth / targetWidth;
        for (int y = 0; y < targetHeight; y++) {
            const float sourceY = ((float)y + 0.5f) * scaleY - 0.5f;
            const int baseY = (int)std::floor(sourceY);
            float weightsY[4];
            int indicesY[4];
            for (int offset = 0; offset < 4; offset++) {
                indicesY[offset] = Qwen4ClampInt(
                    baseY + offset - 1, 0, sourceHeight - 1);
                weightsY[offset] = Qwen4BicubicWeight(
                    sourceY - (float)(baseY + offset - 1));
            }
            for (int x = 0; x < targetWidth; x++) {
                const float sourceX = ((float)x + 0.5f) * scaleX - 0.5f;
                const int baseX = (int)std::floor(sourceX);
                float weightsX[4];
                int indicesX[4];
                for (int offset = 0; offset < 4; offset++) {
                    indicesX[offset] = Qwen4ClampInt(
                        baseX + offset - 1, 0, sourceWidth - 1);
                    weightsX[offset] = Qwen4BicubicWeight(
                        sourceX - (float)(baseX + offset - 1));
                }
                float pixel[3] = {0.0f, 0.0f, 0.0f};
                for (int ky = 0; ky < 4; ky++) {
                    for (int kx = 0; kx < 4; kx++) {
                        const float weight = weightsY[ky] * weightsX[kx];
                        const float *sourcePixel = source +
                            ((size_t)indicesY[ky] * sourceWidth +
                             indicesX[kx]) * 3;
                        for (int channel = 0; channel < 3; channel++) {
                            pixel[channel] += sourcePixel[channel] * weight;
                        }
                    }
                }
                float *targetPixel = target.data() +
                    ((size_t)y * targetWidth + x) * 3;
                for (int channel = 0; channel < 3; channel++) {
                    targetPixel[channel] = std::max(
                        0.0f, std::min(255.0f, pixel[channel]));
                }
            }
        }
    }

    static void Qwen4BuildVisionPatches(
            const float *rawData, int sourceFrames,
            int sourceHeight, int sourceWidth,
            int gridT, int gridH, int gridW,
            int patchSize, int temporalPatchSize, int mergeSize,
            const std::vector<float> &imageMean,
            const std::vector<float> &imageStd,
            std::vector<float> &patches,
            std::vector<float> &positionH,
            std::vector<float> &positionW) {
        Q4Check(
            sourceFrames > 0 && sourceHeight > 0 && sourceWidth > 0,
            "Qwen4-Exp raw media shape is invalid.");
        Q4Check(gridT > 0 && gridH > 0 && gridW > 0,
                        "Qwen4-Exp grid_thw must be positive.");
        Q4Check(
            gridH % mergeSize == 0 && gridW % mergeSize == 0,
            "Qwen4-Exp vision grid must be divisible by spatial_merge_size.");
        Q4Check(
            gridT == (sourceFrames + temporalPatchSize - 1) /
                         temporalPatchSize,
            "Qwen4-Exp grid_thw does not match the sampled frame count.");

        const int targetHeight = gridH * patchSize;
        const int targetWidth = gridW * patchSize;
        std::vector<float> resizedFrames(
            (size_t)sourceFrames * targetHeight * targetWidth * 3);
        for (int frame = 0; frame < sourceFrames; frame++) {
            std::vector<float> resized;
            Qwen4ResizeRgbFrameBicubic(
                rawData + (size_t)frame * sourceHeight * sourceWidth * 3,
                sourceHeight, sourceWidth, targetHeight, targetWidth, resized);
            std::memcpy(
                resizedFrames.data() +
                    (size_t)frame * targetHeight * targetWidth * 3,
                resized.data(),
                (size_t)targetHeight * targetWidth * 3 * sizeof(float));
        }

        const int patchDim =
            3 * temporalPatchSize * patchSize * patchSize;
        const int patchCount = gridT * gridH * gridW;
        patches.clear();
        positionH.clear();
        positionW.clear();
        patches.reserve((size_t)patchCount * patchDim);
        positionH.reserve(patchCount);
        positionW.reserve(patchCount);

        const int blockHeight = gridH / mergeSize;
        const int blockWidth = gridW / mergeSize;
        for (int time = 0; time < gridT; time++) {
            for (int blockH = 0; blockH < blockHeight; blockH++) {
                for (int blockW = 0; blockW < blockWidth; blockW++) {
                    for (int mergeH = 0; mergeH < mergeSize; mergeH++) {
                        for (int mergeW = 0; mergeW < mergeSize; mergeW++) {
                            const int patchH = blockH * mergeSize + mergeH;
                            const int patchW = blockW * mergeSize + mergeW;
                            positionH.push_back((float)patchH);
                            positionW.push_back((float)patchW);
                            for (int channel = 0; channel < 3; channel++) {
                                for (int temporal = 0;
                                     temporal < temporalPatchSize; temporal++) {
                                    const int sourceFrame = std::min(
                                        time * temporalPatchSize + temporal,
                                        sourceFrames - 1);
                                    const float *frame = resizedFrames.data() +
                                        (size_t)sourceFrame * targetHeight *
                                            targetWidth * 3;
                                    for (int y = 0; y < patchSize; y++) {
                                        for (int x = 0; x < patchSize; x++) {
                                            const float pixel = frame[
                                                ((size_t)(patchH * patchSize + y) *
                                                     targetWidth +
                                                 patchW * patchSize + x) * 3 +
                                                channel];
                                            patches.push_back(
                                                (pixel / 255.0f -
                                                 imageMean[channel]) /
                                                imageStd[channel]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    static void Qwen4BuildInterpolatedPositionEmbedding(
            const float *embeddingWeight, int hiddenSize,
            int gridPerSide, int gridT, int gridH, int gridW,
            int mergeSize, std::vector<float> &output) {
        Q4Check(
            gridH % mergeSize == 0 && gridW % mergeSize == 0,
            "Qwen4-Exp position interpolation needs merged grid alignment.");
        std::vector<float> heightIndices(gridH);
        std::vector<float> widthIndices(gridW);
        for (int index = 0; index < gridH; index++) {
            heightIndices[index] = gridH > 1
                ? (float)index * (gridPerSide - 1) / (gridH - 1) : 0.0f;
        }
        for (int index = 0; index < gridW; index++) {
            widthIndices[index] = gridW > 1
                ? (float)index * (gridPerSide - 1) / (gridW - 1) : 0.0f;
        }

        std::vector<float> spatial(
            (size_t)gridH * gridW * hiddenSize, 0.0f);
        for (int height = 0; height < gridH; height++) {
            const int lowH = (int)std::floor(heightIndices[height]);
            const int highH = std::min(lowH + 1, gridPerSide - 1);
            const float fractionH = heightIndices[height] - lowH;
            for (int width = 0; width < gridW; width++) {
                const int lowW = (int)std::floor(widthIndices[width]);
                const int highW = std::min(lowW + 1, gridPerSide - 1);
                const float fractionW = widthIndices[width] - lowW;
                const float highHigh = fractionH * fractionW;
                const float highLow = fractionH - highHigh;
                const float lowHigh = fractionW - highHigh;
                const float lowLow = 1.0f - fractionH - lowHigh;
                const float *v00 = embeddingWeight +
                    ((size_t)lowH * gridPerSide + lowW) * hiddenSize;
                const float *v01 = embeddingWeight +
                    ((size_t)lowH * gridPerSide + highW) * hiddenSize;
                const float *v10 = embeddingWeight +
                    ((size_t)highH * gridPerSide + lowW) * hiddenSize;
                const float *v11 = embeddingWeight +
                    ((size_t)highH * gridPerSide + highW) * hiddenSize;
                float *destination = spatial.data() +
                    ((size_t)height * gridW + width) * hiddenSize;
                for (int column = 0; column < hiddenSize; column++) {
                    destination[column] =
                        v00[column] * lowLow + v01[column] * lowHigh +
                        v10[column] * highLow + v11[column] * highHigh;
                }
            }
        }

        output.clear();
        output.reserve((size_t)gridT * gridH * gridW * hiddenSize);
        for (int time = 0; time < gridT; time++) {
            (void)time;
            for (int blockH = 0; blockH < gridH / mergeSize; blockH++) {
                for (int blockW = 0; blockW < gridW / mergeSize; blockW++) {
                    for (int mergeH = 0; mergeH < mergeSize; mergeH++) {
                        for (int mergeW = 0; mergeW < mergeSize; mergeW++) {
                            const int height = blockH * mergeSize + mergeH;
                            const int width = blockW * mergeSize + mergeW;
                            const float *source = spatial.data() +
                                ((size_t)height * gridW + width) * hiddenSize;
                            output.insert(output.end(), source,
                                          source + hiddenSize);
                        }
                    }
                }
            }
        }
    }

    namespace {
        constexpr int visionMlpChunkRows = 2048;

        std::string VisionDeviceSetting() {
            const char *device = ::q4core::Environment("FASTQ4_QWEN4_VISION_DEVICE");
            return device && *device ? device : "auto";
        }
    }

    size_t Qwen4ExpModel::VisionWorkspaceBytes(int patches, bool primaryRank) const {
        int ranks = 1;
        if (threadTpState && !threadTpState->visionRanks.empty()) ranks = threadTpState->devices.size();
        return EstimateVisionWorkspace(patches, visionHiddenSize, visionNumHeads, visionIntermediateSize,
            visionPatchSize, visionTemporalPatchSize, dataType == FLOAT32, ranks, primaryRank);
    }

    size_t Qwen4ExpModel::EstimateVisionWorkspace(int patches, int visionHiddenSize, int visionNumHeads,
            int visionIntermediateSize, int visionPatchSize, int visionTemporalPatchSize, bool fp32,
            int ranks, bool primaryRank) {
        if (patches <= 0 || visionHiddenSize <= 0 || visionNumHeads <= 0 || visionIntermediateSize <= 0 ||
            visionPatchSize <= 0 || visionTemporalPatchSize <= 0 || ranks <= 0 ||
            visionHiddenSize % visionNumHeads || visionNumHeads % ranks || visionIntermediateSize % ranks) return 0;
        constexpr size_t slab = 16ULL << 20;
        const size_t rows = patches;
        const size_t element = fp32 ? 4 : 2;
        const size_t hidden = rows * visionHiddenSize * element;
        // The residual and reduced FP32 projection stay full-width. Packed QKV,
        // padded attention tiles and MLP activations follow the local shard.
        size_t attnHidden = ranks == 1 ? 12 * hidden : 4 * hidden + 10 * hidden / ranks;
        if (ranks > 1 && !fp32 && visionHiddenSize / visionNumHeads == 72) {
            const size_t localHeads = visionNumHeads / ranks;
            const size_t staged = std::min(rows * localHeads,
                    std::max<size_t>(rows, Q4VisionAttentionHeadRows));
            // Full residual, FP32 partial and allocator slack; local QKV + output.
            // Four padded tiles cover Q, K, V and the attention result.
            // Rank zero retains the patch projection across attention. Allow a full
            // additional half-width buffer for fragmentation around this long-lived allocation.
            const size_t fullWidth = primaryRank ? 3 * hidden : 2 * hidden + hidden / 2;
            attnHidden = fullWidth + 4 * hidden / ranks + 4 * staged * 128 * element;
        }
        const size_t attention = attnHidden + std::min<size_t>(32ULL << 20, rows * rows * 2);
        const size_t mlp = 4 * hidden + std::min<size_t>(rows, visionMlpChunkRows) * (visionIntermediateSize / ranks) * 12;
        const size_t pixels = rows * 3 * visionTemporalPatchSize * visionPatchSize * visionPatchSize * (4 + element);
        return (std::max({attention, mlp, primaryRank ? pixels + hidden : size_t(0)}) + 2 * slab - 1) / slab * slab;
    }

    void Qwen4ExpModel::WarmVisionCudaWeights(int device) {
        if (visionCudaWarmed) return;
        Qwen4CudaDeviceGuard guard({device});
        // Trigger persistent uploads and lazy weight conversions outside the scratch arena.
        const int merge = visionSpatialMergeSize;
        Data pixels(FLOAT32, {merge * visionPatchSize, merge * visionPatchSize, 3});
        pixels.Allocate();
        std::fill_n((float *)pixels.cpuData, pixels.Count(0), 0.5f);
        Data grid(FLOAT32, {1, 3}, {1.f, (float)merge, (float)merge}), features;
        std::vector<std::vector<int>> grids;
        EncodeVisualItems({&pixels}, &grid, false, features, grids, nullptr, 0, true);
        Q4CudaSyncDevice(device);
        visionCudaWarmed = true;
    }

    std::string Qwen4ExpModel::VisionDevice() const {
        const std::string setting = VisionDeviceSetting();
        if (threadTpState && !threadTpState->hybrid.hostMoe && (setting == "auto" || setting == "cuda"))
            return "cuda:" + std::to_string(threadTpState->devices.front());
        return setting == "auto" ? SelectDeviceFromMap(deviceMap, 1, std::max(1, block_cnt)) : setting;
    }

    void Qwen4ExpModel::PrepareVisionRanks() {
        const std::string setting = VisionDeviceSetting();
        if (!threadTpState || threadTpState->hybrid.hostMoe || dataType != FLOAT16 ||
            (setting != "cuda" && setting != "auto")) return;
        auto &tp = *threadTpState;
        const int count = tp.devices.size();
        if (visionNumHeads % count || visionIntermediateSize % count) return;
        const std::string blocks = visualPrefix + "blocks.";
        for (auto &entry : weight.weight) {
            if (!Qwen4StartsWith(entry.first, blocks)) continue;
            auto &w = entry.second;
            if (w.isGGUFData || (w.dataType != FLOAT16 && w.dataType != FLOAT32) ||
                (w.dims.size() == 2 && w.dataType != FLOAT16)) return;
        }
        Qwen4CudaDeviceGuard deviceGuard;
        Q4Check(Q4InitNccl(tp.devices), "Vision TP cannot initialize NCCL.");
        if (tp.hybrid.workerCpus.empty()) tp.hybrid.workerCpus = HybridWorkerCpuSets(tp.devices);
        decltype(tp.visionRanks) ranks(count);
        for (auto &entry : weight.weight) {
            const auto &name = entry.first;
            if (!Qwen4StartsWith(name, blocks)) continue;
            Data &source = entry.second;
            if (source.dims.empty()) continue;
            source.ToDevice(DataDevice::CPU);
            const bool qkv = name.find(".attn.qkv.") != std::string::npos;
            const bool column = qkv || name.find(".mlp.linear_fc1.") != std::string::npos;
            const bool row = name.find(".attn.proj.weight") != std::string::npos ||
                             name.find(".mlp.linear_fc2.weight") != std::string::npos;
            const bool rowBias = name.find(".attn.proj.bias") != std::string::npos ||
                                 name.find(".mlp.linear_fc2.bias") != std::string::npos;
            if (rowBias)
                Q4Check(source.Count(0) == visionHiddenSize, "Invalid vision TP bias shape: " + name);

            // Split Q, K and V separately along their head ranges.
            auto dims = source.dims;
            size_t block = 0;
            int slices = 0;
            if (column || row) {
                const int parts = qkv ? 3 : 1, axis = row ? 1 : 0;
                Q4Check(dims.size() <= 2 && axis < (int)dims.size() &&
                                dims[axis] > 0 && dims[axis] % (parts * count) == 0,
                                "Invalid vision TP weight shape: " + name);
                dims[axis] /= count;
                const size_t inner = !row && dims.size() == 2 ? dims[1] : 1;
                block = (dims[axis] / parts) * inner * source.unitSize;
                slices = row ? dims[0] : parts;
            }
            for (int r = 0; r < count; ++r) {
                Data &target = ranks[r].weights[name];
                if (column || row) {
                    target.dataType = source.dataType;
                    target.Resize(dims);
                    target.Allocate(false);
                    for (int i = 0; i < slices; ++i)
                        std::memcpy(target.cpuData + i * block, source.cpuData + (i * count + r) * block, block);
                } else {
                    target.CopyFrom(source);
                }
                if (rowBias && target.dataType != FLOAT32) ToDataTypeForceCPU(target, FLOAT32);
                target.isModelWeight = true;
                target.ToDevice(DataDevice::CUDA, std::vector<int>{tp.devices[r]});
            }
        }
        tp.visionRanks = std::move(ranks);
    }

    void Qwen4ExpModel::Prepare() {
        const int patches = engineOptions.patches;
        if (patches <= 0 || visionWorkspace || threadTpRank >= 0 || visionDepth == 0) return;
        const std::string device = VisionDevice();
        if (!Qwen4StartsWith(device, "cuda")) return;

        Qwen4CudaDeviceGuard guard;
        const int gpu = device == "cuda" ? Q4CudaGetDevice() : std::stoi(device.substr(5));
        Q4CudaSetDevice(gpu);
        const int merge = visionSpatialMergeSize;
        Q4Check(patches >= merge * merge, "Vision patch budget is smaller than a merged token.");
        WarmVisionCudaWeights(gpu);
        const size_t bytes = VisionWorkspaceBytes(patches);
        auto rootWorkspace = std::make_shared<CudaWorkspace>(gpu, bytes);
        if (threadTpState && !threadTpState->visionRanks.empty()) {
            const auto &devices = threadTpState->devices;
            std::vector<std::shared_ptr<CudaWorkspace>> workspaces(devices.size());
            const size_t peerBytes = VisionWorkspaceBytes(patches, false);
            for (size_t r = 1; r < devices.size(); ++r)
                workspaces[r] = std::make_shared<CudaWorkspace>(devices[r], peerBytes);
            for (size_t r = 1; r < devices.size(); ++r)
                threadTpState->visionRanks[r].workspace = std::move(workspaces[r]);
            printf("[Vision] Encoder TP=%zu, up to %d patches per item before KV allocation:", devices.size(), patches);
            for (size_t r = 0; r < devices.size(); ++r)
                printf(" cuda:%d %.0f MiB", devices[r], (r == 0 ? bytes : peerBytes) / 1048576.0);
            printf(".\n");
        } else
        {
            printf("[Vision] Reserved %.0f MiB on cuda:%d for up to %d patches per item before KV allocation.\n",
                   bytes / 1048576.0, gpu, patches);
        }
        visionWorkspace = std::move(rootWorkspace);
        visionWorkspaceMaxPatches = patches;
    }

    bool Qwen4ExpModel::DeferDenseWeight(const std::string &name) const {
        return Qwen4StartsWith(name, visualPrefix);
    }

    void Qwen4ExpModel::PrepareVision() {
        std::lock_guard<std::mutex> guard(this->prepareMutex);
        if (this->visionPrepared) {
            return;
        }
        Q4Check(
            this->visionDepth > 0 && this->visionHiddenSize > 0 &&
                this->visionNumHeads > 0 &&
                this->visionIntermediateSize > 0 &&
                this->visionOutHiddenSize > 0 &&
                this->visionNumPositionEmbeddings > 0 &&
                this->visionNumGridPerSide > 0 && this->visionPatchSize > 0 &&
                this->visionTemporalPatchSize > 0 && this->visionSpatialMergeSize > 0,
            "Qwen4-Exp vision_config is incomplete.");
        Q4Check(
            this->visionHiddenSize % this->visionNumHeads == 0 &&
                this->visionHeadDim > 0 && this->visionHeadDim % 4 == 0,
            "Qwen4-Exp vision hidden size must produce a head dim divisible by four.");
        Q4Check(
            this->visionNumGridPerSide * this->visionNumGridPerSide ==
                this->visionNumPositionEmbeddings,
            "Qwen4-Exp vision position embedding count must be a square.");
        Q4Check(
            this->visionImageMean.size() == 3 &&
                this->visionImageStd.size() == 3 &&
                std::all_of(this->visionImageStd.begin(),
                            this->visionImageStd.end(),
                            [](float value) { return value != 0.0f; }),
            "Qwen4-Exp vision normalization requires three nonzero channel scales.");
        Q4Check(
            this->visionDeepstackIndexes.empty(),
            "Qwen4-Exp deepstack vision is not supported yet.");
        auto hasWeight = [&](const std::string &name) {
            return this->weight.weight.find(name) != this->weight.weight.end();
        };
        Q4Check(
            hasWeight(visualPrefix + "patch_embed.proj.weight") &&
                hasWeight(visualPrefix + "patch_embed.proj.bias") &&
                hasWeight(visualPrefix + "pos_embed.weight") &&
                hasWeight(visualPrefix + "merger.norm.weight") &&
                hasWeight(visualPrefix + "merger.norm.bias") &&
                hasWeight(visualPrefix + "merger.linear_fc1.weight") &&
                hasWeight(visualPrefix + "merger.linear_fc1.bias") &&
                hasWeight(visualPrefix + "merger.linear_fc2.weight") &&
                hasWeight(visualPrefix + "merger.linear_fc2.bias"),
            "Qwen4-Exp multimodal inference needs model.visual.* weights.");

        MaterializeDeferredWeights();
        Data &patchWeight =
            this->weight[visualPrefix + "patch_embed.proj.weight"];
        const int patchDim = 3 * this->visionTemporalPatchSize *
            this->visionPatchSize * this->visionPatchSize;
        Q4Check(
            patchWeight.Count(0) ==
                (uint64_t)this->visionHiddenSize * patchDim,
            "Qwen4-Exp vision patch embedding weight shape is invalid.");
        if (patchWeight.dims !=
                std::vector<int>({this->visionHiddenSize, patchDim})) {
            patchWeight.Reshape({this->visionHiddenSize, patchDim});
        }

        PrepareVisionRanks();
        this->visionPrepared = true;
    }

    void Qwen4ExpModel::ApplyVisionRotary(
            Data &input, const Data &positionH, const Data &positionW) {
        Q4Check(
            input.dims.size() == 4 && input.dims.back() % 4 == 0,
            "Qwen4-Exp vision rotary expects [batch, seq, heads, dim].");
        const int axis = (int)input.dims.size() - 1;
        const int quarter = input.dims.back() / 4;
        const int half = quarter * 2;
        Data first, second, third, fourth, heightPair, widthPair;
        Split(input, axis, 0, quarter, first);
        Split(input, axis, quarter, half, second);
        Split(input, axis, half, half + quarter, third);
        Split(input, axis, half + quarter, input.dims.back(), fourth);
        Cat(first, third, axis, heightPair);
        Cat(second, fourth, axis, widthPair);
        RopeEncoding(heightPair, positionH, half, 10000.0f, 1.0f, true);
        RopeEncoding(widthPair, positionW, half, 10000.0f, 1.0f, true);

        Data rotatedFirst, rotatedSecond, rotatedThird, rotatedFourth;
        Data firstHalf, secondHalf, rotated;
        Split(heightPair, axis, 0, quarter, rotatedFirst);
        Split(heightPair, axis, quarter, half, rotatedThird);
        Split(widthPair, axis, 0, quarter, rotatedSecond);
        Split(widthPair, axis, quarter, half, rotatedFourth);
        Cat(rotatedFirst, rotatedSecond, axis, firstHalf);
        Cat(rotatedThird, rotatedFourth, axis, secondHalf);
        Cat(firstHalf, secondHalf, axis, rotated);
        input.CopyFrom(rotated);
    }

    void Qwen4ExpModel::ApplyTextRotary(
            Data &input, const Data &positionIds) {
        if (positionIds.dims.size() == 2 && positionIds.dims[0] == 3) {
            q4core::InterleavedRope(
                input, positionIds, this->rotary_dim,
                this->mropeSections[0], this->mropeSections[1],
                this->mropeSections[2], this->rope_base, 1.0f);
        } else {
            RopeEncoding(input, positionIds,
                this->rotary_dim, this->rope_base, 1.0f, true);
        }
    }

    void Qwen4ExpModel::RunVisionBlocks(std::unordered_map<std::string, Data> &weights, Data &hiddenStates,
            const std::vector<float> &positionsH, const std::vector<float> &positionsW,
            int temporalChunks, int spatialPatchCount, int heads, int rankDevice) {
        const int patchCount = temporalChunks * spatialPatchCount;
        const float attentionScale = std::pow((float)visionHeadDim, -0.5f);
        const int localWidth = heads * visionHeadDim;

        auto projectResidual = [&](Data &x, Data &w, Data &bias, Data &residual) {
            if (rankDevice >= 0) {
                // Preserve the unsharded projection's activation precision, but
                // combine row shards in FP32 before rounding and adding bias.
                const bool floatInput = x.dataType == FLOAT32;
                if (floatInput) ToDataType(x, FLOAT16);
                Data partial(FLOAT32);
                auto shape = x.dims;
                shape.back() = w.dims[0];
                partial.Resize(shape);
                partial.ToDevice(DataDevice::CUDA, {rankDevice}, false);
                partial.Allocate(false);
                Q4Check(Q4CudaVisionLinearFloat32(x, w, partial),
                                "Vision TP partial projection failed.");
                threadTpState->Barrier();
                Q4NcclAllReduceNoCustom(partial.cudaData, partial.cudaData,
                    partial.Count(0), FLOAT32, rankDevice);
                Q4CudaVisionProjectionResidual(partial, bias, residual, floatInput);
                return;
            }
            Data out;
            Linear(x, w, bias, out);
            if (out.dataType != residual.dataType) ToDataType(out, residual.dataType);
            AddTo(residual, out);
        };
        Data positionH(FLOAT32, {1, patchCount}, positionsH);
        Data positionW(FLOAT32, {1, patchCount}, positionsW);
        Data visionAngles;
        for (int layer = 0; layer < this->visionDepth; layer++) {
            Data blockInput, qkv, attentionOutput;
            const std::string prefix = visualPrefix + "blocks." +
                std::to_string(layer);
            LayerNorm(
                hiddenStates, weights[prefix + ".norm1.weight"],
                weights[prefix + ".norm1.bias"], -1, blockInput);
            Linear(
                blockInput, weights[prefix + ".attn.qkv.weight"],
                weights[prefix + ".attn.qkv.bias"], qkv);
            blockInput.FreeSpace();
            if (!Q4CudaVisionAttention(qkv, positionH, positionW, visionAngles,
                                            temporalChunks, heads, visionHeadDim, attentionOutput))
            {
                Data query, key, value;
                Split(qkv, -1, 0, localWidth, query);
                Split(qkv, -1, localWidth, 2 * localWidth, key);
                Split(qkv, -1, 2 * localWidth, 3 * localWidth, value);
                qkv.FreeSpace();
                for (Data *part : {&query, &key, &value})
                    part->Reshape({1, patchCount, heads, visionHeadDim});
                ApplyVisionRotary(query, positionH, positionW);
                ApplyVisionRotary(key, positionH, positionW);
                for (Data *part : {&query, &key, &value}) {
                    PermuteSelf(*part, {0, 2, 1, 3});
                    part->Reshape({heads * temporalChunks, spatialPatchCount, visionHeadDim});
                }
                Attention(query, key, value, *GetEmptyData(), attentionOutput, 1, attentionScale, 2);
                query.FreeSpace();
                key.FreeSpace();
                value.FreeSpace();
                attentionOutput.Reshape({heads, temporalChunks, spatialPatchCount, visionHeadDim});
                PermuteSelf(attentionOutput, {1, 2, 0, 3});
                attentionOutput.Reshape({1, patchCount, localWidth});
            }
            qkv.FreeSpace();
            projectResidual(attentionOutput, weights[prefix + ".attn.proj.weight"],
                            weights[prefix + ".attn.proj.bias"], hiddenStates);
            attentionOutput.FreeSpace();

            // Norm and both MLP projections are independent per patch. Only attention
            // needs the complete spatial sequence. Preserve the original FP32 GELU.
            for (int start = 0; start < patchCount; start += visionMlpChunkRows) {
                const int rows = std::min(visionMlpChunkRows, patchCount - start);
                Data residual, norm, intermediate;
                residual.FakeFrom(hiddenStates, (size_t)start * visionHiddenSize * hiddenStates.unitSize);
                residual.Resize({1, rows, visionHiddenSize});
                residual.dataDeviceIds = hiddenStates.dataDeviceIds;
                LayerNorm(residual, weights[prefix + ".norm2.weight"],
                          weights[prefix + ".norm2.bias"], -1, norm);
                Linear(norm, weights[prefix + ".mlp.linear_fc1.weight"],
                       weights[prefix + ".mlp.linear_fc1.bias"], intermediate);
                if (intermediate.dataType != FLOAT32) ToDataType(intermediate, FLOAT32);
                GeluNew(intermediate, intermediate);
                projectResidual(intermediate, weights[prefix + ".mlp.linear_fc2.weight"],
                                weights[prefix + ".mlp.linear_fc2.bias"], residual);
            }
        }
    }

    void Qwen4ExpModel::EncodeVisualItems(
            const std::vector<Data *> &rawInputs,
            const Data *gridThwData, bool isVideo,
            Data &features,
            std::vector<std::vector<int>> &gridThwList,
            const Data *mediaKeys, int cachedRows, bool warming) {
        gridThwList.clear();
        features = Data();
        if (rawInputs.empty()) {
            return;
        }
        PrepareVision();
        Q4Check(
            gridThwData != nullptr,
            "Qwen4-Exp multimodal media needs grid_thw metadata.");

        Data gridCpu(*gridThwData);
        gridCpu.ToDevice(DataDevice::CPU);
        Q4Check(
            gridCpu.dims.size() == 2 &&
                gridCpu.dims[0] == (int)rawInputs.size() &&
                gridCpu.dims[1] == 3,
            "Qwen4-Exp grid_thw should have shape [count, 3].");
        Q4Check(
            gridCpu.dataType == DataType::FLOAT32 ||
                gridCpu.dataType == DataType::INT32 ||
                gridCpu.dataType == DataType::INT32PARAM,
            "Qwen4-Exp grid_thw should contain float32 or int32 values.");
        auto gridValue = [&](int index) {
            return gridCpu.dataType == DataType::FLOAT32
                ? (int)reinterpret_cast<float *>(gridCpu.cpuData)[index]
                : reinterpret_cast<int *>(gridCpu.cpuData)[index];
        };

        const std::string patchWeightName =
            visualPrefix + "patch_embed.proj.weight";
        const std::string patchBiasName =
            visualPrefix + "patch_embed.proj.bias";
        const std::string visionDevice = VisionDevice();
        ApplyDeviceMap({{visionDevice, 1}}, 1, 1);
        if (visionDevice == "cpu") {
            for (auto &entry : weight.weight)
                if (Qwen4StartsWith(entry.first, visualPrefix)) entry.second.ToDevice(DataDevice::CPU);
        }
        // CPU LayerNorm and the vision nonlinearities consume FP32. Keep
        // checkpoint weights in their original representation, but do not
        // pass half-sized activation storage to those host operators.
        const DataType visionDataType = visionDevice == "cpu"
            ? DataType::FLOAT32 : this->dataType;
        std::vector<float> allFeatures;
        int featureCount = 0;

        std::shared_ptr<CudaWorkspace> scratch = visionWorkspace;
        const int gpu = visionDevice == "cuda" ? Q4CudaGetDevice() :
            Qwen4StartsWith(visionDevice, "cuda:") ? std::stoi(visionDevice.substr(5)) : -1;
        const bool keyed = mediaKeys && mediaKeys->cpuData && mediaKeys->dataType == INT32 &&
            mediaKeys->dims == std::vector<int>({(int)rawInputs.size(), 8});
        if (keyed && !imageEmbeddingCache) imageEmbeddingCache = std::make_unique<ImageEmbeddingCache>();
        for (int media = 0; media < (int)rawInputs.size(); media++) {
            Q4Check(
                rawInputs[media] != nullptr,
                "Qwen4-Exp multimodal media contains a null tensor.");
            const std::vector<int> grid = {
                gridValue(media * 3), gridValue(media * 3 + 1),
                gridValue(media * 3 + 2)};
            if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 ||
                (int64_t)grid[0] * grid[1] > INT_MAX / grid[2]) {
                throw std::runtime_error("Invalid visual patch grid.");
            }
            const int patchCount = grid[0] * grid[1] * grid[2];
            gridThwList.push_back(grid);
            if (visionWorkspaceMaxPatches > 0 && patchCount > visionWorkspaceMaxPatches) {
                throw std::runtime_error("Visual item exceeds the preallocated processor patch budget.");
            }
            const int rows = patchCount / (visionSpatialMergeSize * visionSpatialMergeSize);
            if (cachedRows >= rows && rows > 0) {
                cachedRows -= rows;
                continue;
            }
            Q4Check(!cachedRows, "Qwen4 checkpoint splits a visual item.");
            std::string cacheKey;
            if (keyed && imageEmbeddingCache->Capacity()) {
                cacheKey.assign((const char *)mediaKeys->cpuData + 32 * media, 32);
                cacheKey += std::to_string((int)visionDataType);
                size_t count = imageEmbeddingCache->Append(cacheKey, allFeatures);
                if (count) { featureCount += count / visionOutHiddenSize; continue; }
            }

            if (gpu >= 0 && !warming && !visionWorkspace && !HasCudaReservation(gpu)) {
                WarmVisionCudaWeights(gpu);
                const size_t bytes = VisionWorkspaceBytes(patchCount);
                if (!scratch || scratch->Capacity() < bytes) {
                    scratch.reset();
                    try {
                        scratch = std::make_shared<CudaWorkspace>(gpu, bytes, bytes);
                    } catch (const CudaWorkspaceExhausted &) {
                        // The ordinary allocator can reuse smaller cached blocks if a contiguous arena won't fit.
                    }
                }
            }
            CudaWorkspaceScope workspaceScope(scratch);
            Data rawCpu(*rawInputs[media]);
            rawCpu.ToDevice(DataDevice::CPU);
            if (rawCpu.dataType != DataType::FLOAT32) {
                ToDataType(rawCpu, DataType::FLOAT32);
                rawCpu.ToDevice(DataDevice::CPU);
            }
            int sourceFrames = 1;
            int sourceHeight = 0;
            int sourceWidth = 0;
            if (isVideo) {
                Q4Check(
                    rawCpu.dims.size() == 4 && rawCpu.dims[3] == 3,
                    "Qwen4-Exp video tensor should have shape [T, H, W, 3].");
                sourceFrames = rawCpu.dims[0];
                sourceHeight = rawCpu.dims[1];
                sourceWidth = rawCpu.dims[2];
            } else {
                Q4Check(
                    rawCpu.dims.size() == 3 && rawCpu.dims[2] == 3,
                    "Qwen4-Exp image tensor should have shape [H, W, 3].");
                sourceHeight = rawCpu.dims[0];
                sourceWidth = rawCpu.dims[1];
            }

            const int temporalChunks = grid[0], spatialPatchCount = grid[1] * grid[2];
            std::vector<float> positionsH, positionsW;
            Data pixelOnDevice;
            Data &patchWeight = this->weight[patchWeightName];
            const int merge = visionSpatialMergeSize;
            if (gpu >= 0 && patchWeight.dataType == FLOAT16 &&
                sourceHeight == (int64_t)grid[1] * visionPatchSize &&
                sourceWidth == (int64_t)grid[2] * visionPatchSize &&
                grid[1] % merge == 0 && grid[2] % merge == 0 &&
                grid[0] == (sourceFrames + visionTemporalPatchSize - 1) / visionTemporalPatchSize) {
                Q4CudaVisionPackPixels(rawCpu, pixelOnDevice, gpu, sourceFrames, grid[1], grid[2],
                                            visionPatchSize, visionTemporalPatchSize, merge,
                                            visionImageMean, visionImageStd);
                positionsH.resize(patchCount);
                positionsW.resize(patchCount);
                for (int i = 0; i < patchCount; ++i) {
                    int block = (i % spatialPatchCount) / (merge * merge);
                    positionsH[i] = (block / (grid[2] / merge)) * merge + i / merge % merge;
                    positionsW[i] = (block % (grid[2] / merge)) * merge + i % merge;
                }
            } else
            {
                std::vector<float> patches;
                Qwen4BuildVisionPatches(
                    reinterpret_cast<float *>(rawCpu.cpuData),
                    sourceFrames, sourceHeight, sourceWidth,
                    grid[0], grid[1], grid[2], this->visionPatchSize,
                    this->visionTemporalPatchSize,
                    this->visionSpatialMergeSize,
                    this->visionImageMean, this->visionImageStd,
                    patches, positionsH, positionsW);

                const int patchDim = 3 * this->visionTemporalPatchSize *
                    this->visionPatchSize * this->visionPatchSize;
                Q4Check(
                    patches.size() == (size_t)patchCount * patchDim &&
                        positionsH.size() == (size_t)patchCount &&
                        positionsW.size() == (size_t)patchCount,
                    "Qwen4-Exp vision patch packing size is invalid.");

                Data pixelInput(
                    DataType::FLOAT32, {patchCount, patchDim}, patches);
                pixelOnDevice.CopyFrom(pixelInput);
                if (patchWeight.dataType == DataType::FLOAT16 ||
                    patchWeight.dataType == DataType::BFLOAT16) {
                    // Match Conv3d.forward in Transformers, which casts pixels to
                    // the patch projection's checkpoint dtype before convolution.
                    ToDataType(pixelOnDevice, patchWeight.dataType);
                }
                if (visionDevice == "cpu") {
                    // Preserve checkpoint pixel rounding before host FP32 math.
                    ToDataType(pixelOnDevice, DataType::FLOAT32);
                }
                if (gpu >= 0) {
                    pixelOnDevice.ToDevice(DataDevice::CUDA, std::vector<int>{gpu});
                } else
                if (patchWeight.dataDevice != DataDevice::CPU) {
                    if (!patchWeight.dataDeviceIds.empty()) {
                        pixelOnDevice.ToDevice(
                            patchWeight.dataDevice, patchWeight.dataDeviceIds);
                    } else {
                        pixelOnDevice.ToDevice(patchWeight.dataDevice);
                    }
                }
            }
            rawCpu.FreeSpace();
            Data hiddenStates;
            Linear(pixelOnDevice, patchWeight,
                   this->weight[patchBiasName], hiddenStates);
            pixelOnDevice.FreeSpace();
            if (hiddenStates.dataType != visionDataType) {
                ToDataType(hiddenStates, visionDataType);
            }
            hiddenStates.Reshape(
                {1, patchCount, this->visionHiddenSize});

            Data &positionTable = this->weight[visualPrefix + "pos_embed.weight"];
            if (!Q4CudaVisionAddPosition(hiddenStates, positionTable, visionNumGridPerSide,
                                              grid[1], grid[2], visionSpatialMergeSize))
            {
                Data positionWeight(positionTable);
                positionWeight.ToDevice(DataDevice::CPU);
                if (positionWeight.dataType != DataType::FLOAT32) {
                    ToDataType(positionWeight, DataType::FLOAT32);
                    positionWeight.ToDevice(DataDevice::CPU);
                }
                Q4Check(
                    positionWeight.dims.size() == 2 &&
                        positionWeight.dims[0] ==
                            this->visionNumPositionEmbeddings &&
                        positionWeight.dims[1] == this->visionHiddenSize,
                    "Qwen4-Exp vision position embedding shape is invalid.");
                std::vector<float> interpolatedPosition;
                Qwen4BuildInterpolatedPositionEmbedding(
                    reinterpret_cast<float *>(positionWeight.cpuData),
                    this->visionHiddenSize, this->visionNumGridPerSide,
                    grid[0], grid[1], grid[2],
                    this->visionSpatialMergeSize, interpolatedPosition);
                Data positionEmbedding(
                    DataType::FLOAT32,
                    {1, patchCount, this->visionHiddenSize},
                    interpolatedPosition);
                positionEmbedding.ToDevice(
                    hiddenStates.dataDevice, hiddenStates.dataDeviceIds);
                if (positionEmbedding.dataType != hiddenStates.dataType) {
                    ToDataType(positionEmbedding, hiddenStates.dataType);
                }
                AddTo(hiddenStates, positionEmbedding);
            }

            if (threadTpState && !threadTpState->visionRanks.empty()) {
                auto &tp = *threadTpState;
                Q4Check(hiddenStates.Count(0) <= INT_MAX, "Vision TP collective exceeds its element limit.");
                std::lock_guard<std::mutex> lock(tp.forwardMutex);
                Q4CudaSyncCurrentThreadStream();
                tp.RunRanks([&](int r) {
                    const int device = tp.devices[r];
                    auto &rank = tp.visionRanks[r];
                    CudaWorkspaceScope rankWorkspace(r == 0 ? scratch : rank.workspace);
                    Data replica(hiddenStates.dataType);
                    if (r != 0) {
                        replica.Resize(hiddenStates.dims);
                        replica.ToDevice(DataDevice::CUDA, {device}, false);
                        replica.Allocate(false);
                    }
                    Data &local = r ? replica : hiddenStates;
                    tp.Barrier();
                    Q4NcclBroadcast(local.cudaData, local.Count(0), local.dataType, tp.devices.front(), device);
                    RunVisionBlocks(rank.weights, local, positionsH, positionsW, temporalChunks,
                                    spatialPatchCount, visionNumHeads / tp.devices.size(), device);
                });
                Q4CudaSetDevice(gpu);
            } else
            {
                RunVisionBlocks(weight.weight, hiddenStates, positionsH, positionsW, temporalChunks,
                                spatialPatchCount, visionNumHeads, -1);
            }

            Data mergerInput;
            LayerNorm(
                hiddenStates, this->weight[visualPrefix + "merger.norm.weight"],
                this->weight[visualPrefix + "merger.norm.bias"],
                -1, mergerInput);
            hiddenStates.FreeSpace();
            const int mergeUnit = this->visionSpatialMergeSize *
                this->visionSpatialMergeSize;
            Q4Check(
                patchCount % mergeUnit == 0,
                "Qwen4-Exp vision merger received a partial merge unit.");
            mergerInput.Reshape(
                {patchCount / mergeUnit,
                 this->visionHiddenSize * mergeUnit});
            Data mergerHidden, mergerOutput;
            Linear(
                mergerInput,
                this->weight[visualPrefix + "merger.linear_fc1.weight"],
                this->weight[visualPrefix + "merger.linear_fc1.bias"],
                mergerHidden);
            mergerInput.FreeSpace();
            if (mergerHidden.dataType != DataType::FLOAT32) {
                ToDataType(mergerHidden, DataType::FLOAT32);
            }
            Gelu(mergerHidden, mergerHidden);
            Linear(
                mergerHidden,
                this->weight[visualPrefix + "merger.linear_fc2.weight"],
                this->weight[visualPrefix + "merger.linear_fc2.bias"],
                mergerOutput);
            if (mergerOutput.dataDevice == DataDevice::CUDA) {
                Q4CudaSyncCurrentThreadStream();
            }
            mergerOutput.ToDevice(DataDevice::CPU);
            if (mergerOutput.dataType != DataType::FLOAT32) {
                ToDataType(mergerOutput, DataType::FLOAT32);
                mergerOutput.ToDevice(DataDevice::CPU);
            }
            Q4Check(
                mergerOutput.dims.size() == 2 &&
                    mergerOutput.dims[1] == this->visionOutHiddenSize,
                "Qwen4-Exp vision merger output shape is invalid.");
            const float *values =
                reinterpret_cast<float *>(mergerOutput.cpuData);
            if (!cacheKey.empty()) imageEmbeddingCache->Put(cacheKey, values, mergerOutput.Count(0));
            allFeatures.insert(allFeatures.end(), values, values + mergerOutput.Count(0));
            featureCount += mergerOutput.dims[0];
        }

        if (featureCount > 0) {
            features.CopyFrom(Data(
                DataType::FLOAT32,
                {1, featureCount, this->visionOutHiddenSize},
                allFeatures));
        }
    }

    void Qwen4ExpModel::BuildMultimodalPositionData(
            const Data &inputIds,
            const std::vector<std::vector<int>> &imageGridThwList,
            const std::vector<std::vector<int>> &videoGridThwList,
            Data &mmTokenTypeIds, Data &mropePositionIds,
            Data &mropePositionDelta) {
        Data idsCpu(inputIds);
        idsCpu.ToDevice(DataDevice::CPU);
        if (idsCpu.dataType != DataType::FLOAT32) {
            ToDataType(idsCpu, DataType::FLOAT32);
            idsCpu.ToDevice(DataDevice::CPU);
        }
        Q4Check(
            idsCpu.dims.size() == 2 && idsCpu.dims[0] == 1,
            "Qwen4-Exp multimodal positions expect one text batch.");
        const int sequence = idsCpu.dims[1];
        const float *ids = reinterpret_cast<float *>(idsCpu.cpuData);
        std::vector<int> tokenTypes(sequence, 0);
        for (int index = 0; index < sequence; index++) {
            const int token = (int)ids[index];
            if (token == this->imageTokenId) {
                tokenTypes[index] = 1;
            } else if (token == this->videoTokenId) {
                tokenTypes[index] = 2;
            }
        }

        std::vector<std::vector<int>> repeatedVideoGrids;
        for (const auto &grid : videoGridThwList) {
            for (int time = 0; time < grid[0]; time++) {
                repeatedVideoGrids.push_back({1, grid[1], grid[2]});
            }
        }

        std::vector<float> typeValues(sequence, 0.0f);
        std::vector<float> temporalPositions;
        std::vector<float> heightPositions;
        std::vector<float> widthPositions;
        temporalPositions.reserve(sequence);
        heightPositions.reserve(sequence);
        widthPositions.reserve(sequence);
        int currentPosition = 0;
        int imageIndex = 0;
        int videoIndex = 0;
        for (int begin = 0; begin < sequence;) {
            const int type = tokenTypes[begin];
            int end = begin + 1;
            while (end < sequence && tokenTypes[end] == type) {
                end++;
            }
            const int length = end - begin;
            std::fill(typeValues.begin() + begin,
                      typeValues.begin() + end, (float)type);
            if (type == 0) {
                for (int offset = 0; offset < length; offset++) {
                    const float position =
                        (float)(currentPosition + offset);
                    temporalPositions.push_back(position);
                    heightPositions.push_back(position);
                    widthPositions.push_back(position);
                }
                currentPosition += length;
            } else {
                const std::vector<int> *grid = nullptr;
                if (type == 1) {
                    Q4Check(
                        imageIndex < (int)imageGridThwList.size(),
                        "Qwen4-Exp image metadata does not match placeholders.");
                    grid = &imageGridThwList[imageIndex++];
                } else {
                    Q4Check(
                        videoIndex < (int)repeatedVideoGrids.size(),
                        "Qwen4-Exp video metadata does not match placeholders.");
                    grid = &repeatedVideoGrids[videoIndex++];
                }
                const int llmGridT = (*grid)[0];
                const int llmGridH =
                    (*grid)[1] / this->visionSpatialMergeSize;
                const int llmGridW =
                    (*grid)[2] / this->visionSpatialMergeSize;
                Q4Check(
                    llmGridT > 0 && llmGridH > 0 && llmGridW > 0 &&
                        length == llmGridT * llmGridH * llmGridW,
                    "Qwen4-Exp vision token count does not match grid_thw.");
                for (int time = 0; time < llmGridT; time++) {
                    for (int height = 0; height < llmGridH; height++) {
                        for (int width = 0; width < llmGridW; width++) {
                            temporalPositions.push_back(
                                (float)(currentPosition + time));
                            heightPositions.push_back(
                                (float)(currentPosition + height));
                            widthPositions.push_back(
                                (float)(currentPosition + width));
                        }
                    }
                }
                currentPosition += std::max((*grid)[1], (*grid)[2]) /
                    this->visionSpatialMergeSize;
            }
            begin = end;
        }
        Q4Check(
            imageIndex == (int)imageGridThwList.size() &&
                videoIndex == (int)repeatedVideoGrids.size(),
            "Qwen4-Exp multimodal grid metadata was not fully consumed.");

        mmTokenTypeIds.CopyFrom(Data(
            DataType::FLOAT32, {1, sequence}, typeValues));
        std::vector<float> positions;
        positions.reserve((size_t)sequence * 3);
        positions.insert(positions.end(), temporalPositions.begin(),
                         temporalPositions.end());
        positions.insert(positions.end(), heightPositions.begin(),
                         heightPositions.end());
        positions.insert(positions.end(), widthPositions.begin(),
                         widthPositions.end());
        mropePositionIds.CopyFrom(Data(
            DataType::FLOAT32, {3, sequence}, positions));
        float maximum = 0.0f;
        if (!positions.empty()) {
            maximum = *std::max_element(positions.begin(), positions.end());
        }
        mropePositionDelta.CopyFrom(Data(
            DataType::FLOAT32, {1, 1},
            {positions.empty() ? 0.0f : maximum + 1.0f - sequence}));
    }

    void Qwen4ExpModel::MergeMultimodalFeaturesIntoText(
            const Data &mmTokenTypeIds, const Data *imageEmbeds,
            const Data *videoEmbeds, Data &hiddenStates) {
        Data types(mmTokenTypeIds);
        types.ToDevice(DataDevice::CPU);
        if (types.dataType != DataType::FLOAT32) {
            ToDataType(types, DataType::FLOAT32);
            types.ToDevice(DataDevice::CPU);
        }
        const DataType hiddenType = hiddenStates.dataType;
        hiddenStates.ToDevice(DataDevice::CPU);
        Q4Check(
            (hiddenType == DataType::FLOAT32 ||
             hiddenType == DataType::FLOAT16 ||
             hiddenType == DataType::BFLOAT16) &&
                hiddenStates.dims.size() == 3 &&
                hiddenStates.dims[0] == 1,
            "Qwen4-Exp multimodal hidden states have an invalid shape or type.");
        Q4Check(
            types.Count(0) == (uint64_t)hiddenStates.dims[1],
            "Qwen4-Exp modality types must match the input sequence.");

        const int hiddenSize = hiddenStates.dims[2];
        const size_t rowBytes = (size_t)hiddenSize * hiddenStates.unitSize /
            hiddenStates.unitSizeDiv;
        Data imageCpu, videoCpu;
        int imageCount = 0;
        int videoCount = 0;
        uint8_t *imageValues = nullptr;
        uint8_t *videoValues = nullptr;
        auto prepareFeatures = [&](const Data *source, Data &destination,
                                   int &count, uint8_t *&values) {
            if (source == nullptr || source->dims.empty()) {
                return;
            }
            destination.CopyFrom(*source);
            destination.ToDevice(DataDevice::CPU);
            if (destination.dataType != hiddenType) {
                ToDataType(destination, hiddenType);
                destination.ToDevice(DataDevice::CPU);
            }
            if (destination.dims.size() == 3 &&
                destination.dims[0] == 1) {
                destination.Reshape(
                    {destination.dims[1], destination.dims[2]});
            }
            Q4Check(
                destination.dims.size() == 2 &&
                    destination.dims[1] == hiddenSize,
                "Qwen4-Exp visual feature shape does not match text hidden size.");
            count = destination.dims[0];
            values = reinterpret_cast<uint8_t *>(destination.cpuData);
        };
        prepareFeatures(imageEmbeds, imageCpu, imageCount, imageValues);
        prepareFeatures(videoEmbeds, videoCpu, videoCount, videoValues);

        uint8_t *hiddenValues =
            reinterpret_cast<uint8_t *>(hiddenStates.cpuData);
        const float *typeValues =
            reinterpret_cast<float *>(types.cpuData);
        int nextImage = 0;
        int nextVideo = 0;
        for (int token = 0; token < hiddenStates.dims[1]; token++) {
            if ((int)typeValues[token] == 1) {
                Q4Check(
                    nextImage < imageCount,
                    "Qwen4-Exp image features do not match placeholders.");
                std::memcpy(hiddenValues + (size_t)token * rowBytes,
                            imageValues + (size_t)nextImage++ * rowBytes,
                            rowBytes);
            } else if ((int)typeValues[token] == 2) {
                Q4Check(
                    nextVideo < videoCount,
                    "Qwen4-Exp video features do not match placeholders.");
                std::memcpy(hiddenValues + (size_t)token * rowBytes,
                            videoValues + (size_t)nextVideo++ * rowBytes,
                            rowBytes);
            }
        }
        Q4Check(
            nextImage == imageCount && nextVideo == videoCount,
            "Qwen4-Exp visual features were not fully consumed.");
    }

    void Qwen4ExpModel::AdjustPositionIdsWithDelta(
            const Data &positionIds, const Data &mropePositionDelta,
            Data &adjustedPositionIds) {
        adjustedPositionIds.CopyFrom(positionIds);
        adjustedPositionIds.ToDevice(DataDevice::CPU);
        if (adjustedPositionIds.dataType != DataType::FLOAT32) {
            ToDataType(adjustedPositionIds, DataType::FLOAT32);
            adjustedPositionIds.ToDevice(DataDevice::CPU);
        }
        Data deltaCpu(mropePositionDelta);
        deltaCpu.ToDevice(DataDevice::CPU);
        if (deltaCpu.dataType != DataType::FLOAT32) {
            ToDataType(deltaCpu, DataType::FLOAT32);
            deltaCpu.ToDevice(DataDevice::CPU);
        }
        const float delta =
            reinterpret_cast<float *>(deltaCpu.cpuData)[0];
        if (adjustedPositionIds.dims.size() == 2 &&
            adjustedPositionIds.dims[0] == 3) {
            float *values =
                reinterpret_cast<float *>(adjustedPositionIds.cpuData);
            for (uint64_t index = 0;
                 index < adjustedPositionIds.Count(0); index++) {
                values[index] += delta;
            }
            return;
        }
        const int sequence = adjustedPositionIds.Count(0);
        const float *values =
            reinterpret_cast<float *>(adjustedPositionIds.cpuData);
        std::vector<float> expanded((size_t)sequence * 3);
        for (int axis = 0; axis < 3; axis++) {
            for (int token = 0; token < sequence; token++) {
                expanded[(size_t)axis * sequence + token] =
                    values[token] + delta;
            }
        }
        adjustedPositionIds.CopyFrom(Data(
            DataType::FLOAT32, {3, sequence}, expanded));
    }

    void Qwen4ExpModel::SetPositionLayout(RequestState &state, PositionLayout layout) {
        const bool media = layout != PositionLayout::Text;
        const bool threeAxes = layout == PositionLayout::Media;
        const bool convertTail = state.UsesMediaPositions() != threeAxes;
        if (!convertTail && state.hasMultimodalInput == media) return;

        // Only a text prefix can cross the text/media boundary. Host QSA
        // stores interleaved T/H/W throughout a media request, even after
        // its device tail was compacted for decode.
        if (state.hasMultimodalInput != media) {
            for (auto &item : state.indexerPositions) {
                auto &positions = item.second;
                if (media) {
                    const size_t rows = positions.size();
                    positions.resize(rows * 3);
                    for (size_t i = rows; i > 0; --i) {
                        const float position = positions[i - 1];
                        std::fill_n(positions.data() + 3 * (i - 1), 3, position);
                    }
                } else {
                    for (size_t i = 0; i < positions.size() / 3; ++i) positions[i] = positions[3 * i];
                    positions.resize(positions.size() / 3);
                }
            }
        }
        state.hasMultimodalInput = media;
        state.scalarMediaDecode = layout == PositionLayout::CompactMedia;
        if (auto &mtp = state.mtpState) {
            if (mtp->targetCheckpoint.transfer) mtp->targetCheckpoint.transfer->Synchronize();
            mtp->targetCheckpointPrepared = false;
            mtp->targetCheckpoint.request.indexerTailPositionTensors.clear();
            if (mtp->hasDeferredTargetHidden && !mtp->deferredPosition.empty()) {
                const int pos = mtp->deferredPosition.back();
                mtp->deferredPosition.assign(threeAxes ? 3 : 1, pos);
            }
            SetPositionLayout(mtp->attentionState, layout);
        }
        if (!convertTail) return;
        for (auto &item : state.indexerTailPositionTensors) {
            auto &tail = item.second;
            if (!tail || tail->dims.empty()) continue;
            const int rows = tail->dims.front();
            const int oldAxes = threeAxes ? 1 : 3, newAxes = threeAxes ? 3 : 1;
            auto shape = [rows](int axes) {
                return axes == 1 ? std::vector<int>{rows} : std::vector<int>{rows, axes};
            };
            Q4Check(tail->dataType == FLOAT32 && tail->dims == shape(oldAxes),
                            "Qwen4 media QSA position tail has an unexpected shape.");
            auto next = std::make_shared<Data>(FLOAT32, shape(newAxes));
            next->ToDevice(tail->dataDevice, tail->dataDeviceIds, false);
            if (rows) next->Allocate();
            // Every remaining row is generated text or trailing prompt text. Its
            // three coordinates coincide. Compressed visual keys stay untouched.
            if (rows && tail->dataDevice == CUDA) {
                Qwen4CudaDeviceGuard guard(tail->dataDeviceIds);
                for (int axis = 0; axis < newAxes; ++axis)
                    Q4CudaMemcpy2DDeviceToDevice(static_cast<float *>(next->cudaData) + axis,
                        newAxes * sizeof(float), tail->cudaData, oldAxes * sizeof(float), sizeof(float), rows);
            } else
            {
                for (int row = 0; row < rows; ++row)
                    std::fill_n(reinterpret_cast<float *>(next->cpuData) + row * newAxes, newAxes,
                                reinterpret_cast<const float *>(tail->cpuData)[row * oldAxes]);
            }
            tail = std::move(next);
        }
    }

    bool Qwen4ExpModel::PrepareMediaDecode(ResponseContext &context, Data &position) {
        return context.curTokens && PrepareMediaDecode(context.pastKeyValues, context.multimodalInput, position);
    }

    bool Qwen4ExpModel::PrepareMediaDecode(std::vector<std::pair<Data, Data>> &cache,
            const std::map<std::string, std::vector<Data *>> &media, Data &position) {
        if (!GetBackendOptions().cudaGraph || executionMode != ExecutionMode::Gpu ||
            !RequestAdmissionCache() || GetKVCacheInCPU() || kvCacheId < 0 || size_t(kvCacheId) >= cache.size() ||
            position.dataDevice != CPU || position.dataType != FLOAT32 || !position.cpuData ||
            position.Count(0) != 1) return false;
        auto delta = media.find("mrope_position_delta");
        if (delta == media.end() || delta->second.size() != 1) return false;
        const Data *offset = delta->second.front();
        if (!offset || offset->dataType != FLOAT32 || offset->dataDevice != CPU ||
            !offset->cpuData || offset->Count(0) != 1) return false;
        const auto &key = cache[kvCacheId].first;
        const Data *owner = &cache.front().first;
        std::unique_lock<std::mutex> tpGuard;
        if (threadTpState) tpGuard = std::unique_lock<std::mutex>(threadTpState->forwardMutex);
        std::lock_guard<std::mutex> lock(stateMutex);
        auto found = requestStates.find(owner);
        if (found == requestStates.end() || !found->second.hasMultimodalInput) return false;
        auto &state = found->second;
        if (!state.scalarMediaDecode) {
            if (key.dims.size() != 3 || indexerCompressRatio <= 0 || state.mediaEnd <= 0 ||
                key.dims[1] - key.dims[1] % indexerCompressRatio < state.mediaEnd) return false;
            auto hasDeviceIndex = [&](const RequestState &local, int layer) {
                const auto index = local.indexerBlockKeyTensors.find(layer);
                return index != local.indexerBlockKeyTensors.end() && index->second &&
                    (Qwen4IsPagedIndex(*index->second) || (kvMemConfig.enabled && index->second->cudaData));
            };
            auto canCompact = [&](const RequestState &local) {
                if (!local.causalServingCache || !local.servingCache || !local.hasMultimodalInput) return false;
                for (int layer = 0; layer < block_cnt; ++layer)
                    if (!IsLinearAttentionLayer(layer) && !hasDeviceIndex(local, layer)) return false;
                const auto &mtp = local.mtpState;
                if (!mtp || mtp->key.dims.empty()) return true;
                return mtp->key.dims.size() == 3 && hasDeviceIndex(mtp->attentionState, block_cnt) &&
                    mtp->key.dims[1] - mtp->key.dims[1] % indexerCompressRatio >= state.mediaEnd;
            };
            if (threadTpState) {
                auto &tp = *threadTpState;
                auto entry = tp.caches.find(owner);
                if (entry == tp.caches.end() || !entry->second || entry->second->failed) return false;
                auto &slot = *entry->second;
                if (tp.ranks.empty() || slot.ranks.size() != tp.ranks.size()) return false;
                std::vector<RequestState *> states;
                for (size_t r = 0; r < tp.ranks.size(); ++r) {
                    const auto &local = r == 0 && !slot.ownsRankZero ? cache : slot.ranks[r];
                    if (local.empty()) return false;
                    auto &requests = tp.ranks[r]->requestStates;
                    auto it = requests.find(&local.front().first);
                    if (it == requests.end() || !canCompact(it->second)) return false;
                    states.push_back(&it->second);
                }
                tp.RunRanks([&](int r) { SetPositionLayout(*states[r], PositionLayout::CompactMedia); });
            } else if (!canCompact(state)) return false;
            SetPositionLayout(state, PositionLayout::CompactMedia);
        }
        *reinterpret_cast<float *>(position.cpuData) += *reinterpret_cast<const float *>(offset->cpuData);
        return true;
    }

    std::vector<int> Qwen4ExpModel::ForwardMultimodal(
            const Data &inputIds, const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const std::map<std::string, std::vector<Data *>> &multimodalInput,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits) {
        if (const char *error = MultimodalRequestError()) throw std::invalid_argument(error);
        Q4Check(
            inputIds.dims.size() == 2 && inputIds.dims[0] == 1,
            "Qwen4-Exp multimodal inference supports one request at a time.");
        Q4Check(
            (int)pastKeyValues.size() >= this->block_cnt,
            "Qwen4-Exp multimodal inference received too few cache slots.");

        RequestState *requestState;
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            requestState = &requestStates[&pastKeyValues[0].first];
            requestState->hasMultimodalInput = true;
        }
        const bool rawMedia = multimodalInput.count("image_frames") || multimodalInput.count("video_frames");
        const bool newMedia = rawMedia && !multimodalInput.count("mrope_position_delta");
        const int restored = newMedia && !requestState->prefixImages.empty() ? (int)requestState->processedTokens.size() : 0;
        if (!restored && !pastKeyValues[0].second.dims.empty()) {
            Data positions;
            auto delta = multimodalInput.find("mrope_position_delta");
            if (delta != multimodalInput.end() && !delta->second.empty() && delta->second[0]) {
                const bool singlePosition = inputIds.dims[1] == 1 && positionIds.Count(0) == 1;
                if (singlePosition) positions.CopyFrom(positionIds);
                if (!singlePosition || !PrepareMediaDecode(pastKeyValues, multimodalInput, positions))
                    AdjustPositionIdsWithDelta(positionIds, *delta->second[0], positions);
            } else {
                // Direct callers can supply their own scalar decode positions.
                return {Forward(inputIds, attentionMask, positionIds, pastKeyValues, generationConfig,
                    lastTokens, retLogits && !retLogits->empty() ? retLogits->front() : nullptr)};
            }
            return ForwardPrepared(1, inputIds, attentionMask, positions, pastKeyValues,
                generationConfig, lastTokens, retLogits, nullptr);
        }
        PrepareWeights();

        auto &mutableInputs = const_cast<
            std::map<std::string, std::vector<Data *>> &>(multimodalInput);
        auto imageFrames = multimodalInput.find("image_frames");
        auto videoFrames = multimodalInput.find("video_frames");
        auto imageGrid = multimodalInput.find("image_grid_thw");
        auto videoGrid = multimodalInput.find("video_grid_thw");
        const bool hasRawMedia =
            (imageFrames != multimodalInput.end() &&
             !imageFrames->second.empty()) ||
            (videoFrames != multimodalInput.end() &&
             !videoFrames->second.empty());

        Data imageFeatures, videoFeatures;
        const Data *imageEmbeds = nullptr;
        const Data *videoEmbeds = nullptr;
        auto modalityTypes = multimodalInput.find("mm_token_type_ids");
        auto mropePositions = multimodalInput.find("mrope_position_ids");
        if (hasRawMedia) {
            std::vector<std::vector<int>> imageGrids, videoGrids;
            auto encode = [&](auto frames, auto grid, bool video, Data &features, std::vector<std::vector<int>> &grids) {
                if (frames == multimodalInput.end()) return;
                const int cachedRows = restored ? std::count(requestState->processedTokens.begin(),
                    requestState->processedTokens.end(), video ? videoTokenId : imageTokenId) : 0;
                const auto keys = multimodalInput.find(video ? "video_cache_keys" : "image_cache_keys");
                EncodeVisualItems(frames->second,
                    grid != multimodalInput.end() && !grid->second.empty() ? grid->second[0] : nullptr,
                    video, features, grids,
                    keys != multimodalInput.end() && keys->second.size() == 1 ? keys->second[0] : nullptr, cachedRows);
            };
            encode(imageFrames, imageGrid, false, imageFeatures, imageGrids);
            encode(videoFrames, videoGrid, true, videoFeatures, videoGrids);

            Data computedTypes, computedPositions, computedDelta;
            Data originalIds;
            if (restored) {
                Data suffix(inputIds);
                suffix.ToDevice(CPU);
                ToDataTypeForceCPU(suffix, FLOAT32);
                std::vector<float> ids(requestState->processedTokens.begin(), requestState->processedTokens.end());
                const auto *values = (const float *)suffix.cpuData;
                ids.insert(ids.end(), values, values + suffix.Count(0));
                originalIds.CopyFrom(Data(FLOAT32, {1, (int)ids.size()}, ids));
            }
            BuildMultimodalPositionData(restored ? originalIds : inputIds, imageGrids, videoGrids,
                computedTypes, computedPositions, computedDelta);
            auto publish = [&](const char *name, Data &value, bool slice) {
                auto &slot = mutableInputs[name];
                if (slot.empty()) slot.push_back(new Data());
                if (slice && restored) Qwen4SplitCpu(value, 1, restored, value.dims[1], *slot[0]);
                else slot[0]->CopyFrom(value);
            };
            publish("mm_token_type_ids", computedTypes, true);
            publish("mrope_position_ids", computedPositions, true);
            publish("mrope_position_delta", computedDelta, false);
            const float *types = (const float *)computedTypes.cpuData;
            for (int i = computedTypes.dims[1]; i > 0; --i) {
                if (types[i-1] != 0) { requestState->mediaEnd = i; break; }
            }
            modalityTypes = mutableInputs.find("mm_token_type_ids");
            mropePositions = mutableInputs.find("mrope_position_ids");
            imageEmbeds = imageFeatures.dims.empty()
                ? nullptr : &imageFeatures;
            videoEmbeds = videoFeatures.dims.empty()
                ? nullptr : &videoFeatures;
        } else {
            auto images = multimodalInput.find("image_embeds");
            if (images != multimodalInput.end() && !images->second.empty()) {
                imageEmbeds = images->second[0];
            }
            auto videos = multimodalInput.find("video_embeds");
            if (videos != multimodalInput.end() && !videos->second.empty()) {
                videoEmbeds = videos->second[0];
            }
        }
        Q4Check(
            modalityTypes != mutableInputs.end() &&
                !modalityTypes->second.empty() &&
                mropePositions != mutableInputs.end() &&
                !mropePositions->second.empty(),
            "Qwen4-Exp multimodal inference needs modality and M-RoPE positions.");

        Data types(*modalityTypes->second[0]), positions(*mropePositions->second[0]);
        types.ToDevice(CPU);
        positions.ToDevice(CPU);
        ToDataTypeForceCPU(types, FLOAT32);
        ToDataTypeForceCPU(positions, FLOAT32);
        const int length = inputIds.dims[1];
        const int chunk = GetChunkedPrefillSize() > 0 ? GetChunkedPrefillSize() : length;
        const float *tags = (const float *)types.cpuData;
        int imageRow = 0, videoRow = 0;
        GenerationConfig stepConfig = generationConfig;
        stepConfig.input_token_length = std::max(restored + length, generationConfig.input_token_length);
        std::vector<int> result;
        // TP transfers ownership of the embedding table to its ranks during loading.
        auto &embeddingOwner = threadTpState ? *threadTpState->ranks.front() : *this;
        Data &weight = embeddingOwner.weight[languagePrefix + "embed_tokens.weight"];
        // A nearby restored checkpoint already covers this edit.
        const int gap = CanRecordPrefixSnapshot() ? MediaPrefixBoundary(*requestState) - restored : 0;
        const int mediaCut = gap >= std::max(2, GetPageLen()) ? gap : 0;
        for (int start = 0; start < length;) {
            int end = std::min(start + chunk, length);
            if (start < mediaCut) end = std::min(end, mediaCut);
            // Never split a visual item to create the last-token boundary.
            if (PrefixCacheEnabled() && !requestState->prefixImages.empty() && end == length &&
                end - start > 1 && restored + end - 1 >= requestState->mediaEnd) --end;
            Data ids, pos, tokenTypes, embedding, images, videos, mask;
            Qwen4SplitCpu(inputIds, 1, start, end, ids);
            Qwen4SplitCpu(positions, 1, start, end, pos);
            Qwen4SplitCpu(types, 1, start, end, tokenTypes);
            auto take = [&](const Data *values, int type, int &row, Data &part) -> const Data* {
                const int count = std::count(tags + start, tags + end, (float)type);
                if (!count) return nullptr;
                Q4Check(values && values->dims.size() >= 2, "Qwen4 media features missing.");
                const int axis = values->dims.size() - 2;
                Q4Check(row + count <= values->dims[axis], "Qwen4 media features too short.");
                Qwen4SplitCpu(*values, axis, row, row + count, part);
                row += count;
                return &part;
            };
            // Vision can run on another GPU. Look up text on its language rank
            // so the executor does not migrate that rank's embedding table.
            ApplyDeviceMap(embeddingOwner.deviceMap, 1, embeddingOwner.block_cnt);
            Embedding(ids, weight, embedding);
            MergeMultimodalFeaturesIntoText(tokenTypes, take(imageEmbeds, 1, imageRow, images),
                take(videoEmbeds, 2, videoRow, videos), embedding);
            if (!threadTpState && weight.dataDevice != CPU) embedding.ToDevice(weight.dataDevice, weight.dataDeviceIds);
            if (!attentionMask.dims.empty()) {
                Data rows;
                Split(attentionMask, -2, start, end, rows);
                Split(rows, -1, 0, restored + end, mask);
            }
            result = ForwardPrepared(1, ids, mask, pos, pastKeyValues, stepConfig,
                lastTokens, end == length ? retLogits : nullptr, &embedding);
            start = end;
        }
        return result;
    }

} // namespace q4core
