#include "core/environment.h"
#include "devices/cuda/linear_policy.cuh"
#include "core/generation.h"
#include "core/pages.h"
#include "core/weights.h"
#include "qwen4_ple_history.h"
#include "../../app/memory.h"
#include <climits>
#include "qwen4_exp.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/cuda-gguf-projections.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_tp.h"
#include "models/qwen4_paged_cache.h"
#include "devices/cpu/alivethreadpool.h"
#include "devices/disk/diskdevice.h"
#include "executor.h"
#include "gguf.h"
#include "utils.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/cudaworkspace.h"
#include "cuda_common.cuh"
#include "devices/cuda/linear_api.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/cuda-graph-workspace.h"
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
#include "qwen4_exp_staging.h"

#include "models/qwen4_prefill_capture.h"

namespace q4core {

    namespace {
        float Qwen4Silu(float value) {
            return value / (1.0f + std::exp(-value));
        }

    }

    static const std::vector<int> *PrefillHostTokens(const Data &inputIds, const std::vector<int> *tokens,
            std::vector<int> &storage) {
        const int seq = inputIds.dims[1];
        if (tokens && tokens->size() >= size_t(seq)) return tokens;
        Data converted;
        const Data *ids = &inputIds;
        if (ids->dataDevice != DataDevice::CPU || ids->dataType != DataType::FLOAT32) {
            ToDataType(inputIds, converted, DataType::FLOAT32);
            converted.ToDevice(DataDevice::CPU);
            ids = &converted;
        }
        if (!ids->cpuData) return nullptr;
        const auto *values = reinterpret_cast<const float *>(ids->cpuData);
        storage.resize(seq);
        for (int i = 0; i < seq; ++i) storage[i] = int(values[i] + 0.01f);
        return &storage;
    }

    bool Qwen4ExpModel::TryPrepareDiskPrefillPLE(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &embedding, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched, bool parallel) {
        // The reader and input shape are shared by all TP ranks.
        if (!pleDiskReader || inputIds.dims.size() != 2 || inputIds.dims[0] != 1 || inputIds.dims[1] <= 1 ||
            !pleNgramDiskWeight.isDiskWeight || pleNgramDiskWeight.dataType != FP8_E4M3 ||
            int64_t(ngramHeads) * ngramHeadDim != pleEmbedDim ||
            int64_t(inputIds.dims[1]) * pleEmbedDim > INT_MAX) return false;

        const int seq = inputIds.dims[1];
        const bool readsRows = !parallel || threadTpRank == 0;
        bool ready = hyperInput.dataDevice == CUDA && !hyperInput.multiDeviceData &&
                     (!parallel || state.processedTokens.size() == state.parallelPlePrefillLength);
        float scale = 0;
        if (ready && readsRows) {
            const auto it = weight.weight.find(languagePrefix + "layers." + std::to_string(pleLayer) +
                                               ".ple.ple_embedding.ngram_embedding.weight_scale");
            ready = it != weight.weight.end();
            if (ready) {
                it->second.ToDevice(CPU);
                if (it->second.dataType != FLOAT32) ToDataType(it->second, FLOAT32);
                ready = it->second.cpuData != nullptr;
                if (ready) scale = *reinterpret_cast<const float *>(it->second.cpuData);
            }
        }
        std::vector<int> extracted;
        const auto *tokens = ready ? PrefillHostTokens(inputIds, hostInputTokens, extracted) : nullptr;
        if (!(parallel ? ThreadTpAllTrue(tokens != nullptr) : tokens != nullptr)) return false;

        const size_t bytes = size_t(seq) * pleEmbedDim;
        int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
        int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
        DiskEmbeddingRowReader::Ticket lookup;
        const uint8_t *raw = nullptr;
        if (readsRows) {
            std::vector<int32_t> rows;
            rows.reserve(size_t(seq) * ngramHeads);
            for (int i = 0; i < seq; ++i) AppendPLEDiskRows((*tokens)[i], p1, p2, rows);
            if (prefetched && CoversPleRows(*prefetched, rows))
                lookup = *prefetched;
            else if (CoversPleRows(state.pleHint.read, rows))
                lookup = std::move(state.pleHint.read);
            else
                lookup = pleDiskReader->ReadAsync(rows);

            const auto &data = lookup.values.get();
            Q4Check(data.size() >= bytes && data.size() == lookup.rows.size() * size_t(ngramHeadDim),
                            "Qwen4 prefill FP8 PLE byte count mismatch.");
            raw = data.data();
            if (!state.pleHint.tokens.empty()) {
                const size_t end = state.pleHint.cursor + seq;
                if (end < state.pleHint.tokens.size() &&
                    std::equal(tokens->begin(), tokens->begin() + seq,
                               state.pleHint.tokens.begin() + state.pleHint.cursor)) {
                    state.pleHint.cursor = end;
                    const size_t n = std::min(size_t(state.pleHint.chunkSize), state.pleHint.tokens.size() - end);
                    rows.clear();
                    int next1 = p1, next2 = p2;
                    for (size_t i = 0; i < n; ++i)
                        AppendPLEDiskRows(state.pleHint.tokens[end + i], next1, next2, rows);
                    state.pleHint.read = pleDiskReader->ReadAsync(rows);
                } else {
                    state.pleHint = {};
                }
            }
            if (parallel) {
                threadTpOwner->sharedPleRawPtr = raw;
                threadTpOwner->sharedPleScale = scale;
            }
        } else {
            for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokens)[i], eosToken, p1, p2);
        }
        if (parallel) {
            threadTpOwner->Barrier();
            raw = threadTpOwner->sharedPleRawPtr;
            scale = threadTpOwner->sharedPleScale;
        }
        const int device = hyperInput.dataDeviceIds.empty() ? Q4CudaGetDevice() : hyperInput.dataDeviceIds.front();
        Q4CudaSetDevice(device);
        auto &stage = threadTpRank < 0 ? state.pleRawFp8Staging : threadTpOwner->prefillPleUpload[threadTpRank];
        if (!stage || stage->device != device) {
            stage = std::make_shared<PinnedInputStaging>();
            stage->device = device;
        }
        stage->ReserveHost(bytes);
        std::memcpy(stage->host, raw, bytes);
        embedding.dataType = FLOAT32;
        embedding.UpdateUnitSize();
        embedding.Resize({1, seq, pleEmbedDim});
        embedding.ToDevice(CUDA, {device}, false);
        embedding.Allocate(false);
        Q4Check(stage->DecodePLE(embedding, bytes, scale, device, true), "Qwen4 prefill FP8 PLE decode failed.");
        state.previousToken1 = p1;
        state.previousToken2 = p2;
        state.processedTokens.insert(state.processedTokens.end(), tokens->begin(), tokens->begin() + seq);
        if (parallel) state.parallelPlePrefillLength = state.processedTokens.size();
        // Rank zero owns the ticket until every rank has copied its rows.
        if (parallel) threadTpOwner->Barrier();
        return true;
    }

    void Qwen4ExpModel::RunThreadTpPLE(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &output, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched, bool packedPrefill) {
        if (packedPrefill &&
            inputIds.dims.size() == 2 && inputIds.dims[0] == 1 &&
            inputIds.dims[1] > 1 && inputIds.dims[1] <= 65535 &&
            hyperInput.dataDevice == DataDevice::CUDA && !hyperInput.multiDeviceData) {
            const int myDev = threadTpOwner->devices[threadTpRank];
            const int seq = inputIds.dims[1];
            const bool parallel = threadTpOwner->parallelPrefill &&
                (!threadTpOwner->hybrid.hostMoe || Qwen4ResidentExperts::Get(this));
            const bool parallelHistory = parallel && state.processedTokens.size() == state.parallelPlePrefillLength;
            auto finishPrefill = [&](Data &embedding, const std::vector<int> &tokens, int p1, int p2) {
                state.previousToken1 = p1;
                state.previousToken2 = p2;
                state.processedTokens.insert(state.processedTokens.end(), tokens.begin(), tokens.begin() + seq);
                if (parallelHistory) state.parallelPlePrefillLength = state.processedTokens.size();
                RunPLEProjection(embedding, hyperInput, state, output, nullptr);
            };
            // Every rank tracks the full history. Partition the lookups by row,
            // then gather the decoded vectors before the PLE projection.
            const int tpWorld = ThreadTpWorldSize();
            if (parallel && !pleDiskReader && seq >= 256 && seq % tpWorld == 0) {
                std::vector<int> extractedTokens;
                const auto *tokens = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                Data localEmbedding;
                int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                bool staged = false;
                if (tokens && parallelHistory) {
                    const int rows = seq / tpWorld;
                    const int first = threadTpRank * rows;
                    std::vector<std::array<int, 3>> keys;
                    keys.reserve(rows);
                    for (int i = 0; i < seq; ++i) {
                        const int token = (*tokens)[i];
                        if (i >= first && i < first + rows) keys.push_back({token, p1, p2});
                        AdvancePLEHistory(token, eosToken, p1, p2);
                    }
                    Q4CudaSetDevice(myDev);
                    auto &stage = PinnedInputStaging::ForDevice(threadTpOwner->prefillPleUpload[threadTpRank], myDev);
                    staged = StagePackedPLE(keys, stage, localEmbedding, {1, rows, pleEmbedDim}, myDev, true);
                }
                if (ThreadTpAllTrue(staged)) {
                    Data embedding;
                    Q4Check(ThreadTpAllGatherRows(localEmbedding, embedding), "Qwen4 TP PLE gather failed.");
                    finishPrefill(embedding, *tokens, p1, p2);
                    return;
                }
            }
            const bool readyLocal = EnsurePinnedPleContext(myDev);
            if (ThreadTpAllTrue(readyLocal)) {
                std::vector<int> extractedTokens;
                const auto *tokPtr = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                if (tokPtr) {
                    Q4CudaSetDevice(myDev);
                    int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                    int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                    int32_t histHost[2] = {p1, p2};
                    Data tokDev(DataType::INT32, {seq}), histDev(DataType::INT32, {2});
                    for (Data *t : {&tokDev, &histDev}) {
                        t->dataDevice = DataDevice::CUDA;
                        t->dataDeviceIds = {myDev};
                        t->Allocate(false);
                    }
                    Q4CudaCopyFromHostToDevice(tokDev.cudaData, const_cast<int *>(tokPtr->data()), size_t(seq) * sizeof(int32_t));
                    Q4CudaCopyFromHostToDevice(histDev.cudaData, histHost, 2 * sizeof(int32_t));
                    Data embedding(DataType::FLOAT32, {1, seq, pleEmbedDim});
                    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{myDev}, false);
                    embedding.Allocate(false);
                    if (Q4CudaQwen4GatherPinnedPle(pinnedPleCtx, tokDev.cudaData, histDev.cudaData,
                            embedding.cudaData, seq)) {
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, p1, p2);
                        finishPrefill(embedding, *tokPtr, p1, p2);
                        return;
                    }
                }
            }
        }
        Data diskEmbedding;
        if (packedPrefill && TryPrepareDiskPrefillPLE(hyperInput, inputIds, state, diskEmbedding, hostInputTokens,
                                                       prefetched, true)) {
            RunPLEProjection(diskEmbedding, hyperInput, state, output, nullptr);
            return;
        }
        // PLE consumes replicated residuals. One lookup/projection/convolution
        // followed by a broadcast avoids four identical host reads and pool use.
        if (threadTpRank == 0) {
            Data embedding;
            bool staged = false;
            if (packedPrefill && inputIds.dims.size() == 2 &&
                inputIds.dims[0] == 1 && inputIds.dims[1] > 1 && inputIds.dims[1] <= 65535 &&
                EnsurePinnedPleContext(threadTpOwner->devices.front())) {
                const int dev0 = threadTpOwner->devices.front();
                const int seq = inputIds.dims[1];
                std::vector<int> extractedTokens;
                const auto *tokPtr = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                if (tokPtr) {
                    Q4CudaSetDevice(dev0);
                    int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                    int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                    int32_t histHost[2] = {p1, p2};
                    Data tokDev(DataType::INT32, {seq}), histDev(DataType::INT32, {2});
                    for (Data *t : {&tokDev, &histDev}) {
                        t->dataDevice = DataDevice::CUDA;
                        t->dataDeviceIds = {dev0};
                        t->Allocate(false);
                    }
                    Q4CudaCopyFromHostToDevice(tokDev.cudaData, const_cast<int *>(tokPtr->data()), size_t(seq) * sizeof(int32_t));
                    Q4CudaCopyFromHostToDevice(histDev.cudaData, histHost, 2 * sizeof(int32_t));
                    embedding.dataType = DataType::FLOAT32;
                    embedding.UpdateUnitSize();
                    embedding.Resize({1, seq, pleEmbedDim});
                    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{dev0}, false);
                    embedding.Allocate(false);
                    if (Q4CudaQwen4GatherPinnedPle(pinnedPleCtx, tokDev.cudaData, histDev.cudaData,
                            embedding.cudaData, seq)) {
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, p1, p2);
                        state.previousToken1 = p1;
                        state.previousToken2 = p2;
                        state.processedTokens.insert(state.processedTokens.end(),
                            tokPtr->begin(), tokPtr->begin() + seq);
                        staged = true;
                    } else {
                        embedding.FreeSpace();
                    }
                }
            }
            if (!staged && packedPrefill && inputIds.dims[1] > 1 && hostInputTokens &&
                hostInputTokens->size() == size_t(inputIds.dims[1])) {
                staged = StagePackedPrefillPLE(*hostInputTokens, state, threadTpOwner->prefillPleUpload[0],
                                              embedding, threadTpOwner->devices.front());
            }
            RunPLE(hyperInput, inputIds, state, output, hostInputTokens, prefetched, nullptr,
                   staged ? &embedding : nullptr);
        } else {
            // PLE's recurrent history belongs to rank zero, but prefix
            // matching and speculative rollback need the tokens on every rank.
            const int count = inputIds.Count(0);
            if (hostInputTokens && (int)hostInputTokens->size() >= count) {
                state.processedTokens.insert(state.processedTokens.end(),
                    hostInputTokens->begin(), hostInputTokens->begin() + count);
            } else {
                Data idsCpu;
                ToDataType(inputIds, idsCpu, DataType::FLOAT32);
                idsCpu.ToDevice(DataDevice::CPU);
                const auto *ids = reinterpret_cast<const float *>(idsCpu.cpuData);
                for (int i = 0; i < count; ++i) {
                    state.processedTokens.push_back((int)(ids[i] + 0.01f));
                }
            }
            output.dataType = hyperInput.dataType;
            output.UpdateUnitSize();
            output.Resize(hyperInput.dims);
            output.ToDevice(DataDevice::CUDA,
                            std::vector<int>{threadTpOwner->devices[threadTpRank]}, false);
            output.Allocate(false);
        }
        Q4Check(output.Count(0) <= std::numeric_limits<int>::max(),
                        "Qwen4 TP PLE broadcast is too large.");
        threadTpOwner->Barrier();
        Q4NcclBroadcast(output.cudaData, output.Count(0), output.dataType,
                             threadTpOwner->devices.front(),
                             threadTpOwner->devices[threadTpRank]);
        threadTpOwner->Barrier();
    }

    void Qwen4ExpModel::MaterializePLEHostHistory(
            RequestState &state) {
        const int channels = this->hcCount * this->embed_dim;
        const int historyLength =
            (this->pleConvKernel - 1) * this->ngramSize;
        const size_t historyCount =
            (size_t)historyLength * channels;
        if (state.convHistory.size() != historyCount) {
            state.convHistory.assign(historyCount, 0.0f);
        }

        Q4Check(
            state.pleConvHistoryIndex == 0 ||
                state.pleConvHistoryIndex == 1,
            "Qwen4-Exp PLE device history has an invalid active index.");
        const std::shared_ptr<Data> &deviceHistory =
            state.pleConvHistoryTensors[state.pleConvHistoryIndex];
        if (deviceHistory == nullptr) {
            return;
        }
        Q4Check(
            deviceHistory->dataType == DataType::FLOAT32 &&
                deviceHistory->dims ==
                    std::vector<int>({historyLength, channels}) &&
                ((deviceHistory->dataDevice == DataDevice::CUDA &&
                  deviceHistory->cudaData != nullptr) ||
                 (deviceHistory->dataDevice == DataDevice::CPU &&
                  deviceHistory->cpuData != nullptr)),
            "Qwen4-Exp PLE device history is invalid.");

        Data hostHistory;
        hostHistory.CopyFrom(*deviceHistory);
        hostHistory.ToDevice(DataDevice::CPU);
        std::memcpy(state.convHistory.data(), hostHistory.cpuData,
                    historyCount * sizeof(float));
    }

    int64_t Qwen4ExpModel::PLEHashRow(const int *shifted, int head) const {
        const int ngram = head / this->headsPerNgram + 2;
        uint64_t mixedBits = (uint64_t)(int64_t)shifted[0] * this->pleMultipliers[0];
        for (int position = 1; position < ngram; ++position) {
            mixedBits ^= (uint64_t)(int64_t)shifted[position] * this->pleMultipliers[position];
        }
        int64_t mixedSigned;
        std::memcpy(&mixedSigned, &mixedBits, sizeof(mixedSigned));
        const int64_t vocab = this->pleHeadVocabSizes[head];
        int64_t remainder = mixedSigned % vocab;
        if (remainder < 0) remainder += vocab;
        return this->pleHeadOffsets[head] + remainder;
    }

    void Qwen4ExpModel::AppendPLEDiskRows(int token, int &previous1, int &previous2,
                                          std::vector<int32_t> &rows) const {
        const int shifted[3] = {token, previous1, previous2};
        for (int head = 0; head < ngramHeads; ++head) {
            rows.push_back(static_cast<int32_t>(PLEHashRow(shifted, head)));
        }
        AdvancePLEHistory(token, eosToken, previous1, previous2);
    }

    bool Qwen4ExpModel::EnsurePinnedPleContext(int device) {
        if (pinnedPleCtx && pinnedPleDevice == device) return true;
        if (pinnedPleTried && pinnedPleDevice == device) return false;
        if (pinnedPleCtx) {
            Q4CudaQwen4DestroyPinnedPle(pinnedPleCtx);
            pinnedPleCtx = nullptr;
        }
        pinnedPleTried = true;
        pinnedPleDevice = device;
        if (pleDiskReader || ngramShardCount <= 0 || ngramHeads <= 0 || headsPerNgram <= 0 ||
            ngramHeadDim <= 0 || int64_t(ngramHeads) * ngramHeadDim != pleEmbedDim ||
            pleMultipliers.size() < 3 || int(pleHeadVocabSizes.size()) != ngramHeads ||
            int(pleHeadOffsets.size()) != ngramHeads) {
            return false;
        }
        const std::string base = languagePrefix + "layers." + std::to_string(pleLayer) +
            ".ple.ple_embedding.ngram_embedding.";
        std::vector<const void *> hostPtrs;
        std::vector<size_t> shardBytes;
        hostPtrs.reserve(ngramShardCount);
        shardBytes.reserve(ngramShardCount);

        int rowsPerShard = 0;
        int pleFormat = -1;
        size_t rowBytes = 0;
        for (int i = 0; i < ngramShardCount; ++i) {
            auto it = weight.weight.find(base + "shard_" + std::to_string(i) + ".weight");
            if (it == weight.weight.end()) return false;
            Data &w = it->second;
            int shardFmt;
            size_t shardRowBytes;
            if (w.dataType == FP8_E4M3) {
                if (w.dataDevice != CPU || !w.cpuData) return false;
                shardFmt = FASTQ4_QWEN4_PLE_FP8_E4M3;
                shardRowBytes = size_t(ngramHeadDim);
            } else if (w.dataType == BFLOAT16) {
                if (w.dataDevice != CPU || !w.cpuData) return false;
                shardFmt = FASTQ4_QWEN4_PLE_BF16;
                shardRowBytes = size_t(ngramHeadDim) * sizeof(uint16_t);
            } else if (w.dataType == DATA_GGUF_FORMAT && ngramHeadDim % 32 == 0 &&
                       (w.ggmlType == GGML_TYPE_Q8_0 || w.ggmlType == GGML_TYPE_IQ4_NL)) {
                shardFmt = w.ggmlType == GGML_TYPE_Q8_0 ? FASTQ4_QWEN4_PLE_Q8_0 : FASTQ4_QWEN4_PLE_IQ4_NL;
                shardRowBytes = ggml_row_size((ggml_type)w.ggmlType, ngramHeadDim);
            } else {
                return false;
            }
            if (i == 0) {
                pleFormat = shardFmt;
                rowBytes = shardRowBytes;
            } else if (shardFmt != pleFormat || shardRowBytes != rowBytes) {
                return false;
            }
            if (w.isDiskWeight || w.multiDeviceData ||
                w.dims.size() != 2 || w.dims[0] <= 0 || w.dims[1] != ngramHeadDim) {
                return false;
            }
            if (w.dataDevice != CPU || !w.cpuData) w.ToDevice(DataDevice::CPU);
            if (!w.cpuData) return false;
            if (i == 0) rowsPerShard = w.dims[0];
            else if (w.dims[0] != rowsPerShard) return false;
            hostPtrs.push_back(w.cpuData);
            shardBytes.push_back(pleFormat == FASTQ4_QWEN4_PLE_FP8_E4M3
                ? w.GetBytes()
                : size_t(w.dims[0]) * rowBytes);
        }
        const float *lutPtr = nullptr;
        float lut[256];
        if (pleFormat == FASTQ4_QWEN4_PLE_FP8_E4M3) {
            auto scaleIt = weight.weight.find(base + "weight_scale");
            if (scaleIt == weight.weight.end()) return false;
            const Data &scaleW = scaleIt->second;
            if (scaleW.dataType != FLOAT32 || scaleW.dataDevice != CPU || !scaleW.cpuData) return false;
            static const FP8E4M3ToFP32Manager decoder;
            const float scale = *reinterpret_cast<const float *>(scaleW.cpuData);
            for (int i = 0; i < 256; ++i) lut[i] = decoder.dict[i] * scale;
            lutPtr = lut;
        }
        pinnedPleCtx = Q4CudaQwen4CreatePinnedPle(
            device, hostPtrs.data(), shardBytes.data(), ngramShardCount,
            rowsPerShard, ngramHeads, headsPerNgram, ngramHeadDim, eosToken,
            pleMultipliers.data(), int(pleMultipliers.size()),
            pleHeadVocabSizes.data(), pleHeadOffsets.data(), pleFormat, rowBytes, lutPtr);
        return pinnedPleCtx != nullptr;
    }

    bool Qwen4ExpModel::StagePackedPrefillPLE(const std::vector<int> &tokens, RequestState &state,
            std::shared_ptr<PinnedInputStaging> &staging, Data &embedding, int device) {
        int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
        int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
        std::vector<std::array<int, 3>> keys;
        keys.reserve(tokens.size());
        for (int token : tokens) {
            keys.push_back({token, p1, p2});
            AdvancePLEHistory(token, eosToken, p1, p2);
        }
        auto &upload = PinnedInputStaging::ForDevice(staging, device);
        if (!StagePackedPLE(keys, upload, embedding, {1, int(tokens.size()), pleEmbedDim}, device, true))
            return false;
        state.previousToken1 = p1;
        state.previousToken2 = p2;
        state.processedTokens.insert(state.processedTokens.end(), tokens.begin(), tokens.end());
        return true;
    }

    bool Qwen4ExpModel::StagePackedPLE(const std::vector<std::array<int,3>> &keys,
            PinnedInputStaging &staging, Data &destination, const std::vector<int> &dims, int device, bool overlapUpload) {
        auto &pleShards = staging.pleShards;
        auto &pleScale = staging.pleScale;
        if (pleShards.empty()) {
            const std::string base = languagePrefix + "layers." + std::to_string(pleLayer) +
                ".ple.ple_embedding.ngram_embedding.";
            std::vector<const Data*> shards;
            for (int i = 0; i < ngramShardCount; ++i) {
                auto it = weight.weight.find(base+"shard_"+std::to_string(i)+".weight");
                if (it == weight.weight.end()) return false;
                const Data &w = it->second;
                if (w.isDiskWeight || w.dataType != FP8_E4M3 || w.dataDevice != CPU || !w.cpuData ||
                    w.multiDeviceData || w.dims.size() != 2 || w.dims[0] <= 0 ||
                    w.dims[1] != ngramHeadDim) return false;
                shards.push_back(&w);
            }
            auto it = weight.weight.find(base+"weight_scale");
            if (shards.empty() || it == weight.weight.end()) return false;
            pleScale = &it->second;
            pleShards.swap(shards);
        }
        if (pleScale->dataType != FLOAT32 || pleScale->dataDevice != CPU || !pleScale->cpuData) return false;
        const size_t bytes = keys.size() * size_t(pleEmbedDim);
        if (keys.empty() || bytes > INT_MAX || int64_t(ngramHeads) * ngramHeadDim != pleEmbedDim ||
            (destination.cudaData && destination.Count(0) != bytes)) return false;
        staging.ReserveHost(bytes);
        auto *raw = static_cast<uint8_t*>(staging.host);
        const int rowsPerShard = pleShards.front()->dims[0];
        for (size_t i = 0; i < keys.size(); ++i) {
            for (int h = 0; h < ngramHeads; ++h) {
                const auto row = PLEHashRow(keys[i].data(), h);
                if (row < 0 || size_t(row/rowsPerShard) >= pleShards.size()) return false;
                const Data &shard = *pleShards[row/rowsPerShard];
                const int local = row % rowsPerShard;
                if (shard.dataDevice != CPU || !shard.cpuData || local >= shard.dims[0]) return false;
                std::memcpy(raw + i*pleEmbedDim + h*ngramHeadDim,
                            shard.cpuData + size_t(local)*ngramHeadDim, ngramHeadDim);
            }
        }
        if (destination.cudaData) {
            if (destination.dims != dims || destination.dataType != FLOAT32 ||
                destination.dataDeviceIds != std::vector<int>{device}) return false;
        } else if (!Qwen4PrepareDecodeGraphWorkspace(destination, FLOAT32, dims, device)) return false;
        return staging.DecodePLE(destination, bytes, *reinterpret_cast<const float*>(pleScale->cpuData),
                                 device, overlapUpload);
    }

    void Qwen4ExpModel::RunPLE(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &output, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched, Data *normalizedCapture,
            Data *preparedEmbedding) {
        Data localEmbedding;
        if (!preparedEmbedding) {
            PreparePLEEmbedding(hyperInput, inputIds, state, localEmbedding, hostInputTokens, prefetched);
            preparedEmbedding = &localEmbedding;
        }
        RunPLEProjection(*preparedEmbedding, hyperInput, state, output, normalizedCapture);
    }

    std::vector<float> Qwen4ExpModel::PLEEmbeddingRows(const Data &inputIds, RequestState &state,
            const std::vector<int> *hostInputTokens, const DiskEmbeddingRowReader::Ticket *prefetched) {
        Q4Check(inputIds.dims.size() == 2 && inputIds.dims[0] == 1,
                        "Qwen4-Exp PLE currently expects one request per forward.");
        const int batch = inputIds.dims[0];
        const int sequence = inputIds.dims[1];
        std::vector<int> convertedInputTokens;
        const int *ids = nullptr;
        if (hostInputTokens != nullptr &&
            hostInputTokens->size() >= (size_t)batch * sequence) {
            ids = hostInputTokens->data();
        } else {
            Data idsCpu;
            ToDataType(inputIds, idsCpu, DataType::FLOAT32);
            idsCpu.ToDevice(DataDevice::CPU);
            const float *values = reinterpret_cast<const float *>(
                idsCpu.cpuData);
            convertedInputTokens.resize((size_t)batch * sequence);
            for (size_t i = 0; i < convertedInputTokens.size(); i++) {
                convertedInputTokens[i] = (int)(values[i] + 0.01f);
            }
            ids = convertedInputTokens.data();
        }
        state.processedTokens.insert(state.processedTokens.end(), ids, ids + sequence);

        auto &q8Cache = q8PleTable;
        std::call_once(q8Cache.initialized, [&]() {
            const std::string pfx = languagePrefix + "layers." +
                std::to_string(this->pleLayer) + ".ple.ple_embedding.ngram_embedding.";
            auto it0 = this->weight.weight.find(pfx + "shard_0.weight");
            if (it0 != this->weight.weight.end() && !it0->second.isDiskWeight &&
                it0->second.dataType == DataType::DATA_GGUF_FORMAT &&
                (ggml_type)it0->second.ggmlType == GGML_TYPE_Q8_0 &&
                it0->second.dims.size() == 2 && it0->second.dims[0] > 0 && it0->second.dims[1] == this->ngramHeadDim &&
                (this->ngramHeadDim % 32) == 0 && this->ngramShardCount > 0) {
                bool allOk = true;
                q8Cache.rowsPerShard = it0->second.dims[0];
                q8Cache.rowBytes = ggml_row_size(GGML_TYPE_Q8_0, this->ngramHeadDim);
                q8Cache.shardPtrs.resize(this->ngramShardCount);
                for (int si = 0; si < this->ngramShardCount; ++si) {
                    auto it = this->weight.weight.find(pfx + "shard_" + std::to_string(si) + ".weight");
                    if (it == this->weight.weight.end() || it->second.isDiskWeight ||
                        it->second.dataType != DataType::DATA_GGUF_FORMAT ||
                        (ggml_type)it->second.ggmlType != GGML_TYPE_Q8_0 ||
                        it->second.dims.size() != 2 || it->second.dims[0] != q8Cache.rowsPerShard ||
                        it->second.dims[1] != this->ngramHeadDim) {
                        allOk = false; break;
                    }
                    it->second.ToDevice(DataDevice::CPU);
                    if (!it->second.cpuData) { allOk = false; break; }
                    q8Cache.shardPtrs[si] = it->second.cpuData;
                }
                if (!allOk) q8Cache.shardPtrs.clear();
            }
        });

        if (!q8Cache.shardPtrs.empty() && this->ngramHeads <= 32) {
            std::vector<float> embeddings((size_t)batch * sequence * this->pleEmbedDim);
            const uint8_t *ptrs[512];
            int previous1 = state.previousToken1 < 0 ? this->eosToken : state.previousToken1;
            int previous2 = state.previousToken2 < 0 ? this->eosToken : state.previousToken2;
            static const auto q8ToFloat = ggml_type_to_float(GGML_TYPE_Q8_0);
            // Bound the prefetch window for long prompts. History crosses window boundaries.
            for (int base = 0; base < sequence; base += 16) {
                const int count = std::min(16, sequence - base);
                for (int i = 0; i < count; ++i) {
                    const int current = ids[base + i];
                    const int shifted[3] = {current, previous1, previous2};
                    for (int head = 0; head < this->ngramHeads; ++head) {
                        const int64_t globalRow = PLEHashRow(shifted, head);
                        Q4Check(globalRow >= 0 && globalRow / q8Cache.rowsPerShard < (int64_t)q8Cache.shardPtrs.size(),
                                        "Qwen4 PLE hash selected an invalid Q8 shard.");
                        const int si = int(globalRow / q8Cache.rowsPerShard);
                        const int64_t sr = globalRow % q8Cache.rowsPerShard;
                        const uint8_t *src = q8Cache.shardPtrs[si] + size_t(sr) * q8Cache.rowBytes;
                        ptrs[i * this->ngramHeads + head] = src;
#if defined(__GNUC__) || defined(__clang__)
                        __builtin_prefetch(src, 0, 0);
                        if (q8Cache.rowBytes > 64) __builtin_prefetch(src + 64, 0, 0);
                        if (q8Cache.rowBytes > 128) __builtin_prefetch(src + 128, 0, 0);
#endif
                    }
                    AdvancePLEHistory(current, this->eosToken, previous1, previous2);
                }
                float *dst = embeddings.data() + size_t(base) * this->pleEmbedDim;
                for (int i = 0; i < count * this->ngramHeads; ++i) {
                    q8ToFloat(ptrs[i], dst + size_t(i) * this->ngramHeadDim, this->ngramHeadDim);
                }
            }
            state.previousToken1 = previous1;
            state.previousToken2 = previous2;
            return embeddings;
        }
        const std::string ple = languagePrefix + "layers." +
            std::to_string(this->pleLayer) + ".ple.";
        const std::string embeddingPrefix = ple +
            "ple_embedding.ngram_embedding.";
        Data &firstShard = this->weight[embeddingPrefix + "shard_0.weight"];
        const bool fp8Embedding = firstShard.dataType == DataType::FP8_E4M3;
        const bool bf16Embedding = firstShard.dataType == DataType::BFLOAT16;
        const bool ggufEmbedding = firstShard.dataType == DataType::DATA_GGUF_FORMAT;
        const bool diskEmbedding = firstShard.isDiskWeight;
        Q4Check((fp8Embedding || bf16Embedding || ggufEmbedding) &&
                        firstShard.dims.size() == 2 &&
                        firstShard.dims[1] == this->ngramHeadDim,
                        "Qwen4-Exp PLE shard has an unexpected dtype or shape.");
        Q4Check(
            !diskEmbedding ||
                (this->pleNgramDiskWeight.isDiskWeight &&
                 this->pleNgramDiskWeight.dataType == firstShard.dataType &&
                 this->pleNgramDiskWeight.dims.size() == 2 &&
                 this->pleNgramDiskWeight.dims[1] == this->ngramHeadDim),
            "Qwen4-Exp disk PLE table was not initialized.");
        const int64_t rowsPerShard = firstShard.dims[0];

        float embeddingScale = 1.0f;
        if (fp8Embedding) {
            const std::string scaleName = embeddingPrefix + "weight_scale";
            auto scaleIt = this->weight.weight.find(scaleName);
            Q4Check(scaleIt != this->weight.weight.end(),
                            "Qwen4-Exp FP8 PLE shard is missing weight_scale.");
            Data &scaleWeight = scaleIt->second;
            scaleWeight.ToDevice(DataDevice::CPU);
            ToDataType(scaleWeight, DataType::FLOAT32);
            embeddingScale =
                reinterpret_cast<const float *>(scaleWeight.cpuData)[0];
        }
        static const FP8E4M3ToFP32Manager fp8Decoder;

        std::vector<float> embeddings((size_t)batch * sequence * this->pleEmbedDim);
        std::vector<int32_t> diskRows;
        if (diskEmbedding) {
            diskRows.resize((size_t)batch * sequence * this->ngramHeads);
        }
        int previous1 = state.previousToken1 < 0 ? this->eosToken : state.previousToken1;
        int previous2 = state.previousToken2 < 0 ? this->eosToken : state.previousToken2;
        for (int tokenIndex = 0; tokenIndex < sequence; tokenIndex++) {
            const int current = ids[tokenIndex];
            const int shifted[3] = {current, previous1, previous2};
            for (int head = 0; head < this->ngramHeads; ++head) {
                const int64_t globalRow = PLEHashRow(shifted, head);
                const size_t lookupIndex =
                    (size_t)tokenIndex * this->ngramHeads + head;
                if (diskEmbedding) {
                    Q4Check(
                        globalRow >= 0 &&
                            globalRow < this->pleNgramDiskWeight.dims[0],
                        "Qwen4-Exp PLE hash selected an invalid disk row.");
                    diskRows[lookupIndex] = (int32_t)globalRow;
                    continue;
                }
                const int shardIndex = (int)(globalRow / rowsPerShard);
                const int64_t shardRow = globalRow % rowsPerShard;
                Q4Check(shardIndex >= 0 &&
                                shardIndex < this->ngramShardCount,
                                "Qwen4-Exp PLE hash selected an invalid shard.");
                Data &shard = this->weight[embeddingPrefix + "shard_" +
                                           std::to_string(shardIndex) +
                                           ".weight"];
                shard.ToDevice(DataDevice::CPU);
                float *destination = embeddings.data() +
                    lookupIndex * this->ngramHeadDim;
                if (ggufEmbedding) {
                    const auto toFloat = ggml_type_to_float((ggml_type)shard.ggmlType);
                    Q4Check(toFloat != nullptr, "Qwen4 GGUF PLE type cannot be decoded.");
                    const size_t rowBytes = ggml_row_size((ggml_type)shard.ggmlType, ngramHeadDim);
                    toFloat(shard.cpuData + shardRow * rowBytes, destination, ngramHeadDim);
                } else if (fp8Embedding) {
                    const uint8_t *source = shard.cpuData +
                        (size_t)shardRow * this->ngramHeadDim;
                    for (int column = 0; column < this->ngramHeadDim; column++) {
                        destination[column] =
                            fp8Decoder.dict[source[column]] * embeddingScale;
                    }
                } else {
                    const uint16_t *source =
                        reinterpret_cast<const uint16_t *>(shard.cpuData) +
                        (size_t)shardRow * this->ngramHeadDim;
                    for (int column = 0; column < this->ngramHeadDim; column++) {
                        destination[column] =
                            BFloat16BitsToFloat32(source[column]);
                    }
                }
            }

            AdvancePLEHistory(current, this->eosToken, previous1, previous2);
        }
        state.previousToken1 = previous1;
        state.previousToken2 = previous2;

        if (diskEmbedding && pleDiskReader) {
            DiskEmbeddingRowReader::Ticket lookup;
            if (prefetched && CoversPleRows(*prefetched, diskRows)) {
                lookup = *prefetched;
            } else {
                lookup = pleDiskReader->ReadAsync(diskRows);
            }
            const auto &raw = lookup.values.get();
            const size_t rowBytes = pleDiskReader->RowBytes();
            Q4Check(raw.size() == lookup.rows.size() * rowBytes,
                            "Qwen4 PLE prefetched row size mismatch.\n");
            const auto toFloat = ggufEmbedding
                ? ggml_type_to_float((ggml_type)firstShard.ggmlType) : nullptr;
            Q4Check(!ggufEmbedding || toFloat, "Qwen4 GGUF PLE type cannot be decoded.\n");
            for (size_t row = 0; row < diskRows.size(); ++row) {
                const uint8_t *source = raw.data() + row * rowBytes;
                float *destination = embeddings.data() + row * this->ngramHeadDim;
                if (ggufEmbedding) {
                    toFloat(source, destination, this->ngramHeadDim);
                } else if (fp8Embedding) {
                    for (int c = 0; c < this->ngramHeadDim; ++c)
                        destination[c] = fp8Decoder.dict[source[c]] * embeddingScale;
                } else {
                    const auto *values = reinterpret_cast<const uint16_t *>(source);
                    for (int c = 0; c < this->ngramHeadDim; ++c)
                        destination[c] = BFloat16BitsToFloat32(values[c]);
                }
            }
        } else if (diskEmbedding) {
            Data lookupRows(DataType::INT32,
                            {batch, sequence, this->ngramHeads});
            lookupRows.Allocate(false);
            std::memcpy(lookupRows.cpuData, diskRows.data(),
                        diskRows.size() * sizeof(int32_t));
            Data diskValues;
            auto *executor = GetExecutor();
            executor->RunOnDevice(
                "disk", Op::EmbeddingDirect,
                {{"input", &lookupRows},
                 {"weight", &this->pleNgramDiskWeight},
                 {"output", &diskValues}},
                {}, {});
            Q4Check(
                diskValues.dataDevice == DataDevice::CPU &&
                    diskValues.cpuData != nullptr &&
                    diskValues.dataType == (ggufEmbedding ? DataType::FLOAT32 : firstShard.dataType) &&
                    diskValues.Count(0) ==
                        (uint64_t)diskRows.size() * this->ngramHeadDim,
                "Qwen4-Exp disk PLE lookup returned an invalid tensor.");

            const size_t valueCount =
                diskRows.size() * (size_t)this->ngramHeadDim;
            if (ggufEmbedding) {
                std::memcpy(embeddings.data(), diskValues.cpuData, valueCount * sizeof(float));
            } else if (fp8Embedding) {
                const uint8_t *source = diskValues.cpuData;
                for (size_t i = 0; i < valueCount; i++) {
                    embeddings[i] =
                        fp8Decoder.dict[source[i]] * embeddingScale;
                }
            } else {
                const uint16_t *source =
                    reinterpret_cast<const uint16_t *>(diskValues.cpuData);
                for (size_t i = 0; i < valueCount; i++) {
                    embeddings[i] = BFloat16BitsToFloat32(source[i]);
                }
            }
        }

        return embeddings;
    }

    void Qwen4ExpModel::PreparePLEEmbedding(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &embeddingData, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched) {
        const bool cudaPrefill = inputIds.dims.size() == 2 && inputIds.dims[0] == 1 && inputIds.dims[1] > 1 &&
            hyperInput.dataDevice == DataDevice::CUDA && !hyperInput.multiDeviceData;
        if (cudaPrefill && inputIds.dims[1] <= 65535) {
            const int dev = hyperInput.dataDeviceIds.empty() ? Q4CudaGetDevice() : hyperInput.dataDeviceIds[0];
            if (EnsurePinnedPleContext(dev)) {
                const int seq = inputIds.dims[1];
                std::vector<int> extractedTokens;
                const auto *tokPtr = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                if (tokPtr) {
                    Q4CudaSetDevice(dev);
                    int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                    int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                    const bool preAllocated = embeddingData.dataDevice == DataDevice::CUDA &&
                        embeddingData.cudaData != nullptr && !embeddingData.multiDeviceData &&
                        embeddingData.dataType == FLOAT32 &&
                        embeddingData.dims == std::vector<int>{1, seq, pleEmbedDim} &&
                        (embeddingData.dataDeviceIds.empty() || embeddingData.dataDeviceIds == std::vector<int>{dev});
                    if (!preAllocated) {
                        embeddingData.dataType = FLOAT32;
                        embeddingData.UpdateUnitSize();
                        embeddingData.Resize({1, seq, pleEmbedDim});
                        embeddingData.ToDevice(DataDevice::CUDA, std::vector<int>{dev}, false);
                        embeddingData.Allocate(false);
                    }
                    if (Q4CudaQwen4GatherPinnedPleFromHost(pinnedPleCtx, tokPtr->data(), p1, p2,
                            embeddingData.cudaData, seq)) {
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, p1, p2);
                        state.previousToken1 = p1;
                        state.previousToken2 = p2;
                        state.processedTokens.insert(state.processedTokens.end(),
                            tokPtr->begin(), tokPtr->begin() + seq);
                        return;
                    }
                    embeddingData.FreeSpace();
                }
            }
        }
        if (TryPrepareDiskPrefillPLE(hyperInput, inputIds, state, embeddingData, hostInputTokens, prefetched, false)) return;
        // Gather packed rows while the preceding PP layer runs on the GPU.
        if (cudaPrefill && !threadTpOwner && deviceMap.size() > 1 && !pleDiskReader &&
            hostInputTokens && hostInputTokens->size() == size_t(inputIds.dims[1]) &&
            !Q4CudaGraphIsCapturingFast()) {
            const int device = hyperInput.dataDeviceIds.empty() ? Q4CudaGetDevice() : hyperInput.dataDeviceIds.front();
            Qwen4CudaDeviceGuard guard({device});
            if (StagePackedPrefillPLE(*hostInputTokens, state, state.pleRawFp8Staging, embeddingData, device)) return;
        }
        auto embeddings = PLEEmbeddingRows(inputIds, state, hostInputTokens, prefetched);
        const int batch = inputIds.dims[0], sequence = inputIds.dims[1];
        embeddingData.dataType = FLOAT32;
        embeddingData.UpdateUnitSize();
        embeddingData.Resize({batch, sequence, pleEmbedDim});
        const bool directCuda = embeddingData.dataDevice == DataDevice::CUDA &&
            embeddingData.cudaData && !embeddingData.multiDeviceData;
        const bool tpStaging = threadTpRank == 0 && sequence == 1 && hostInputTokens &&
            hyperInput.dataDevice == DataDevice::CUDA;
        if (directCuda || tpStaging) {
            const int device = directCuda ? (embeddingData.dataDeviceIds.empty()
                ? Q4CudaGetDevice() : embeddingData.dataDeviceIds[0]) : threadTpOwner->devices[0];
            Q4CudaSetDevice(device);
            auto &staging = PinnedInputStaging::ForDevice(state.pleStaging, device);
            Data &destination = directCuda ? embeddingData : staging.storage;
            Q4Check(Qwen4PrepareDecodeGraphWorkspace(destination,
                DataType::FLOAT32, embeddingData.dims, device), "Qwen4 PLE CUDA allocation failed.");
            staging.Upload(destination, embeddings.data(), embeddingData.GetBytes());
            if (!directCuda) {
                embeddingData.FakeFrom(staging.storage, 0);
                embeddingData.Resize(staging.storage.dims);
                embeddingData.dataDeviceIds = {device};
            }
        } else
        {
            embeddingData.Allocate(false);
            std::memcpy(embeddingData.cpuData, embeddings.data(), embeddingData.GetBytes());
        }
    }

    void Qwen4ExpModel::ProjectPLEInputs(const std::string &ple, Data &embeddingData, const Data &hyperInput,
            Data &keyNormed, Data &queryNormed, Data &value) {
        Data key;
        Qwen4PrefillTemporaries({&key, &value, &keyNormed, &queryNormed});
        auto project = [&](Data &weight, Data &result) {
            if (qwen4IndependentDecode && qwen4::TryPleProjection(embeddingData, weight, result)) return;
            Linear(embeddingData, weight, Data(), result);
        };
        project(this->weight[ple + "key_proj.weight"], key);
        project(this->weight[ple + "value_proj.weight"], value);
        GroupedRMSNorm(key, this->weight[ple + "norm_key.weight"], keyNormed);
        GroupedRMSNorm(hyperInput, this->weight[ple + "norm_query.weight"],
                       queryNormed);

    }

    void Qwen4ExpModel::RunPLEProjection(Data &embeddingData, const Data &hyperInput,
            RequestState &state, Data &output, Data *normalizedCapture, bool stableHistory,
            Data *overrideHistoryIn, Data *overrideHistoryOut) {
        const std::string ple = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";
        auto project = [&](Data &embedding, const Data &hidden, Data &out) {
            Data value, keyNormed, queryNormed;
            ProjectPLEInputs(ple, embedding, hidden, keyNormed, queryNormed, value);
            RunPLEFromProjected(keyNormed, queryNormed, value, hidden, state, out,
                                normalizedCapture, stableHistory, overrideHistoryIn, overrideHistoryOut);
        };
        // Bound PLE scratch independently of the attention and MoE GEMMs.
        // A short final chunk must respect the tile used during warmup.
        const bool hybrid = executionMode == ExecutionMode::Hybrid;
        const bool compact = hybrid || (hyperInput.dims.size() == 3 &&
            Qwen4CompactTpPrefill(std::max(hyperInput.dims[1], GetChunkedPrefillSize())));
        const int tile = compact ? qwen4::CompactPleTileRows : qwen4::HyperPrefillTileRows;
        auto packedRows = [](const Data &x) {
            return x.dataDevice == CUDA && x.cudaData && Qwen4PackedPromptRows(x);
        };
        if (hyperInput.dims.size() == 3 && hyperInput.dims[1] > tile &&
            (executionMode == ExecutionMode::Gpu || hybrid) && !normalizedCapture && !stableHistory &&
            !overrideHistoryIn && !overrideHistoryOut && packedRows(hyperInput) && packedRows(embeddingData) &&
            hyperInput.dataType == FLOAT32 && embeddingData.dataType == FLOAT32 &&
            hyperInput.dims[1] == embeddingData.dims[1] && (FastQ4FixedPrefillCapture() || !Q4CudaGraphIsCapturingFast()) &&
            (hyperInput.dataDeviceIds.empty() || hyperInput.dataDeviceIds.front() == Q4CudaGetDevice()) &&
            (embeddingData.dataDeviceIds.empty() || embeddingData.dataDeviceIds.front() == Q4CudaGetDevice())) {
            // Each tile reads the preceding tile's convolution history on the same
            // stream. Only the residual output needs storage for the full chunk.
            const int rows = hyperInput.dims[1];
            Q4Check(Qwen4PrepareDecodeGraphWorkspace(output, FLOAT32, hyperInput.dims, Q4CudaGetDevice()),
                            "Qwen4 PLE prefill output allocation failed.");
            for (int first = 0; first < rows; first += tile) {
                const int count = std::min(tile, rows - first);
                Data embedding, hidden, result;
                Qwen4BatchView(embedding, embeddingData, first, count);
                Qwen4BatchView(hidden, hyperInput, first, count);
                Qwen4BatchView(result, output, first, count);
                project(embedding, hidden, result);
            }
            return;
        }
        project(embeddingData, hyperInput, output);
    }

    void Qwen4ExpModel::RunPLEFromProjected(Data &keyNormed, Data &queryNormed, Data &value,
            const Data &hyperInput, RequestState &state, Data &output,
            Data *normalizedCapture, bool stableHistory,
            Data *overrideHistoryIn, Data *overrideHistoryOut) {
        if (normalizedCapture) {
            normalizedCapture->dims.clear(); normalizedCapture->strides.clear();
        }
        const int batch = hyperInput.dims[0], sequence = hyperInput.dims[1];
        const std::string ple = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";

        // The ngram lookup above intentionally remains on the host.  Keep the
        // projection tail and the dilated short-convolution state on the
        // execution device for both prefill and decode.  This follows the
        // accelerator-resident short-conv cache used by vLLM while retaining
        // convHistory as a self-contained CPU snapshot/fallback image.
        if (keyNormed.dataDevice == DataDevice::CUDA &&
            queryNormed.dataDevice == DataDevice::CUDA &&
            value.dataDevice == DataDevice::CUDA) {
            const int channels = this->hcCount * this->embed_dim;
            const int dilation = this->ngramSize;
            const int historyLength =
                (this->pleConvKernel - 1) * dilation;
            if ((int)state.convHistory.size() != historyLength * channels) {
                state.convHistory.assign(
                    (size_t)historyLength * channels, 0.0f);
            }

            Q4Check(
                state.pleConvHistoryIndex == 0 ||
                    state.pleConvHistoryIndex == 1,
                "Qwen4-Exp PLE device history has an invalid active index.");
            std::vector<int> targetDeviceIds =
                keyNormed.dataDeviceIds;
            // Data::ToDevice canonicalizes an empty CUDA device list to the
            // current device. Canonicalize the producer metadata as well so
            // an otherwise identical request does not look like a device-map
            // migration on every token.
            if (targetDeviceIds.empty()) {
                targetDeviceIds = {Q4CudaGetDevice()};
            }
            auto sameHistoryDevice = [&](
                    const std::shared_ptr<Data> &history) {
                return history != nullptr &&
                    history->dataDevice == DataDevice::CUDA &&
                    history->dataDeviceIds == targetDeviceIds &&
                    history->dataType == DataType::FLOAT32 &&
                    history->dims ==
                        std::vector<int>({historyLength, channels}) &&
                    history->cudaData != nullptr;
            };

            const int currentIndex = state.pleConvHistoryIndex;
            if (state.pleConvHistoryTensors[currentIndex] != nullptr &&
                !sameHistoryDevice(
                    state.pleConvHistoryTensors[currentIndex])) {
                // A device-map change is a compatibility boundary.  Preserve
                // the latest state once, then rebuild both buffers on the new
                // execution device.
                MaterializePLEHostHistory(state);
                state.pleConvHistoryTensors[0].reset();
                state.pleConvHistoryTensors[1].reset();
                state.pleConvHistoryIndex = 0;
            }

            if (!sameHistoryDevice(
                    state.pleConvHistoryTensors[
                        state.pleConvHistoryIndex])) {
                state.pleConvHistoryTensors[
                    state.pleConvHistoryIndex] =
                    std::make_shared<Data>(
                        DataType::FLOAT32,
                        std::vector<int>({historyLength, channels}),
                        state.convHistory);
                state.pleConvHistoryTensors[
                    state.pleConvHistoryIndex]->ToDevice(
                        DataDevice::CUDA, targetDeviceIds);
            }
            const int nextIndex = 1 - state.pleConvHistoryIndex;
            if (!sameHistoryDevice(
                    state.pleConvHistoryTensors[nextIndex])) {
                state.pleConvHistoryTensors[nextIndex] =
                    std::make_shared<Data>(
                        DataType::FLOAT32,
                        std::vector<int>({historyLength, channels}));
                state.pleConvHistoryTensors[nextIndex]->ToDevice(
                    DataDevice::CUDA, targetDeviceIds, false);
            }

            Data gatedData, localNormalized;
            Qwen4PrefillTemporaries({&gatedData, &localNormalized});
            Data &normalized = normalizedCapture != nullptr
                ? *normalizedCapture : localNormalized;
            // The residual may be half precision while PLE projections use
            // float32. Preserve the rounded norm values and keep the gate on
            // CUDA instead of silently falling back to a host conversion.
            ToDataType(queryNormed, keyNormed.dataType);
            ToDataType(value, keyNormed.dataType);
            Data &normWeight = this->weight[ple + "norm_conv.weight"];
            bool fusedGateNorm = false;
            fusedGateNorm = threadTpRank >= 0 && sequence >= 128 && !normalizedCapture && !stableHistory &&
                qwen4::TryPlePrefillGateNorm(keyNormed, queryNormed, value, normWeight,
                                            gatedData, normalized, hcCount, rms_norm_eps);
            if (!fusedGateNorm) {
                q4core::Qwen4PLEGate(keyNormed, queryNormed, value, this->hcCount, gatedData);
                GroupedRMSNorm(gatedData, normWeight, normalized);
            }

            Data &convWeight = this->weight[ple + "conv1d.weight"];
            if (convWeight.dataType != DataType::FLOAT32) {
                convWeight.ToDevice(DataDevice::CPU);
                ToDataType(convWeight, DataType::FLOAT32);
            }
            convWeight.ToDevice(normalized.dataDevice);
            Q4Check(
                convWeight.dims.size() == 3 &&
                convWeight.dims[0] == channels &&
                convWeight.dims.back() == this->pleConvKernel,
                "Qwen4-Exp PLE convolution weight has an invalid shape.");

            if (overrideHistoryIn && overrideHistoryOut) {
                q4core::Qwen4PLECausalConv(
                    normalized, gatedData, convWeight,
                    *overrideHistoryIn,
                    this->pleConvKernel, dilation, output,
                    *overrideHistoryOut);
            } else {
                q4core::Qwen4PLECausalConv(
                    normalized, gatedData, convWeight,
                    *state.pleConvHistoryTensors[
                        state.pleConvHistoryIndex],
                    this->pleConvKernel, dilation, output,
                    *state.pleConvHistoryTensors[nextIndex]);
                if (stableHistory) {
                    auto &current = *state.pleConvHistoryTensors[state.pleConvHistoryIndex];
                    Q4Check(Q4CudaCopyFromDeviceToDeviceAsyncCurrentThread(current.cudaData,
                        state.pleConvHistoryTensors[nextIndex]->cudaData, current.GetBytes()),
                        "Qwen4 PLE graph history commit failed");
                } else
                    state.pleConvHistoryIndex = nextIndex;
            }
            ToDataType(output, hyperInput.dataType);
            output.ToDevice(hyperInput.dataDevice);
            return;
        }

        // CPU and other generic device fallbacks consume the host image.
        // Materialize only at this boundary; ordinary CUDA forwards never
        // synchronize the persistent history back to the host.
        MaterializePLEHostHistory(state);
        state.pleConvHistoryTensors[0].reset();
        state.pleConvHistoryTensors[1].reset();
        state.pleConvHistoryIndex = 0;

        Data keyCpu, queryCpu, valueCpu;
        ToDataType(keyNormed, keyCpu, DataType::FLOAT32);
        ToDataType(queryNormed, queryCpu, DataType::FLOAT32);
        ToDataType(value, valueCpu, DataType::FLOAT32);
        keyCpu.ToDevice(DataDevice::CPU);
        queryCpu.ToDevice(DataDevice::CPU);
        valueCpu.ToDevice(DataDevice::CPU);
        const float *keyValues = reinterpret_cast<const float *>(keyCpu.cpuData);
        const float *queryValues = reinterpret_cast<const float *>(queryCpu.cpuData);
        const float *values = reinterpret_cast<const float *>(valueCpu.cpuData);

        const int channels = this->hcCount * this->embed_dim;
        std::vector<float> gated((size_t)sequence * channels);
        const float inverseSqrtHidden = 1.0f / std::sqrt((float)this->embed_dim);
        for (int token = 0; token < sequence; token++) {
            for (int stream = 0; stream < this->hcCount; stream++) {
                const size_t base = (size_t)token * channels +
                                    (size_t)stream * this->embed_dim;
                float dot = 0.0f;
                for (int column = 0; column < this->embed_dim; column++) {
                    dot += keyValues[base + column] *
                           queryValues[base + column];
                }
                float gate = dot * inverseSqrtHidden;
                if (gate != 0.0f) {
                    gate = std::copysign(
                        std::sqrt(std::max(std::fabs(gate), 1e-6f)), gate);
                }
                const float probability = 1.0f / (1.0f + std::exp(-gate));
                const float *tokenValue = values +
                    (size_t)token * this->embed_dim;
                for (int column = 0; column < this->embed_dim; column++) {
                    gated[base + column] = probability * tokenValue[column];
                }
            }
        }

        Data gatedData(DataType::FLOAT32,
                       {batch, sequence, channels}, gated);
        Data normalized;
        GroupedRMSNorm(gatedData, this->weight[ple + "norm_conv.weight"],
                       normalized);
        Data normalizedCpu;
        ToDataType(normalized, normalizedCpu, DataType::FLOAT32);
        normalizedCpu.ToDevice(DataDevice::CPU);
        const float *normalizedValues =
            reinterpret_cast<const float *>(normalizedCpu.cpuData);

        Data &convWeight = this->weight[ple + "conv1d.weight"];
        convWeight.ToDevice(DataDevice::CPU);
        ToDataType(convWeight, DataType::FLOAT32);
        Q4Check(convWeight.dims.size() == 3 &&
                        convWeight.dims[0] == channels &&
                        convWeight.dims.back() == this->pleConvKernel,
                        "Qwen4-Exp PLE convolution weight has an invalid shape.");
        const float *kernel = reinterpret_cast<const float *>(convWeight.cpuData);
        const int dilation = this->ngramSize;
        const int historyLength = (this->pleConvKernel - 1) * dilation;
        if ((int)state.convHistory.size() != historyLength * channels) {
            state.convHistory.assign((size_t)historyLength * channels, 0.0f);
        }

        std::vector<float> result((size_t)sequence * channels);
        for (int token = 0; token < sequence; token++) {
            for (int channel = 0; channel < channels; channel++) {
                float sum = 0.0f;
                for (int tap = 0; tap < this->pleConvKernel; tap++) {
                    const int relative = token - historyLength + tap * dilation;
                    float sample = 0.0f;
                    if (relative >= 0) {
                        sample = normalizedValues[(size_t)relative * channels +
                                                  channel];
                    } else {
                        sample = state.convHistory[
                            (size_t)(historyLength + relative) * channels +
                            channel];
                    }
                    sum += sample * kernel[(size_t)channel * this->pleConvKernel + tap];
                }
                const size_t index = (size_t)token * channels + channel;
                result[index] = gated[index] + Qwen4Silu(sum);
            }
        }

        std::vector<float> newHistory((size_t)historyLength * channels);
        for (int history = 0; history < historyLength; history++) {
            const int sourceToken = sequence - historyLength + history;
            const float *source;
            if (sourceToken >= 0) {
                source = normalizedValues + (size_t)sourceToken * channels;
            } else {
                source = state.convHistory.data() +
                    (size_t)(historyLength + sourceToken) * channels;
            }
            std::memcpy(newHistory.data() + (size_t)history * channels,
                        source, (size_t)channels * sizeof(float));
        }
        state.convHistory.swap(newHistory);

        output.CopyFrom(Data(DataType::FLOAT32,
                             {batch, sequence, channels}, result));
        ToDataType(output, hyperInput.dataType);
        output.ToDevice(hyperInput.dataDevice);
    }

} // namespace q4core
