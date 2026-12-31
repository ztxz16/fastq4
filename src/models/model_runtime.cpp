//
// Created by huangyuyang on 6/25/23.
//

#include "core/generation.h"
#include "core/pages.h"
#include "core/weights.h"
#include "model_runtime.h"
#include "parallel/model.h"
#include "devices/disk/diskdevice.h"
#include "utils.h"
#include "utils/cuda_cache_budget.h"
#include "utils/inference_trace.h"
#include "utils/dense_id_set.h"
#include "utils/paged_prefix_preview.h"
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <climits>
#include <algorithm>
#include <chrono>
#include <exception>
#include <set>
#include <tuple>
#include <unordered_set>

#include "cuda_common.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/sampling_api.cuh"
#include "devices/cuda/cudaworkspace.h"

namespace q4core {
    namespace {
        // Only model-owned, persistent pools can outlive graph capture.
        static std::vector<PagedCacheManager *> ExpertPagePools(ModelRuntime &model) {
            std::vector<PagedCacheManager *> pools;
            if (GetMoeCudaCacheBytes() && !model.kvMemConfig.enabled) {
                std::vector<PagedCacheManager *> additional;
                model.AppendAuxiliaryKVPagePools(additional);
                std::unordered_set<PagedCacheManager *> seen;
                auto add = [&](PagedCacheManager *pool) {
                    if (pool && pool->pageLoan && seen.insert(pool).second) pools.push_back(pool);
                };
                for (auto *pool : additional) add(pool);
                for (int layer = 0; layer < model.block_cnt; ++layer)
                    for (bool key : {true, false})
                        for (auto ref : model.GetPagedKVCacheManagers(layer, key)) add(ref.second);
            }
            return pools;
        }

        static void RelendExpertPages(ModelRuntime &model) {
            for (auto *pool : ExpertPagePools(model)) pool->RelendFreePages();
        }

        // Only the single-request forward splits a long text input into chunks.
        // A restored prefix already owns a request slot and can enter the decode
        // pass with many prompt tokens still to consume.
        static bool CanBatchUnchunkedInput(const std::vector<int> &selectedLens,
                                           size_t inputLength, int chunkSize) {
            return chunkSize <= 0 || selectedLens.empty() ||
                (selectedLens.front() <= chunkSize && inputLength <= (size_t)chunkSize);
        }

        static void SplitPrefillInput(const Data &input, int start, int count, Data &output) {
            // Keep host token/position metadata on the host while chunking.
            // Dispatching Split to GPU0 makes TP workers clone and peer-copy
            // each chunk, introducing cross-device synchronization before use.
            if (input.dataDevice == DataDevice::CPU && input.dataType == FLOAT32 &&
                input.dims.size() == 2 && input.dims[0] == 1 && input.cpuData &&
                input.strides.size() == 2 && input.strides[1] == 1) {
                Data view(FLOAT32, {1, count}, DataDevice::CPU,
                          input.cpuData + (size_t)start * sizeof(float));
                output.CopyFrom(view);
            } else {
                Split(input, 1, start, start + count, output);
            }
        }

        static void SetSamplingHistory(LastTokensManager &manager, size_t row,
                                       const GenerationConfig &config, const LastTokensUnit &history) {
            if (manager.units.size() <= row) manager.units.resize(row + 1);
            if (config.NeedsTokenHistory()) {
                manager.units[row] = history;
            } else {
                // Preserve row alignment and last_n for fallback samplers,
                // without copying unused tree nodes or replacing the queue.
                manager.units[row].Init(config.last_n);
            }
        }

        static std::vector<float>* CreatePendingResultLogits(const GenerationConfig &config) {
            return config.output_logits ? new std::vector<float>() : nullptr;
        }

        static void QueueGeneratedResultLogits(ResponseContext *ctx,
                                               std::vector<std::vector<float>*> &logits,
                                               int index) {
            if (ctx == nullptr || index < 0 || index >= (int)logits.size() || logits[index] == nullptr) {
                return;
            }
            ctx->resultLogits.push(logits[index]);
            logits[index] = nullptr;
        }

        static void ReleasePendingResultLogits(std::vector<std::vector<float>*> &logits) {
            for (auto *&item : logits) {
                delete item;
                item = nullptr;
            }
        }

        static void ReleasePagedCachePages(Data &cache, bool clearDims = false) {
            auto *detail = inference_trace::CurrentDetail();
            inference_trace::DetailSpan releaseTrace("release.descriptors", detail);
            // A TP root can mirror a local shard, and views may partially
            // overlap. Deduplicate by physical pool/page, preserving first-use
            // release order without allocating a tree node for every page.
            struct PageMarks {
                std::vector<uint64_t> words;
                std::vector<size_t> touched;
                std::vector<int> pages;
                void Begin(int count) {
                    for (size_t word : touched) words[word] = 0;
                    touched.clear(); pages.clear();
                    if (words.size() < ((size_t)count + 63) / 64) words.resize(((size_t)count + 63) / 64);
                }
                void Add(int page) {
                    const size_t word = (size_t)page / 64;
                    const uint64_t bit = uint64_t(1) << (page % 64);
                    if (words[word] & bit) return;
                    if (!words[word]) touched.push_back(word);
                    words[word] |= bit;
                    pages.push_back(page);
                }
            };
            static thread_local PageMarks marks;
            std::vector<Data *> descriptors;
            descriptors.reserve(1 + cache.multiDeviceDatas.size());
            descriptors.push_back(&cache);
            if (cache.multiDeviceData)
                for (auto &entry : cache.multiDeviceDatas)
                    if (entry.second) descriptors.push_back(entry.second);
            std::vector<PagedCacheManager *> pools;
            pools.reserve(descriptors.size());
            for (auto *view : descriptors) {
                if (!ReleaseKvMemCache(*view) && view->isPagedKVCache &&
                    view->pagedKVCacheData && !view->pageIndex.empty() &&
                    std::find(pools.begin(), pools.end(), view->pagedKVCacheData) == pools.end())
                    pools.push_back(view->pagedKVCacheData);
            }
            if (detail) {
                detail->Count("release.descriptor_count", descriptors.size());
                detail->Count("release.pool_count", pools.size());
            }
            for (auto *pool : pools) {
                releaseTrace.Next("release.deduplicate");
                marks.Begin(pool->maxPages);
                for (auto *view : descriptors) {
                    if (!view->isPagedKVCache || view->pagedKVCacheData != pool) continue;
                    for (int page : view->pageIndex) marks.Add(page);
                }
                if (detail) detail->Count("release.page_count", marks.pages.size());
                releaseTrace.Next("release.manager");
                pool->ReleasePageIndices(marks.pages);
                releaseTrace.Next("release.clear_views");
                for (auto *view : descriptors)
                    if (view->isPagedKVCache && view->pagedKVCacheData == pool) {
                        view->pageIndex.clear(); view->lastPageLen = 0;
                    }
            }
            if (clearDims) for (auto *view : descriptors) view->dims.clear();
        }

        static bool ToolCallConstraintStartsWith(const std::string &text, const std::string &prefix) {
            return text.size() >= prefix.size() &&
                   memcmp(text.data(), prefix.data(), prefix.size()) == 0;
        }

        static bool ContainsToolCallPrefix(
                const std::vector<std::string> &prefixes,
                const std::string &target) {
            return std::find(prefixes.begin(), prefixes.end(), target) !=
                   prefixes.end();
        }

        static void KeepLaterPosition(std::string::size_type candidate,
                                      std::string::size_type &position) {
            if (position == std::string::npos ||
                (candidate != std::string::npos && candidate > position)) {
                position = candidate;
            }
        }

        static bool FindLastPrefix(const std::string &text,
                                   const std::vector<std::string> &prefixes,
                                   std::string::size_type &bestPos,
                                   const std::string **bestPrefix) {
            bestPos = std::string::npos;
            *bestPrefix = nullptr;
            for (const auto &prefix : prefixes) {
                if (prefix.empty()) {
                    continue;
                }
                auto pos = text.rfind(prefix);
                if (pos == std::string::npos) {
                    continue;
                }
                if (bestPos == std::string::npos || pos > bestPos) {
                    bestPos = pos;
                    *bestPrefix = &prefix;
                }
            }
            return *bestPrefix != nullptr;
        }

        static bool FindLastPrefixBefore(const std::string &text,
                                         const std::vector<std::string> &prefixes,
                                         std::string::size_type exclusiveEnd,
                                         std::string::size_type &bestPos) {
            bestPos = std::string::npos;
            if (exclusiveEnd == std::string::npos || exclusiveEnd > text.size()) {
                exclusiveEnd = text.size();
            }
            for (const auto &prefix : prefixes) {
                if (prefix.empty() || exclusiveEnd < prefix.size()) {
                    continue;
                }
                auto pos = text.rfind(prefix, exclusiveEnd - prefix.size());
                if (pos == std::string::npos) {
                    continue;
                }
                if (bestPos == std::string::npos || pos > bestPos) {
                    bestPos = pos;
                }
            }
            return bestPos != std::string::npos;
        }

        static std::string::size_type FindLastNeedleBefore(
                const std::string &text,
                const std::vector<std::string> &needles,
                std::string::size_type exclusiveEnd) {
            std::string::size_type bestPos = std::string::npos;
            if (exclusiveEnd == std::string::npos || exclusiveEnd > text.size()) {
                exclusiveEnd = text.size();
            }
            for (const auto &needle : needles) {
                if (needle.empty() || exclusiveEnd < needle.size()) {
                    continue;
                }
                auto pos = text.rfind(needle, exclusiveEnd - needle.size());
                if (pos == std::string::npos) {
                    continue;
                }
                if (bestPos == std::string::npos || pos > bestPos) {
                    bestPos = pos;
                }
            }
            return bestPos;
        }

        static bool HasUnclosedToolCallParameterBefore(
                const std::string &text,
                const GenerationConfig &config,
                std::string::size_type invokePos,
                std::string::size_type parameterPos) {
            std::string::size_type previousParameterPos = std::string::npos;
            if (!FindLastPrefixBefore(text, config.tool_call_parameter_name_prefixes,
                                      parameterPos, previousParameterPos) ||
                previousParameterPos < invokePos) {
                return false;
            }

            static const std::vector<std::string> dsmlParameterCloseTags = {
                    "</｜DSML｜parameter>",
                    "</｜DSML｜ parameter>",
                    "</\\DSML\\ parameter>",
                    "</\\DSML\\parameter>",
            };
            auto closePos = FindLastNeedleBefore(
                text, dsmlParameterCloseTags, parameterPos);
            if (ContainsToolCallPrefix(
                    config.tool_call_parameter_name_prefixes,
                    "<parameter name=\"")) {
                static const std::vector<std::string> dotsParameterCloseTags = {
                    "</parameter>",
                };
                KeepLaterPosition(
                    FindLastNeedleBefore(
                        text, dotsParameterCloseTags, parameterPos),
                    closePos);
            }
            if (closePos != std::string::npos && closePos > previousParameterPos) {
                return false;
            }
            return true;
        }

        static bool FindActiveToolCallNamePartial(const std::string &text,
                                                  const GenerationConfig &config,
                                                  std::string &partial) {
            if (!config.tool_call_name_constraint_enabled ||
                config.tool_call_allowed_names.empty() ||
                config.tool_call_invoke_name_prefixes.empty()) {
                return false;
            }
            const std::string terminator =
                    config.tool_call_name_terminator.empty() ? "\"" : config.tool_call_name_terminator;
            std::string::size_type bestPos = std::string::npos;
            const std::string *bestPrefix = nullptr;
            if (!FindLastPrefix(text, config.tool_call_invoke_name_prefixes,
                                bestPos, &bestPrefix)) {
                return false;
            }
            auto nameStart = bestPos + bestPrefix->size();
            if (text.find(terminator, nameStart) != std::string::npos) {
                return false;
            }
            partial = text.substr(nameStart);
            return true;
        }

        static bool FindActiveToolCallInvokeName(const std::string &text,
                                                 const GenerationConfig &config,
                                                 std::string &toolName,
                                                 std::string::size_type &invokePos) {
            if (config.tool_call_invoke_name_prefixes.empty()) {
                return false;
            }
            const std::string terminator =
                    config.tool_call_name_terminator.empty() ? "\"" : config.tool_call_name_terminator;
            std::string::size_type bestPos = std::string::npos;
            const std::string *bestPrefix = nullptr;
            if (!FindLastPrefix(text, config.tool_call_invoke_name_prefixes,
                                bestPos, &bestPrefix)) {
                return false;
            }
            auto nameStart = bestPos + bestPrefix->size();
            auto terminatorPos = text.find(terminator, nameStart);
            if (terminatorPos == std::string::npos) {
                return false;
            }
            static const std::vector<std::string> dsmlInvokeCloseTags = {
                "</｜DSML｜invoke>",
                "</｜DSML｜ invoke>",
                "</\\DSML\\ invoke>",
                "</\\DSML\\invoke>",
            };
            auto closePos = FindLastNeedleBefore(
                text, dsmlInvokeCloseTags, text.size());
            if (ContainsToolCallPrefix(
                    config.tool_call_invoke_name_prefixes,
                    "<invoke name=\"")) {
                static const std::vector<std::string> dotsInvokeCloseTags = {
                    "</invoke>",
                };
                KeepLaterPosition(
                    FindLastNeedleBefore(
                        text, dotsInvokeCloseTags, text.size()),
                    closePos);
            }
            if (closePos != std::string::npos && closePos > bestPos) {
                return false;
            }
            toolName = text.substr(nameStart, terminatorPos - nameStart);
            invokePos = bestPos;
            return !toolName.empty();
        }

        static bool FindActiveToolCallParameterNamePartial(
                const std::string &text,
                const GenerationConfig &config,
                std::string &partial,
                std::vector<std::string> &allowedNames) {
            if (!config.tool_call_parameter_name_constraint_enabled ||
                config.tool_call_allowed_parameter_names.empty() ||
                config.tool_call_parameter_name_prefixes.empty()) {
                return false;
            }
            std::string toolName;
            std::string::size_type invokePos = std::string::npos;
            if (!FindActiveToolCallInvokeName(text, config, toolName, invokePos)) {
                return false;
            }
            auto allowedIt = config.tool_call_allowed_parameter_names.find(toolName);
            if (allowedIt == config.tool_call_allowed_parameter_names.end() ||
                allowedIt->second.empty()) {
                return false;
            }
            std::string::size_type parameterPos = std::string::npos;
            const std::string *parameterPrefix = nullptr;
            if (!FindLastPrefix(text, config.tool_call_parameter_name_prefixes,
                                parameterPos, &parameterPrefix)) {
                return false;
            }
            if (parameterPos == std::string::npos || parameterPos < invokePos) {
                return false;
            }
            if (HasUnclosedToolCallParameterBefore(text, config,
                                                   invokePos, parameterPos)) {
                return false;
            }
            const std::string terminator =
                    config.tool_call_name_terminator.empty() ? "\"" : config.tool_call_name_terminator;
            auto nameStart = parameterPos + parameterPrefix->size();
            if (text.find(terminator, nameStart) != std::string::npos) {
                return false;
            }
            partial = text.substr(nameStart);
            allowedNames = allowedIt->second;
            return true;
        }

        static bool IsToolCallEnumTokenAllowed(const std::string &partial,
                                               const std::string &tokenText,
                                               const std::vector<std::string> &allowedValues,
                                               const std::string &terminator) {
            if (tokenText.empty()) {
                return false;
            }
            std::string combined = partial + tokenText;
            auto terminatorPos = combined.find(terminator);
            std::string namePart = terminatorPos == std::string::npos ?
                                   combined : combined.substr(0, terminatorPos);
            for (const auto &name : allowedValues) {
                if (terminatorPos != std::string::npos) {
                    if (namePart == name) {
                        return true;
                    }
                    continue;
                }
                if (ToolCallConstraintStartsWith(name, namePart)) {
                    return true;
                }
            }
            return false;
        }

        static void PrintLoopProfile(const char *loopName,
                                     const std::vector<int> &seqLens,
                                     int outputTokens,
                                     const std::chrono::system_clock::time_point &startTime) {
            PrintProfiler();
            int total = 0;
            for (int len : seqLens) {
                total += len;
            }
            float spend = GetSpan(startTime, std::chrono::system_clock::now());
            float tokenPerSecond = spend > 0.0f ? (float)total / spend : 0.0f;
            printf("[q4core-profile] loop = %s, batch = %d, input tokens = %d, output tokens = %d, spend = %f s, tokens / s = %f\n",
                   loopName, (int)seqLens.size(), total, outputTokens, spend, tokenPerSecond);
        }
    }

    static int NormalizeMaxBatchByModelCapability(ModelRuntime *model, int maxBatch) {
        if (model != nullptr && !model->canDoBatchForward && !model->canDoConcurrentForward) {
            model->maxBatch = 1;
            return 1;
        }
        return maxBatch;
    }

    int ResponseContextDict::CreateHandle() {
        std::lock_guard<std::mutex> lock(locker);
        // Cancelled async fetches may outlive removal. Do not immediately
        // recycle their handle for the next request (the ABA problem).
        int newId;
        do {
            newId = nextHandle;
            nextHandle = nextHandle == INT_MAX ? 0 : nextHandle + 1;
        } while (dicts.find(newId) != dicts.end());
        dicts[newId] = new ResponseContext();
        dicts[newId]->generation = ++nextGeneration;
        return newId;
    }

    ResponseContext *ResponseContextDict::GetHandle(int handleId) {
        locker.lock();
        ResponseContext *ret = dicts.find(handleId) != dicts.end() ? dicts[handleId] : nullptr;
        locker.unlock();
        return ret;
    }

    void ResponseContextDict::RemoveHandle(int handleId) {
        locker.lock();
        if (dicts.find(handleId) != dicts.end()) {
            delete dicts[handleId];
            dicts.erase(handleId);
        }
        locker.unlock();
    }

    ResponseContext::~ResponseContext() {
        // A tensor-parallel cache descriptor mirrors the first local shard's
        // page metadata without owning an additional page reference.  Release
        // the root and all local descriptors as one deduplicated unit before
        // their Data destructors run, otherwise rank 0 pages are released
        // twice and can invalidate a retained prefix snapshot.
        for (auto &kv : pastKeyValues) {
            ReleasePagedCachePages(kv.first);
            ReleasePagedCachePages(kv.second);
        }

        for (auto &item : multimodalInput) {
            for (auto *data : item.second) {
                delete data;
            }
        }
        multimodalInput.clear();

        while (!resultLogits.empty()) {
            delete resultLogits.front();
            resultLogits.pop();
        }
    }

    void ResponseContext::Init(int blocks, DataType, DataType kvCacheDataType) {
        pastKeyValues.clear();
        // A request owns two cache descriptors per transformer block.  Without
        // reserving here, vector growth repeatedly copy-constructs every Data
        // descriptor already inserted.  Qwen4 has enough blocks for that
        // O(blocks^2) setup work to serialize a burst of HTTP requests and
        // split one batch into multiple prefills before any GPU work starts.
        pastKeyValues.reserve(blocks);
        for (int i = 0; i < blocks; i++) {
            pastKeyValues.emplace_back(
                std::piecewise_construct,
                std::forward_as_tuple(kvCacheDataType),
                std::forward_as_tuple(kvCacheDataType));
            pastKeyValues.back().first.SetKVCache();
            pastKeyValues.back().second.SetKVCache();
        }
        intParams.clear();
        toolCallConstraintGeneratedText.clear();
        currentTokens.clear();
        allTokens.clear();
        prefixImages.clear();
        while (resultTokenQueue.size() > 0){
            resultTokenQueue.pop();
        }
        isEnding = replayingKV = false;
        originalCachedInputTokens = -1;
        preTokens = 0;
    }

    void ResponseContext::SetImagePrefixKeys(int imageTokenId) {
        SetMediaPrefixKeys(imageTokenId, -1);
    }

    void ResponseContext::SetMediaPrefixKeys(int imageTokenId, int videoTokenId) {
        prefixImages.clear();
        auto matrix = [&](const char *name, int rows, int cols) -> const int * {
            auto it = multimodalInput.find(name);
            if (it == multimodalInput.end() || it->second.size() != 1) return nullptr;
            const Data *data = it->second.front();
            if (!data || data->dataDevice != CPU || data->dataType != INT32 ||
                data->dims != std::vector<int>({rows, cols})) return nullptr;
            return reinterpret_cast<const int *>(data->cpuData);
        };
        std::vector<PrefixImage> media;
        auto collect = [&](int token, bool video) {
            auto frames = multimodalInput.find(video ? "video_frames" : "image_frames");
            if (frames == multimodalInput.end()) {
                return !multimodalInput.count(video ? "video_embeds" : "image_embeds") &&
                       !multimodalInput.count(video ? "video_grid_thw" : "image_grid_thw");
            }
            const int count = (int)frames->second.size();
            if (token < 0 || !count) return false;
            const int *keys = matrix(video ? "video_cache_keys" : "image_cache_keys", count, 8);
            const int *grid = video ? matrix("video_grid_thw", count, 3) : nullptr;
            if (!keys || (video && !grid)) return false;
            // Each temporal patch group has its own timestamp and placeholder run.
            // Bind the whole clip to the first run, before any of its KV can match.
            int item = 0, remaining = 0;
            for (int i = 0; i < (int)allTokens.size(); ++i) {
                if (allTokens[i] != token || (i && allTokens[i - 1] == token)) continue;
                if (remaining) { --remaining; continue; }
                if (item >= count || (video && grid[3 * item] <= 0)) return false;
                remaining = video ? grid[3 * item] - 1 : 0;
                media.emplace_back();
                auto &key = media.back();
                key.first = i;
                std::copy_n(keys + key.second.size() * item, key.second.size(), key.second.begin());
                ++item;
            }
            return item == count && !remaining;
        };
        if (collect(imageTokenId, false) && collect(videoTokenId, true)) {
            std::sort(media.begin(), media.end());
            prefixImages = std::move(media);
        }
    }

    void ResponseContext::TryRecord(ModelRuntime *model) {
        if (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) return;
        if (model->DeferHistoryCacheRestore()) this->TryRecordPagedCache(model);
        else model->TryRecordResponseContext(this);
    }

    void ModelRuntime::TryRecordResponseContext(ResponseContext *context) {
        // These caches are keyed only by token IDs. Media placeholders do not
        // identify their pixels, embeddings, or multimodal position state.
        if (context == nullptr || !context->multimodalInput.empty()) {
            return;
        }
        this->TryRecordHistoryCache(context->allTokens);
        if (this->saveHistoryChat && this->UseGenericHistoryCache()) {
            this->pastKVCacheManager.Record(context->allTokens, context->allTokens.size(), &context->pastKeyValues);
        }
    }

    struct ModelRuntime::ToolCallConstraintCache {
        using Key = std::tuple<std::string, std::string, std::vector<std::string>>;
        uint64_t vocabularyRevision = 0;
        bool byteAsChar = false;
        std::string preTokenizer;
        std::vector<std::pair<int, std::string>> decodedTokens;
        std::map<Key, std::vector<int>> states;
        size_t stateBytes = 0;
    };

    void ModelRuntime::InitThinkingTokens() {
        const auto &tokenizer = weight.tokenizer;
        auto tokenId = [&](const std::string &text) -> int {
            for (const auto &item : tokenizer.tokenizerConfig["added_tokens_decoder"].object_items()) {
                if (item.second["content"].string_value() != text) continue;
                char *end = nullptr;
                long id = std::strtol(item.first.c_str(), &end, 10);
                if (end != item.first.c_str() && !*end && id >= 0 && id <= INT_MAX) return int(id);
            }
            auto it = tokenizer.stringToTokenDict.find(text);
            return it == tokenizer.stringToTokenDict.end() ? -1 : it->second;
        };
        auto &t = thinkingTokens;
        t.open = tokenId("<think>");
        t.close = tokenId("</think>");
        t.turnStart = tokenId("<|im_start|>");
        if (t.open < 0 || t.close < 0 || t.open == t.close) return;
        auto block = [&](int id) {
            if (id >= 0 && id != t.close && !t.Blocks(id)) t.blocked.push_back(id);
        };
        block(eos_token_id);
        for (int id : eos_token_ids) block(id);
        for (auto text : {"<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>"})
            block(tokenId(text));
    }

    void ModelRuntime::EnableTurnPrefill() {
        std::call_once(thinkingTokensOnce, &ModelRuntime::InitThinkingTokens, this);
        if (thinkingTokens.open < 0)
            throw std::invalid_argument("--turn-prefill requires a tokenizer with a <think> token");
        prefillTurnToken = thinkingTokens.open;
    }

    static void AdvanceThinking(GenerationConfig &config, int token) {
        if (config.thinking && token == config.thinking->close) config.thinking = nullptr;
    }

    void ModelRuntime::PrepareToolCallConstraint(ResponseContext *context, GenerationConfig &generationConfig) {
        generationConfig.tool_call_generated_text = context ? context->toolCallConstraintGeneratedText : "";
        PrepareToolCallConstraint(generationConfig);
    }

    void ModelRuntime::PrepareToolCallConstraint(GenerationConfig &generationConfig) {
        generationConfig.tool_call_allowed_token_ids.clear();
        if (!generationConfig.tool_call_name_constraint_enabled &&
            !generationConfig.tool_call_parameter_name_constraint_enabled) {
            return;
        }
        std::string partial;
        std::vector<std::string> allowedValues;
        if (!FindActiveToolCallParameterNamePartial(
                    generationConfig.tool_call_generated_text,
                    generationConfig,
                    partial,
                    allowedValues)) {
            if (!FindActiveToolCallNamePartial(
                        generationConfig.tool_call_generated_text,
                        generationConfig,
                        partial)) {
                return;
            }
            allowedValues = generationConfig.tool_call_allowed_names;
        }
        if (allowedValues.empty()) {
            return;
        }

        const std::string terminator =
                generationConfig.tool_call_name_terminator.empty()
                ? "\"" : generationConfig.tool_call_name_terminator;
        std::unique_lock<std::mutex> lock(toolCallConstraintCacheMutex, std::defer_lock);
        ToolCallConstraintCache *cache = nullptr;
        ToolCallConstraintCache::Key key;
        if (UseGpuToolCallConstraints()) {
            lock.lock();
            auto &tokenizer = weight.tokenizer;
            if (!toolCallConstraintCache || toolCallConstraintCache->decodedTokens.size() !=
                    tokenizer.tokenToStringDict.size() ||
                toolCallConstraintCache->vocabularyRevision != tokenizer.GetVocabularyRevision() ||
                toolCallConstraintCache->byteAsChar != tokenizer.byteAsChar ||
                toolCallConstraintCache->preTokenizer != tokenizer.preTokenizer) {
                toolCallConstraintCache = std::make_shared<ToolCallConstraintCache>();
                toolCallConstraintCache->vocabularyRevision = tokenizer.GetVocabularyRevision();
                toolCallConstraintCache->byteAsChar = tokenizer.byteAsChar;
                toolCallConstraintCache->preTokenizer = tokenizer.preTokenizer;
                toolCallConstraintCache->decodedTokens.reserve(tokenizer.tokenToStringDict.size());
                for (const auto &item : tokenizer.tokenToStringDict)
                    toolCallConstraintCache->decodedTokens.emplace_back(item.first,
                        tokenizer.DecodeTokens(std::vector<int>{item.first}));
            }
            cache = toolCallConstraintCache.get();
            key = std::make_tuple(partial, terminator, allowedValues);
            auto found = cache->states.find(key);
            if (found != cache->states.end()) {
                generationConfig.tool_call_allowed_token_ids = found->second;
                return;
            }
        }
        std::vector<int> allowedIds;
        allowedIds.reserve(allowedValues.size() * 4);
        auto consider = [&](int tokenId, const std::string &tokenText) {
            if (IsToolCallEnumTokenAllowed(partial, tokenText, allowedValues, terminator))
                allowedIds.push_back(tokenId);
        };
        if (cache) {
            for (const auto &item : cache->decodedTokens) consider(item.first, item.second);
        } else {
            for (const auto &item : weight.tokenizer.tokenToStringDict)
                consider(item.first, weight.tokenizer.DecodeTokens(std::vector<int>{item.first}));
        }
        std::sort(allowedIds.begin(), allowedIds.end());
        allowedIds.erase(std::unique(allowedIds.begin(), allowedIds.end()), allowedIds.end());
        if (cache) {
            size_t bytes = partial.size() + terminator.size() + allowedIds.size() * sizeof(int);
            for (const auto &name : allowedValues) bytes += name.size() + sizeof(std::string);
            // Bound request-defined schemas/states; a miss always uses the original matcher.
            constexpr size_t maxBytes = 8 * 1024 * 1024;
            if (cache->states.size() >= 512 || cache->stateBytes + bytes > maxBytes) {
                cache->states.clear();
                cache->stateBytes = 0;
            }
            if (bytes <= maxBytes) {
                cache->states.emplace(std::move(key), allowedIds);
                cache->stateBytes += bytes;
            }
        }
        generationConfig.tool_call_allowed_token_ids = std::move(allowedIds);
    }

    bool ModelRuntime::CommitGeneratedToken(ResponseContext &ctx, int token, int maxTotalLens) {
        if (token == eos_token_id || eos_token_ids.count(token) || ctx.generationConfig.stop_token_ids.count(token)) {
            ctx.isEnding = true;
            ctx.TryRecord(this);
            return false;
        }
        UpdateToolCallConstraintState(&ctx, token);
        if (ctx.curTokens && ctx.currentTokens.size() == 1) ctx.currentTokens.front() = token;
        else ctx.currentTokens = std::vector<int>{token};
        ctx.resultTokenQueue.push(token);
        ctx.allTokens.push_back(token);
        if (ctx.generationConfig.NeedsTokenHistory()) ctx.tokens.Push(token);
        ++ctx.curTokens;
        if (ctx.curTokens == ctx.generationConfig.output_token_limit ||
            (maxTotalLens > 0 && ctx.allTokens.size() >= size_t(maxTotalLens)) ||
            ctx.allTokens.size() >= size_t(max_positions)) {
            ctx.isEnding = true;
            ctx.TryRecord(this);
        }
        return true;
    }

    void ModelRuntime::UpdateToolCallConstraintState(ResponseContext *context, int tokenId) {
        if (context) AdvanceThinking(context->generationConfig, tokenId);
        if (context == nullptr ||
            (!context->generationConfig.tool_call_name_constraint_enabled &&
             !context->generationConfig.tool_call_parameter_name_constraint_enabled) ||
            tokenId < 0) {
            return;
        }
        AdvanceToolCallConstraintText(context->toolCallConstraintGeneratedText, tokenId);
    }

    void ModelRuntime::AdvanceToolCallConstraintText(std::string &text, int tokenId) {
        if (tokenId < 0) return;
        text += this->weight.tokenizer.DecodeTokens(std::vector<int>{tokenId});
        const size_t maxTrackedBytes = 8192;
        if (text.size() > maxTrackedBytes) text.erase(0, text.size() - maxTrackedBytes);
    }

    void ModelRuntime::RemoveResponseContext(int handleId) {
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context != nullptr) {
            this->OnResponseContextRemoved(context);
        }
        responseContextDict.RemoveHandle(handleId);
    }

    void ResponseContext::TryRecordPagedCache(ModelRuntime *model) {
        auto *detail = inference_trace::CurrentDetail();
        inference_trace::DetailSpan recordTrace("record.model_history", detail);
        if (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) return;
        if (model->DeferHistoryCacheRestore()) model->TryRecordResponseContext(this);
        recordTrace.Stop();
        PublishPagedCacheTables(model);
    }

    uint64_t ResponseContext::HashPrefixPage(const std::vector<int> &tokens, size_t offset, int pageLen) const {
        const int *page = tokens.data() + offset;
        auto image = std::lower_bound(prefixImages.begin(), prefixImages.end(), offset,
            [](const PrefixImage &entry, size_t pos) { return size_t(entry.first) < pos; });
        if (image == prefixImages.end() || size_t(image->first) >= offset + pageLen)
            return PagedCacheManager::HashTokenPage(page, pageLen);
        std::vector<int> key(page, page + pageLen);
        for (; image != prefixImages.end() && size_t(image->first) < offset + pageLen; ++image) {
            key.push_back(image->first - int(offset));
            key.insert(key.end(), image->second.begin(), image->second.end());
        }
        return PagedCacheManager::HashTokenPage(key.data(), key.size());
    }

    void ResponseContext::PublishPagedCacheTables(ModelRuntime *model) {
        auto *detail = inference_trace::CurrentDetail();
        inference_trace::DetailSpan recordTrace("record.descriptor_scan", detail);
        if (!multimodalInput.empty() && prefixImages.empty()) {
            return;
        }
        bool hasLinearAttentionCache = false;
        bool hasBoundedAttentionCache = false;
        for (int i = 0; i < (int)this->pastKeyValues.size(); i++) {
            auto &kvFirst = this->pastKeyValues[i].first;
            auto &kvSecond = this->pastKeyValues[i].second;
            if (kvFirst.isLinearAttention || kvSecond.isLinearAttention) {
                hasLinearAttentionCache = true;
            }
            if (model != nullptr &&
                model->GetKVCacheRetainedTokens(i) >= 0) {
                hasBoundedAttentionCache = true;
            }
        }
        bool recordedPrefixExtra =
            model != nullptr && model->TryRecordPagedPrefixCacheExtra(this);
        if ((hasLinearAttentionCache || hasBoundedAttentionCache) &&
            !recordedPrefixExtra) {
            return;
        }

        std::function<int(const Data&)> pagedCacheTokenLen =
                [&](const Data &cache) -> int {
            if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                int minLocalLen = INT_MAX;
                bool foundLocal = false;
                for (const auto &it : cache.multiDeviceDatas) {
                    if (it.second == nullptr) {
                        continue;
                    }
                    int localLen = pagedCacheTokenLen(*it.second);
                    if (localLen <= 0) {
                        return 0;
                    }
                    minLocalLen = std::min(minLocalLen, localLen);
                    foundLocal = true;
                }
                return foundLocal ? minLocalLen : 0;
            }
            if (!cache.isPagedKVCache || cache.pagedKVCacheData == nullptr ||
                cache.pageIndex.empty() || cache.pageLen <= 0) {
                return 0;
            }
            return ((int)cache.pageIndex.size() - 1) * cache.pageLen +
                   cache.lastPageLen;
        };

        // Bounded caches contain a suffix after compaction, not page zero of the
        // token sequence.  Use an unbounded attention layer to identify the
        // reusable prefix length and only put a bounded layer into the trie when
        // its physical page chain still covers that complete prefix (the CUDA
        // Graph path deliberately keeps those chains token-growing).
        int reusablePrefixLen = INT_MAX;
        bool foundUnboundedCache = false;
        if (model != nullptr) {
            for (int i = 0; i < (int)this->pastKeyValues.size(); i++) {
                if (model->GetKVCacheRetainedTokens(i) >= 0) {
                    continue;
                }
                int keyLen = pagedCacheTokenLen(this->pastKeyValues[i].first);
                int valueLen = pagedCacheTokenLen(this->pastKeyValues[i].second);
                if (keyLen > 0 && valueLen > 0) {
                    reusablePrefixLen = std::min(
                        reusablePrefixLen, std::min(keyLen, valueLen));
                    foundUnboundedCache = true;
                }
            }
        }
        if (!foundUnboundedCache) {
            reusablePrefixLen = 0;
        }

        recordTrace.Next("record.paged_publish");
        std::map<int, std::vector<uint64_t>> recordHashes;
        const bool reuseHashes = prefixImages.empty() && prefillPreview && !prefillPreview->pageHashes.empty() && prefillPreview->tokens == allTokens;
        std::vector<PagedCacheBatchExecutor::BorrowedPublication> publications;
        std::function<void(Data&)> recordPagedCache = [&](Data &cache) {
            if (cache.multiDeviceData && !cache.multiDeviceDatas.empty()) {
                bool recordedLocal = false;
                for (auto &it : cache.multiDeviceDatas) {
                    if (it.second != nullptr) {
                        recordPagedCache(*it.second);
                        recordedLocal = true;
                    }
                }
                if (recordedLocal) {
                    return;
                }
            }
            if (cache.pagedKVCacheData != nullptr && !cache.pageIndex.empty() &&
                cache.pagedKVCacheData->type == PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE) {
                inference_trace::DetailSpan descriptorTrace("record.page_copy_hash", detail);
                const int pageLen = cache.pagedKVCacheData->pageLen;
                const size_t pages = cache.pageIndex.size() - (cache.lastPageLen < cache.pageLen);
                const std::vector<uint64_t> *hashes = nullptr;
                if (reuseHashes) {
                    auto cached = prefillPreview->pageHashes.find(pageLen);
                    if (cached != prefillPreview->pageHashes.end()) hashes = &cached->second;
                }
                if (!hashes) {
                    auto &computed = recordHashes[pageLen];
                    const size_t count = std::min(allTokens.size() / pageLen, pages);
                    for (size_t i = computed.size(); i < count; ++i)
                        computed.push_back(HashPrefixPage(allTokens, i * pageLen, pageLen));
                    hashes = &computed;
                }
                if (detail) detail->Count("record.page_count", pages);
                publications.push_back({cache.pagedKVCacheData, hashes, &cache});
            }
        };
        for (int i = 0; i < (int)this->pastKeyValues.size(); i++) {
            auto &kvFirst = this->pastKeyValues[i].first;
            auto &kvSecond = this->pastKeyValues[i].second;
            if (model != nullptr && model->GetKVCacheRetainedTokens(i) >= 0 &&
                (reusablePrefixLen <= 0 ||
                 pagedCacheTokenLen(kvFirst) < reusablePrefixLen ||
                 pagedCacheTokenLen(kvSecond) < reusablePrefixLen)) {
                continue;
            }
            recordPagedCache(kvFirst);
            recordPagedCache(kvSecond);
        }
        // Hashes are complete and stable before workers access them. Each
        // manager retains its lock, page-generation checks and publication LRU.
        model->pagedCacheExecutor.PublishBorrowed(publications, GetThreads());
    }

    PagedCacheManager* ModelRuntime::GetPagedKVCacheManager(int layerIndex, bool isKey) const {
        if (layerIndex < 0) {
            return nullptr;
        }
        return GetPagedCacheManager(layerIndex * 2 + (isKey ? 0 : 1));
    }

    std::vector<std::pair<int, PagedCacheManager*> > ModelRuntime::GetPagedKVCacheManagers(int layerIndex, bool isKey) const {
        std::vector<std::pair<int, PagedCacheManager*> > ret;
        PagedCacheManager *manager = this->GetPagedKVCacheManager(layerIndex, isKey);
        if (manager != nullptr) {
            int device = -1;
            Data *managerData = (Data*)manager;
            if (!managerData->dataDeviceIds.empty()) {
                device = managerData->dataDeviceIds[0];
            }
            ret.push_back(std::make_pair(device, manager));
        }
        return ret;
    }

    bool ModelRuntime::TryRecordPagedPrefixCacheExtra(ResponseContext *context) {
        (void)context;
        return false;
    }

    int ModelRuntime::QueryPagedPrefixCacheExtra(ResponseContext *context, int maxCachedLen) const {
        (void)context;
        return maxCachedLen;
    }

    bool ModelRuntime::RestorePagedPrefixCacheExtra(ResponseContext *context, int cachedLen) const {
        (void)context;
        (void)cachedLen;
        return true;
    }

    PastKVCacheMemory::PastKVCacheMemory(const std::vector <int> &inputToken, int tokens, long long flushTime, std::vector<std::pair<Data, Data> > *kv) {
        this->inputToken = inputToken;
        this->tokens = tokens;
        this->flushTime = flushTime;
        this->recordTimes = 1;
        auto dataType = (*kv)[0].first.dataType;
        for (int i = 0; i < kv->size(); i++) {
            this->kv.push_back(std::make_pair(Data(dataType), Data(dataType)));
        }
        for (int i = 0; i < kv->size(); i++) {
            this->kv[i].first.CopyFrom((*kv)[i].first);
            this->kv[i].second.CopyFrom((*kv)[i].second);

            if (GetHistoryCacheInCPU()) {
                this->kv[i].first.ToDevice(DataDevice::CPU);
                this->kv[i].first.lockInCPU = true;
                this->kv[i].second.ToDevice(DataDevice::CPU);
                this->kv[i].second.lockInCPU = true;
            }
        }
    }

    void PastKVCacheManager::SetMaxRecordNum(int maxRecordNum) {
        std::lock_guard <std::mutex> lock(this->locker);
        this->maxRecordNum = maxRecordNum;
    }

    void PastKVCacheManager::Record(const std::vector <int> &inputToken, int tokens, std::vector<std::pair<Data, Data> > *kv) {
        bool isLinear = false;
        for (int i = 0; i < kv->size(); i++) {
            if ((*kv)[i].first.isLinearAttention) {
                isLinear = true;
                break;
            }
        }
        std::lock_guard <std::mutex> lock(this->locker);
        if (this->memorys.find(inputToken) != this->memorys.end()) {
            this->memorys[inputToken]->recordTimes++;
            this->memorys[inputToken]->flushTime = ++flushTime;
            return;
        }

        std::vector <int> replaceCache;
        if (!isLinear) {
            for (auto &it : this->memorys) {
                // 如果当前inputToken覆盖了某一个cahce 90%以上的前缀，那么直接替换掉
                int lcp = 0;
                for (int i = 0; i < it.first.size() && i < inputToken.size(); i++) {
                    if (it.first[i] == inputToken[i]) {
                        lcp++;
                    } else {
                        break;
                    }
                }
                if (lcp > (int)it.first.size() * 9 / 10) {
                    replaceCache = it.first;
                }
            }
        }
        if (replaceCache.size() > 0) {
            delete this->memorys[replaceCache];
            this->memorys.erase(this->memorys.find(replaceCache));
        }
        if (this->memorys.size() >= this->maxRecordNum) {
            std::vector <int> eraseToken;
            long long minFlushTime = (1LL << 60);
            for (auto &it : this->memorys) {
                if (it.second->flushTime < minFlushTime) {
                    minFlushTime = it.second->flushTime;
                    eraseToken = it.first;
                }
            }
            delete this->memorys[eraseToken];
            this->memorys.erase(this->memorys.find(eraseToken));
        }

        this->memorys[inputToken] = new PastKVCacheMemory(inputToken, tokens, ++flushTime, kv);
    }

    void PastKVCacheManager::Remove(const std::vector <int> &inputToken) {
        std::lock_guard <std::mutex> lock(this->locker);
        if (this->memorys.find(inputToken) != this->memorys.end()) {
            if ((--this->memorys[inputToken]->recordTimes) <= 0) {
                delete this->memorys[inputToken];
                this->memorys.erase(this->memorys.find(inputToken));
            }
        }
    }

    std::pair <PastKVCacheMemory*, int> PastKVCacheManager::Get(const std::vector <int> &inputToken) {
        bool isLinear = false;
        if (this->memorys.size() > 0) {
            auto &kv = this->memorys.begin()->second->kv;
            for (int i = 0; i < kv.size(); i++) {
                if (kv[i].first.isLinearAttention) {
                    isLinear = true;
                    break;
                }
            }
        }
        std::lock_guard <std::mutex> lock(this->locker);
        int maxPrefixToken = 0;
        PastKVCacheMemory *ret = nullptr;
        for (auto &it : this->memorys) {
            const std::vector <int> &cur = it.first;
            int match = 0;
            for (int i = 0; i < cur.size() && i < inputToken.size(); i++) {
                if (inputToken[i] == cur[i]) {
                    match = i + 1;
                } else {
                    break;
                }
            }
            if (isLinear && match != cur.size()) {
                continue;
            }
            if (match > maxPrefixToken) {
                maxPrefixToken = match;
                ret = it.second;
            }
        }
        if (ret != nullptr) {
            ret->flushTime = ++this->flushTime;
        }
        maxPrefixToken = std::min(maxPrefixToken, (int)inputToken.size() - 1);
        return std::make_pair(ret, maxPrefixToken);
    }

    void PastKVCacheManager::Unlock() {
        locker.unlock();
    }

    void ModelRuntime::ShutdownRuntime() {
        {
            std::lock_guard<std::mutex> guard(dictLocker);
            this->isFree = true;
        }
        NotifyResponseReady();

        std::thread *loop = nullptr;
        {
            std::lock_guard<std::mutex> guard(mainLoopLocker);
            loop = this->mainLoop;
            this->mainLoop = nullptr;
        }
        if (loop != nullptr) {
            if (loop->joinable()) {
                loop->join();
            }
            delete loop;
        }

        {
            std::lock_guard<std::mutex> guard(responseContextDict.locker);
            for (auto &item : responseContextDict.dicts) {
                this->OnResponseContextRemoved(item.second);
                delete item.second;
            }
            responseContextDict.dicts.clear();
        }
    }

    ModelRuntime::~ModelRuntime() {
        ShutdownRuntime();
        this->weight.ReleaseWeight();
    }

    std::map <std::string, std::vector <std::pair <std::string, DataType> > >
                ModelRuntime::GetTensorMap(const std::vector <std::string> &tensorNames) {
        std::map <std::string, std::vector <std::pair <std::string, DataType> > > ret;
        for (auto &name : tensorNames) {
            std::string realName = name;
            if (StringEndWith(name, ".qweight")) {
                realName = name.substr(0, name.size() - 7) + "weight";
            } else if (StringEndWith(name, ".weight_packed")) {
                realName = name.substr(0, name.size() - strlen(".weight_packed")) + ".weight";
            }
            WeightType weightType = this->weight.GetWeightType(realName);
            DataType dataType = DataType::DATA_AUTO_NONE;
            if (weightType == WeightType::LINEAR) {
                dataType = DataType::DATA_AUTO_LINEAR;
                if (this->cantQuantLinears.find(realName) != this->cantQuantLinears.end()) {
                    dataType = DataType::FLOAT16;
                }
            } else if (weightType == WeightType::EMBEDDING) {
                dataType = DataType::DATA_AUTO_EMBEDDING;
            }
            ret[name].push_back(std::make_pair(realName, dataType));
        }
        return ret;
    }

    int ModelRuntime::Forward(const q4core::Data &inputIds, const q4core::Data &attentionMask,
                         const q4core::Data &positionIds,
                         std::vector<std::pair<Data, Data>> &pastKeyValues,
                         const q4core::GenerationConfig &generationConfig,
                         const q4core::LastTokensManager &lastTokens,
                         std::vector <float> *logits) {
        printf("Unsupport forward.\n");
        exit(0);
    }

    std::vector<int> ModelRuntime::ForwardBatch(int batch, const q4core::Data &inputIds, const q4core::Data &attentionMask,
                                           const q4core::Data &positionIds,
                                           std::vector<std::pair<Data, Data>> &pastKeyValues,
                                           const q4core::GenerationConfig &generationConfig,
                                           const q4core::LastTokensManager &lastTokens,
                                           std::vector <std::vector <float>*> *retLogits) {
        printf("Unsupport forward batch.\n");
        exit(0);
    }

    std::vector<int> ModelRuntime::ForwardBatch(int batch, const q4core::Data &inputIds,
                                           const std::vector<Data *> &attentionMask,
                          const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
                          std::vector<std::pair<Data *, Data *>> &pastKeyValues,
                          const std::vector<GenerationConfig> &generationConfigs,
                          const q4core::LastTokensManager &lastTokens,
                          std::vector <std::vector <float>*> *logits) {
        std::vector <int> ret;
        int cur = 0;
        for (int i = 0; i < batch; i++) {
            std::vector<std::pair<Data, Data> > curKV;
            curKV.resize(this->block_cnt);
            for (int j = 0; j < this->block_cnt; j++) {
                Mul(*pastKeyValues[i * this->block_cnt + j].first, 1.0, curKV[j].first);
                Mul(*pastKeyValues[i * this->block_cnt + j].second, 1.0, curKV[j].second);
            }
            Data curInput;
            Split(inputIds, 1, cur, cur + seqLens[i], curInput);
            LastTokensManager curTokens;
            curTokens.units.push_back(lastTokens.units[i]);
            ret.push_back(this->Forward(curInput, *attentionMask[i], *positionIds[i], curKV, generationConfigs[i], curTokens));
            for (int j = 0; j < this->block_cnt; j++) {
                Mul(curKV[j].first, 1.0, *pastKeyValues[i * this->block_cnt + j].first);
                Mul(curKV[j].second, 1.0, *pastKeyValues[i * this->block_cnt + j].second);
            }
        }
        return ret;
    }

    std::vector<int> ModelRuntime::ForwardV2(int batch, const q4core::Data &inputIds,
                                           const std::vector<Data *> &attentionMask,
                          const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
                          std::vector<std::pair<Data *, Data *>> &pastKeyValues,
                          const std::vector<GenerationConfig> &generationConfigs,
                          const q4core::LastTokensManager &lastTokens,
                          std::vector <std::vector <float>*> *logits) {
        printf("Unsupport ForwardV2.\n");
        exit(0);
    }

    std::vector<int> ModelRuntime::ForwardGPU(int batch, const q4core::Data &inputIds,
                                           const std::vector<Data *> &attentionMask,
                          const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
                          std::vector<std::pair<Data *, Data *>> &pastKeyValues,
                          const std::vector<GenerationConfig> &generationConfigs,
                          const q4core::LastTokensManager &lastTokens,
                          std::vector <std::vector <float>*> *logits) {
        return ForwardV2(batch, inputIds, attentionMask, positionIds, seqLens,
                         pastKeyValues, generationConfigs, lastTokens, logits);
    }

    std::vector <int> ModelRuntime::ForwardMultimodal(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data> > &pastKeyValues,
                const std::map <std::string, std::vector <Data*> > &multimodalInput,
                const GenerationConfig &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector <std::vector <float>*> *logits) {
        printf("Unsupport multi modal forward.\n");
        exit(0);
    }

    static std::vector<int> ForwardMediaRequest(ModelRuntime *model, ResponseContext &ctx, const Data &ids,
            const Data &mask, const Data &positions, const GenerationConfig &config,
            const LastTokensManager &history, std::vector<std::vector<float> *> *logits) {
        if (!ctx.replayingKV || !ctx.curTokens)
            return model->ForwardMultimodal(ids, mask, positions, ctx.pastKeyValues, ctx.multimodalInput,
                                            config, history, logits);

        // Media features and M-RoPE metadata describe the original prompt. Rebuild
        // it first, then teacher-force only the text already published to the client.
        const int length = ids.dims.at(1), prompt = ctx.inputTokens;
        Q4Check(prompt > 0 && length == prompt + ctx.curTokens, "Incomplete multimodal replay history.");
        GenerationConfig prefill = config;
        // The replayed text is committed history, including after the media prompt ends.
        prefill.input_token_length = length;
        const int chunk = std::max(1, model->GetChunkedPrefillSize());
        std::vector<int> result;
        for (int start = 0; start < length;) {
            const int end = start ? start + std::min(chunk, length - start) : prompt;
            Data tokens, pos, partMask;
            SplitPrefillInput(ids, start, end - start, tokens);
            SplitPrefillInput(positions, start, end - start, pos);
            if (!mask.dims.empty()) {
                Data rows;
                Split(mask, -2, start, end, rows);
                Split(rows, -1, 0, end, partMask);
            }
            result = model->ForwardMultimodal(tokens, partMask, pos, ctx.pastKeyValues, ctx.multimodalInput,
                end == length ? config : prefill, history, end == length ? logits : nullptr);
            start = end;
        }
        return result;
    }

    // Manager topology is stable while one scheduling pass holds dictLocker.
    // Enumerate/deduplicate it once for all waiting prompts in that pass.
    struct ResidentPrefixManagers {
        bool initialized = false;
        PagedCacheManager *probe = nullptr;
        std::vector<PagedCacheManager *> managers;
        void Init(ModelRuntime *model, ResponseContext *ctx) {
            if (initialized) return;
            initialized = true;
            for (int li = 0; li < model->block_cnt && !probe; ++li) {
                if (model->GetKVCacheRetainedTokens(li) >= 0) continue;
                for (auto &ref : model->GetPagedKVCacheManagersForRequest(li, true, ctx))
                    if (ref.second) { probe = ref.second; break; }
            }
            const bool unboundedOnly = probe != nullptr;
            if (!probe) for (auto &ref : model->GetPagedKVCacheManagersForRequest(model->kvCacheId, true, ctx))
                if (ref.second) { probe = ref.second; break; }
            if (!probe || probe->pageLen <= 0) return;
            std::unordered_set<PagedCacheManager *> queried{probe};
            managers.push_back(probe);
            for (int li = 0; li < model->block_cnt; ++li) {
                if (unboundedOnly && model->GetKVCacheRetainedTokens(li) >= 0) continue;
                for (int part = 0; part < 2; ++part)
                    for (auto &ref : model->GetPagedKVCacheManagersForRequest(li, part == 0, ctx))
                        if (ref.second && ref.second->pageLen == probe->pageLen && queried.insert(ref.second).second)
                            managers.push_back(ref.second);
            }
        }
    };

    // Preview without restoring KV or companion state. References and endpoint
    // generations are checked afresh; only topology and immutable paths are reused.
    static int PreviewResidentPrefix(ModelRuntime *model, ResponseContext *ctx,
                                     PagedCacheManager *budgetManager, std::vector<int> &unreferenced,
                                     ResidentPrefixManagers &plan, PagedPrefixPreviewExecutor &executor) {
        auto *detail = inference_trace::CurrentDetail();
        inference_trace::DetailSpan previewTrace("preview.reset", detail);
        if (detail) detail->Count("preview.query_tokens", ctx->currentTokens.size());
        unreferenced.clear();
        if (!model->DeferHistoryCacheRestore() || ctx->cacheLen || !ctx->multimodalInput.empty() ||
            (model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) ||
            ctx->intParams.count("paged_prefix_restore_disabled")) return 0;
        if (!ctx->prefillPreview) ctx->prefillPreview.reset(new PrefillPrefixPreview());
        auto &preview = *ctx->prefillPreview;
        preview.Reset(ctx->currentTokens);
        previewTrace.Next("preview.managers");
        plan.Init(model, ctx);
        auto *probe = plan.probe;
        int length = 0;
        if (probe && probe->pageLen > 0) {
            previewTrace.Next("preview.page_hashes");
            const auto &hashes = preview.Hashes(probe->pageLen);
            if (detail) detail->Count("preview.manager_count", plan.managers.size());
            previewTrace.Next("preview.trie_queries");
            int pages = probe->PreviewPrefix(hashes, preview.matches[probe]);
            // A full prompt match must leave at least one token for logits.
            if ((size_t)pages * probe->pageLen >= ctx->currentTokens.size()) --pages;
            pages = executor.Query(plan.managers, hashes, preview.matches, pages, GetThreads());
            if (pages > 0) {
                previewTrace.Next("preview.model_history");
                length = model->PreviewPagedPrefixCacheExtra(ctx, pages * probe->pageLen, preview);
                previewTrace.Next("preview.reclaimable_pages");
                length = std::max(0, std::min(length, pages * probe->pageLen)) / probe->pageLen * probe->pageLen;
                if (length && budgetManager) {
                    if (budgetManager->pageLen != probe->pageLen ||
                        std::find(plan.managers.begin(), plan.managers.end(), budgetManager) == plan.managers.end() ||
                        !budgetManager->PreviewUnreferencedPrefixPages(preview.matches[budgetManager],
                            length / probe->pageLen, unreferenced, preview.budgetPath)) length = 0;
                }
            }
        }
        return std::max(0, std::min(length, (int)ctx->currentTokens.size() - 1));
    }

    // Both schedulers restore the same page references and model-specific
    // companion state. Called while scheduling is locked, between forwards.
    static PagedCacheManager *RestoreResidentPrefixImpl(ModelRuntime *model, ResponseContext *ctx) {
        if ((model->kvMemConfig.enabled && !model->SupportsKvMemPrefixCache()) || !ctx->multimodalInput.empty() || ctx->cacheLen != 0 ||
            ctx->intParams.count("paged_prefix_restore_disabled")) return nullptr;
        PagedCacheManager *probeManager = nullptr;
        bool queryUnboundedLayersOnly = false;
        for (int li = 0; li < model->block_cnt && probeManager == nullptr; li++) {
            if (model->GetKVCacheRetainedTokens(li) >= 0) {
                continue;
            }
            auto refs = model->GetPagedKVCacheManagersForRequest(li, true, ctx);
            for (auto &ref : refs) {
                if (ref.second != nullptr) {
                    probeManager = ref.second;
                    queryUnboundedLayersOnly = true;
                    break;
                }
            }
        }
        if (probeManager == nullptr) {
            auto probeRefs = model->GetPagedKVCacheManagersForRequest(
                model->kvCacheId, true, ctx);
            for (auto &ref : probeRefs) {
                if (ref.second != nullptr) {
                    probeManager = ref.second;
                    break;
                }
            }
        }
        if (probeManager != nullptr) {
            if (!ctx->prefillPreview) ctx->prefillPreview = std::make_unique<PrefillPrefixPreview>();
            auto &preview = *ctx->prefillPreview;
            preview.Reset(ctx->currentTokens);
            std::map<PagedCacheManager*, std::vector<int> > queriedPages;
            auto queryManager = [&](PagedCacheManager *manager) -> std::vector<int>& {
                auto it = queriedPages.find(manager);
                if (it == queriedPages.end()) {
                    std::vector<int> pages;
                    auto &match = preview.matches[manager];
                    manager->QueryPrefix(preview.Hashes(manager->pageLen), match, pages);
                    it = queriedPages.insert(std::make_pair(manager, std::move(pages))).first;
                }
                return it->second;
            };

            int minCachedPages = (int)queryManager(probeManager).size();
            if (minCachedPages > 0) {
                for (int li = 0; li < model->block_cnt; li++) {
                    if (queryUnboundedLayersOnly &&
                        model->GetKVCacheRetainedTokens(li) >= 0) {
                        continue;
                    }
                    for (int keyFlag = 0; keyFlag < 2; keyFlag++) {
                        bool isKey = keyFlag == 0;
                        auto refs = model->GetPagedKVCacheManagersForRequest(li, isKey, ctx);
                        for (auto &ref : refs) {
                            PagedCacheManager *manager = ref.second;
                            if (manager == nullptr || manager->pageLen != probeManager->pageLen) {
                                continue;
                            }
                            minCachedPages = std::min(minCachedPages,
                                    (int)queryManager(manager).size());
                        }
                    }
                }
            }

            if (minCachedPages > 0) {
                int cachedLen = minCachedPages * probeManager->pageLen;
                if (cachedLen >= (int)ctx->currentTokens.size()) {
                    minCachedPages--;
                }
            }
            if (minCachedPages > 0) {
                int cachedLen = minCachedPages * probeManager->pageLen;
                int extraCachedLen = model->QueryPagedPrefixCacheExtra(ctx, cachedLen);
                extraCachedLen = std::max(0, std::min(extraCachedLen, cachedLen));
                minCachedPages = extraCachedLen / probeManager->pageLen;
            }
            if (minCachedPages > 0) {
                int cachedLen = minCachedPages * probeManager->pageLen;
                auto managerDevice = [](PagedCacheManager *manager) {
                    if (manager == nullptr) {
                        return -1;
                    }
                    Data *managerData = (Data*)manager;
                    if (managerData->dataDeviceIds.empty()) {
                        return -1;
                    }
                    return managerData->dataDeviceIds[0];
                };
                auto restoreOne = [&](Data &cache,
                                      PagedCacheManager *manager,
                                      const std::vector<int> &pages) {
                    if (manager == nullptr || (int)pages.size() < minCachedPages) {
                        return;
                    }
                    Data *managerData = (Data*)manager;
                    if (managerData->dims.size() < 4) {
                        return;
                    }
                    // Model-specific extra state may have
                    // restored a bounded fallback tail before
                    // this generic full-prefix restore. Drop
                    // that cache-owned reference before
                    // replacing its page chain; the snapshot
                    // keeps its own independent references.
                    if (cache.isPagedKVCache &&
                        cache.pagedKVCacheData != nullptr &&
                        !cache.pageIndex.empty()) {
                        cache.pagedKVCacheData->ReleasePageIndices(
                            cache.pageIndex);
                        cache.pageIndex.clear();
                        cache.lastPageLen = 0;
                    }
                    cache.isKVCache = true;
                    cache.isPagedKVCache = true;
                    cache.pagedKVCacheData = manager;
                    cache.pageLen = manager->pageLen;
                    cache.pageIndex.assign(pages.begin(), pages.begin() + minCachedPages);
                    manager->Pick(cache.pageIndex);
                    cache.lastPageLen = manager->pageLen;
                    cache.dataType = managerData->dataType;
                    cache.UpdateUnitSize();
                    cache.dataDevice = managerData->dataDevice;
                    cache.dataDeviceIds = managerData->dataDeviceIds;
                    int numHeads = managerData->dims[2];
                    int headDim = managerData->dims[3];
                    cache.Resize({numHeads, minCachedPages * manager->pageLen, headDim});
                };

                struct PagedCacheRestorePlan {
                    Data *cache = nullptr;
                    bool multiDevice = false;
                    std::vector<std::pair<int, PagedCacheManager*> > refs;
                };
                std::vector<PagedCacheRestorePlan> restorePlans;
                auto buildRestorePlan = [&](Data &cache,
                                            const std::vector<std::pair<int, PagedCacheManager*> > &refs,
                                            bool required) -> bool {
                    std::vector<std::pair<int, PagedCacheManager*> > validRefs;
                    for (auto ref : refs) {
                        if (ref.second == nullptr || ref.second->pageLen != probeManager->pageLen) {
                            continue;
                        }
                        Data *managerData = (Data*)ref.second;
                        if (managerData->dims.size() < 4) {
                            continue;
                        }
                        if ((int)queryManager(ref.second).size() < minCachedPages) {
                            continue;
                        }
                        validRefs.push_back(ref);
                    }
                    if (validRefs.empty()) {
                        return !required;
                    }

                    bool restoreAsMultiDevice =
                        cache.multiDeviceData ||
                        !cache.multiDeviceDatas.empty() ||
                        refs.size() > 1;
                    if (!restoreAsMultiDevice) {
                        restorePlans.push_back(
                            {&cache, false, std::move(validRefs)});
                        return true;
                    }

                    // TP cache restore is collective. Restoring only the
                    // ranks whose trie entries survived would leave the root
                    // metadata describing a subset while stale local caches
                    // and page references remain on the other ranks. Keep the
                    // model-specific fallback state unless every expected
                    // device can be restored together.
                    if (validRefs.size() != refs.size()) {
                        return !required;
                    }
                    std::set<int> restoreDevices;
                    for (auto &ref : validRefs) {
                        int device = ref.first >= 0
                            ? ref.first : managerDevice(ref.second);
                        if (device < 0 || !restoreDevices.insert(device).second) {
                            return !required;
                        }
                        ref.first = device;
                    }
                    std::set<int> currentDevices;
                    for (auto &it : cache.multiDeviceDatas) {
                        if (it.second != nullptr) {
                            currentDevices.insert(it.first);
                        }
                    }
                    if (currentDevices.empty()) {
                        for (int device : cache.dataDeviceIds) {
                            if (device >= 0) {
                                currentDevices.insert(device);
                            }
                        }
                    }
                    if (!currentDevices.empty() &&
                        currentDevices != restoreDevices) {
                        return !required;
                    }

                    restorePlans.push_back(
                        {&cache, true, std::move(validRefs)});
                    return true;
                };

                bool restorePlanReady = true;
                for (int li = 0; li < model->block_cnt; li++) {
                    auto &kvFirst = ctx->pastKeyValues[li].first;
                    auto &kvSecond = ctx->pastKeyValues[li].second;
                    bool unbounded = queryUnboundedLayersOnly &&
                        model->GetKVCacheRetainedTokens(li) < 0;
                    restorePlanReady =
                        buildRestorePlan(
                            kvFirst,
                            model->GetPagedKVCacheManagersForRequest(li, true, ctx),
                            unbounded && !kvFirst.isLinearAttention) &&
                        restorePlanReady;
                    restorePlanReady =
                        buildRestorePlan(
                            kvSecond,
                            model->GetPagedKVCacheManagersForRequest(li, false, ctx),
                            unbounded && !kvSecond.isLinearAttention) &&
                        restorePlanReady;
                }

                auto applyRestorePlan = [&](PagedCacheRestorePlan &plan) -> bool {
                    if (plan.cache == nullptr || plan.refs.empty()) {
                        return false;
                    }
                    Data &cache = *plan.cache;
                    if (!plan.multiDevice) {
                        restoreOne(cache, plan.refs[0].second,
                                   queryManager(plan.refs[0].second));
                        return true;
                    }

                    cache.multiDeviceData = true;
                    cache.dataDevice = DataDevice::CUDA;
                    cache.dataDeviceIds.clear();
                    cache.isKVCache = true;
                    cache.isPagedKVCache = true;
                    Data *firstLocal = nullptr;
                    for (auto &ref : plan.refs) {
                        int device = ref.first;
                        cache.dataDeviceIds.push_back(device);
                        Data *managerData = (Data*)ref.second;
                        Data *&local = cache.multiDeviceDatas[device];
                        if (local == nullptr) {
                            local = new Data(managerData->dataType);
                            local->SetKVCache();
                            local->cacheUid = cache.cacheUid;
                        }
                        restoreOne(*local, ref.second, queryManager(ref.second));
                        if (firstLocal == nullptr) {
                            firstLocal = local;
                        }
                    }
                    if (firstLocal == nullptr) {
                        return false;
                    }
                    cache.dataType = firstLocal->dataType;
                    cache.UpdateUnitSize();
                    cache.cudaData = nullptr;
                    cache.pageLen = firstLocal->pageLen;
                    cache.pageIndex = firstLocal->pageIndex;
                    cache.lastPageLen = firstLocal->lastPageLen;
                    cache.pagedKVCacheData = firstLocal->pagedKVCacheData;
                    cache.dims = firstLocal->dims;
                    return true;
                };

                bool restoredPrefix = false;
                if (restorePlanReady &&
                    model->RestorePagedPrefixCacheExtra(ctx, cachedLen)) {
                    restoredPrefix = true;
                    for (auto &plan : restorePlans) {
                        if (!applyRestorePlan(plan)) {
                            restoredPrefix = false;
                            break;
                        }
                    }
                }

                if (restoredPrefix) {
                    ctx->currentTokens.erase(
                        ctx->currentTokens.begin(),
                        ctx->currentTokens.begin() + cachedLen);
                    ctx->cacheLen = cachedLen;
                } else {
                    // A prefix hit is useful only when its
                    // complete model state can be restored.
                    // Drop any model-specific partial state
                    // and let this request prefill normally.
                    for (auto &kv : ctx->pastKeyValues) {
                        ReleasePagedCachePages(kv.first, true);
                        ReleasePagedCachePages(kv.second, true);
                    }
                    ctx->cacheLen = 0;
                    ctx->intParams["paged_prefix_restore_disabled"] = 1;
                }
            }
        }
        return probeManager;
    }

    static PagedCacheManager *RestoreResidentPrefix(ModelRuntime *model, ResponseContext *ctx) {
        try {
            RequestWorkspaceScope recovery(model->recoverWorkspaceCapacity);
            return RestoreResidentPrefixImpl(model, ctx);
        } catch (const CudaWorkspaceExhausted &error) {
            // Prefix restoration runs before Forward's allocation guard. Keep
            // partial state owned by this failed request until normal removal;
            // no other request or rank may consume it in a forward.
            fprintf(stderr, "[fastq4] Prefix restore failed: %s\n", error.what());
            ctx->isEnding = true;
            ctx->error = ResponseContextErrorPromptTooLong;
            model->NotifyResponseReady();
            return nullptr;
        }
    }

    static void RestoreDeferredHistory(ModelRuntime *model, ResponseContext *ctx) {
        // Rebuild media positions from the complete original prompt on replay.
        if (ctx->replayingKV && !ctx->multimodalInput.empty()) return;
        if (ctx->cacheLen == 0 &&
            (model->ManagesPagedKVAdmission() ||
             (model->DeferHistoryCacheRestore() &&
              (ctx->multimodalInput.empty() || model->SupportsKvMemVision()))) &&
            !ctx->intParams.count("deferred_history_checked")) {
            ctx->intParams["deferred_history_checked"] = 1;
            if (ctx->multimodalInput.empty() ? model->TryRestoreRequestHistory(ctx) :
                                               model->TryRestoreMultimodalHistoryCache(ctx))
                model->OnResponseContextCreated(ctx);
        }
    }

    bool ModelRuntime::CanReplayKV(const ResponseContext &context) const {
        return context.multimodalInput.empty() && context.prefixImages.empty();
    }

    int ModelRuntime::KVReservationTokens(const ResponseContext &context, int limit, int horizon) const {
        int64_t end = limit;
        const int output = context.generationConfig.output_token_limit;
        if (output > 0) end = std::min(end, int64_t(context.inputTokens) + output - 1);
        if (horizon > 0 && CanReplayKV(context)) {
            const int64_t length = std::max<int64_t>(context.inputTokens, context.allTokens.size());
            end = std::min(end, length + horizon - 1);
        }
        return static_cast<int>(std::max<int64_t>(1, end));
    }

    int ModelRuntime::GetKVAdmissionWindow() const {
        if (kvAdmissionReserve == 0 || !SupportsKVReplay())
            return 0;
        if (ManagesPagedKVAdmission()) {
            // Keep speculative admission useful on small pools as well as long-context servers.
            return kvAdmissionReserve < 0 ? std::min(4096LL, std::max<long long>(GetPageLen(),
                tokensLimit / (8LL * std::max(1, maxBatch)))) : kvAdmissionReserve;
        }
        if (!prefillScheduling.chunked || prefillBatchPolicy.targetTokens <= 0 ||
            !SupportsPrefillBatching() || !SupportsSharedPagedKVPool()) return 0;
        return kvAdmissionReserve < 0 ? 4096 : kvAdmissionReserve;
    }

    const char *ModelRuntime::MultimodalRequestError() const {
        if (kvMemConfig.enabled && !SupportsKvMemVision())
            return "This model does not support multimodal input with KVMem.";
        const auto *layout = dynamic_cast<const parallel::AttentionParallelModel *>(this);
        return layout ? layout->AttentionParallelMediaError() : nullptr;
    }

    void ModelRuntime::RunScheduler() {
        ModelRuntime *model = this;
        long long kvCacheLimit = 16LL << 30;
        auto freeSizes = Q4CudaGetFreeSizes();
        auto dmap = GetDeviceMap();
        std::set <int> deviceIds;
        std::map <int, int> ratios;
        for (auto &it : dmap) {
            if (StartWith(it.first, "cuda")) {
                for (int id : ParseDeviceIds(it.first, "cuda", ratios)) {
                    deviceIds.insert(id);
                }
            }
        }
        if (deviceIds.size() == 0) {
            deviceIds.insert(0);
        }
        kvCacheLimit = 0;
        for (int id : deviceIds) {
            if (id < freeSizes.size()) {
                kvCacheLimit += std::max(freeSizes[id] * 3 / 4, freeSizes[id] - (2LL << 30));
            }
        }
        if (kvCacheLimit == 0) {
            kvCacheLimit = 16LL << 30;
        }
        if (model->kvCacheLimit > 0) {
            kvCacheLimit = model->kvCacheLimit;
        }

        int maxTotalLens = kvCacheLimit / 1024 / 1024;
        if (model->elementsInKVCachePerToken > 0) {
            long long bytesPerToken = GetDataBytes(model->kvCacheDataType, 1, model->elementsInKVCachePerToken);
            if (bytesPerToken > 0) {
                maxTotalLens = kvCacheLimit / bytesPerToken;
            }
        } else {
            maxTotalLens = kvCacheLimit / 1024 / 1024;
        }
        if (q4core::GetMaxTokens() > 0) {
            maxTotalLens = q4core::GetMaxTokens();
        }
        if (model->tokensLimit > 0) {
            maxTotalLens = model->tokensLimit;
        }

        int maxBatch = std::max(1, std::min(512, maxTotalLens / 128));
        if (model->maxBatch > 0) {
            maxBatch = model->maxBatch;
        }
        maxBatch = NormalizeMaxBatchByModelCapability(model, maxBatch);

        model->tokensLimit = maxTotalLens;
        int limit = maxTotalLens;
        model->promptLimit = limit * 3 / 4;

        if (model->verbose) {
            printf("fastq4 KV Cache Limit: %f MB.\n", (double)kvCacheLimit / 1e6);
            printf("fastq4 KV Cache Token limit: %d tokens.\n", maxTotalLens);
            printf("fastq4 Prompt Token limit: %d tokens.\n", std::min(model->max_positions, model->promptLimit));
            printf("fastq4 Batch limit: %d.\n", maxBatch);
        }

        auto lastRecordTime = std::chrono::system_clock::now();
        long long genTokens = 0;
        const bool printProfile = GetBackendOptions().printProfile;
        const bool traceInference = inference_trace::Enabled();
        std::vector<std::vector<int>> verifiedSuffixes;
        std::vector<float> decodePositions(maxBatch);
        std::vector<Data> decodePositionIds;
        decodePositionIds.reserve(maxBatch);
        const bool allowBatchPrefill = (maxBatch > 1 || model->prefillScheduling.chunked) && model->SupportsPrefillBatching() &&
                                  model->prefillBatchPolicy.targetTokens > 0;
        const bool fixedKvSlots = model->kvMemConfig.enabled && model->SupportsKvMemBatch();
        const bool sharedKvPool = model->SupportsSharedPagedKVPool();
        const bool modelPageAdmission = model->ManagesPagedKVAdmission();
        const bool growthReserved = sharedKvPool || modelPageAdmission;
        const int maxPromptTokens = model->max_positions - (sharedKvPool ? 1 : 0);
        const int kvAdmissionWindow = model->GetKVAdmissionWindow();
        const bool managedReplay = modelPageAdmission && kvAdmissionWindow > 0;
        if (model->kvAdmissionReserve > 0 && kvAdmissionWindow == 0)
            fprintf(stderr, "[fastq4] KV admission reserve unavailable for this configuration; using full reservation.\n");
        bool recoveringKV = false;
        const int prefillChunk = model->GetChunkedPrefillSize();
        // Independent KVMem slots can suspend a text prompt between
        // chunks without mixing its rows into a speculative batch.
        const bool interleaveKv = fixedKvSlots && !allowBatchPrefill &&
                                  maxBatch > 1 && prefillChunk > 1;
        bool decodeBetweenChunks = false;
        const int prefillBatchLimit = model->GetBatchedPrefillTokenLimit();
        // Keep empty per-request history slots for sampling fallbacks,
        // without allocating and destroying their queues every token.
        LastTokensManager tokensManager;
        tokensManager.units.reserve(maxBatch);
        PagedPrefixPreviewExecutor prefixPreviewExecutor;
        const auto scheduling = model->prefillScheduling;
        const int prefillGroups = std::max(1, model->GetPrefillBatchGroups());
        const int scheduledChunk = scheduling.balanceDP
            ? std::min(prefillChunk, std::max(1, prefillBatchLimit / prefillGroups)) : prefillChunk;
        PrefillDecodeBudget decodeBudget;
        std::vector<std::pair<Data *, Data *>> pastKeyValues;
        std::vector<uint64_t> bindingGenerations(maxBatch);
        pastKeyValues.reserve(size_t(maxBatch) * model->block_cnt);
        std::vector <Data*> attentionMasks;
        std::vector <Data*> positionIds;
        std::vector <Data*> ownedPositionIds;
        std::vector <float> ids;
        std::vector <int> seqLens;
        std::vector <int> handles;
        std::vector<ResponseContext *> selectedContexts;
        std::vector <GenerationConfig> generationConfigs;
        std::vector <std::vector <float>* > logits;
        attentionMasks.reserve(maxBatch);
        positionIds.reserve(maxBatch);
        ownedPositionIds.reserve(maxBatch);
        ids.reserve(maxBatch);
        seqLens.reserve(maxBatch);
        handles.reserve(maxBatch);
        selectedContexts.reserve(maxBatch);
        generationConfigs.reserve(maxBatch);
        logits.reserve(maxBatch);
        while (true) {
            std::unique_ptr<inference_trace::Step> trace;
            if (traceInference) trace.reset(new inference_trace::Step());
            attentionMasks.clear();
            positionIds.clear();
            ownedPositionIds.clear();
            ids.clear();
            seqLens.clear();
            int prefillTokens = 0;
            handles.clear();
            selectedContexts.clear();
            generationConfigs.clear();
            logits.clear();

            if (trace) trace->Mark("allocation_ms");
            std::unique_lock<std::mutex> dictLocker(model->dictLocker);
            if (trace) trace->Mark("dict_lock_ms");
            if (model->isFree) break;
            auto &forwardLocker = model->forwardLocker;

            inference_trace::DetailRegion retireRegion("retire_requests");
            auto *detail = inference_trace::CurrentDetail();
            if (detail) detail->Count("requests_scanned", model->responseContextDict.dicts.size());
            // 首先把已经abort的请求删除掉
            std::set <int> abortHandles;
            for (auto &it: model->responseContextDict.dicts) {
                if (it.second->isAbort) {
                    it.second->TryRecord(model);
                    abortHandles.insert(it.first);
                }
            }
            if (detail) detail->Count("aborted", abortHandles.size());
            for (auto &it : abortHandles) {
                inference_trace::DetailSpan removeTrace("remove_context", detail);
                model->RemoveResponseContext(it);
            }

            bool hasPrefillRequests = false;
            bool batchPrefill = allowBatchPrefill;
            int batchKey = 0;
            for (auto &entry : model->responseContextDict.dicts) {
                if (entry.second->isEnding) continue;
                if (entry.second->NeedsPrefill()) {
                    if (batchPrefill) {
                        const int key = model->GetPrefillBatchKey(*entry.second, prefillChunk);
                        batchPrefill = key >= 0 && (!hasPrefillRequests || key == batchKey);
                        batchKey = key;
                    }
                    hasPrefillRequests = true;
                }
            }
            for (auto &entry : model->responseContextDict.dicts)
                if (entry.second->isEnding) {
                    if (detail) detail->Count("finished");
                    inference_trace::DetailSpan finishedTrace("finish_context", detail);
                    model->OnResponseContextFinished(entry.second);
                }
            retireRegion.Stop();
            if (trace) trace->Mark("retire_requests_ms");

            int limit = maxTotalLens;

            // A TP root may expose only a non-owning cache view.
            // Ask the model for its pool instead of interpreting
            // that view's used-page capacity as contiguous growth.
            auto *pagedManager = model->GetPagedKVCacheManager(model->kvCacheId, true);
            const bool preallocatedPagedCache = pagedManager != nullptr &&
                pagedManager->type == PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE &&
                pagedManager->pageLen > 0 && pagedManager->maxPages > 0;
            const int pageLen = preallocatedPagedCache ? pagedManager->pageLen : 1;
            const long long pagedTokenLimit = preallocatedPagedCache
                ? std::min(((long long)limit + pageLen - 1) / pageLen,
                           (long long)pagedManager->maxPages) * pageLen
                : 0;
            auto allocatedTokens = [](const Data &root) -> long long {
                const Data &cache = root.multiDeviceData && !root.multiDeviceDatas.empty() &&
                    root.multiDeviceDatas.begin()->second->isPagedKVCache
                    ? *root.multiDeviceDatas.begin()->second : root;
                if (cache.isPagedKVCache) {
                    return (long long)cache.pageIndex.size() * cache.pageLen;
                }
                return cache.expansionDims.size() > 1 ? cache.expansionDims[1] : 0;
            };
            long long lenSum = 0;
            auto restoreSelectedPrefix = [&](ResponseContext *ctx) {
                const auto &cache = ctx->pastKeyValues[model->kvCacheId].first;
                const auto before = allocatedTokens(cache);
                if (!modelPageAdmission) RestoreResidentPrefix(model, ctx);
                if (ctx->isEnding) return false;
                RestoreDeferredHistory(model, ctx);
                lenSum += allocatedTokens(cache) - before;
                return true;
            };
            int currentActivate = 0;
            // Shared pools already reserve decode growth at admission. Only
            // a runnable prompt can consume a new reservation this turn.
            if (!growthReserved || !preallocatedPagedCache || hasPrefillRequests) {
                for (const auto &it : model->responseContextDict.dicts) {
                    const auto allocated = allocatedTokens(it.second->pastKeyValues[model->kvCacheId].first);
                    lenSum += allocated;
                    currentActivate += allocated > 0;
                }
            }
            auto reservePagedAppend = [&](const Data &cache, int append) {
                // Shared KV pools reserve growth through the requested
                // output limit at admission, using physical pages.
                if (growthReserved) return true;
                const long long length = cache.dims.size() > 1 ? cache.dims[1] : 0;
                const long long required = (length + append + pageLen - 1) / pageLen * pageLen;
                const long long additional = std::max(0LL, required - allocatedTokens(cache));
                if (lenSum + additional > pagedTokenLimit) return false;
                lenSum += additional;
                return true;
            };
            // Count free/reclaimable physical pages once, not every
            // request's logical prefix. Shared prefixes may make
            // the sum of request lengths much larger than the pool.
            auto freePagedPages = [&](PagedCacheManager *manager) -> long long {
                Q4Check(manager != nullptr && manager->pageLen == pageLen,
                    "Request has no compatible physical KV admission domain");
                std::lock_guard<std::mutex> guard(manager->pageIndexLocker);
                return manager->FreePageCount();
            };
            auto remainingPages = [&](ResponseContext *ctx, int horizon) -> long long {
                const Data &root = ctx->pastKeyValues[model->kvCacheId].first;
                const Data &cache = root.multiDeviceData && !root.multiDeviceDatas.empty()
                    ? *root.multiDeviceDatas.begin()->second : root;
                long long end = model->max_positions;
                const int output = ctx->generationConfig.output_token_limit;
                if (output > 0)
                    end = std::min(end, (long long)ctx->allTokens.size() +
                                       output - ctx->curTokens);
                if (horizon > 0) end = std::min(end, (long long)ctx->allTokens.size() + horizon);
                // The final sampled token does not need its own KV.
                const long long pages = (std::max(0LL, end - 1) + pageLen - 1) / pageLen;
                long long extra = std::max(0LL, pages - allocatedTokens(root) / pageLen);
                if (cache.isPagedKVCache && !cache.pageIndex.empty() &&
                    cache.dims.size() > 1 && cache.dims[1] % pageLen) {
                    std::lock_guard<std::mutex> guard(cache.pagedKVCacheData->pageIndexLocker);
                    extra += cache.pagedKVCacheData->pageRefCount[cache.pageIndex.back()] > 1;
                }
                return extra;
            };
            auto canReplay = [&](ResponseContext *ctx) {
                return kvAdmissionWindow > 0 && preallocatedPagedCache && model->CanReplayKV(*ctx) &&
                    (managedReplay || (long long)pagedManager->maxPages * pageLen >= model->max_positions);
            };
            auto reserveHorizon = [&](ResponseContext *ctx) {
                return canReplay(ctx) && !recoveringKV ? kvAdmissionWindow : 0;
            };
            std::map<PagedCacheManager *, long long> reservedPages;
            bool recoveryRequestsLive = false;
            int activeDecode = 0, activeRequests = 0;
            std::vector<PrefillGroupLoad> groupLoads(prefillGroups);
            if (hasPrefillRequests || batchPrefill || sharedKvPool || managedReplay) for (auto &entry : model->responseContextDict.dicts) {
                auto *ctx = entry.second;
                if (recoveringKV && ctx->originalCachedInputTokens >= 0 && !ctx->isEnding)
                    recoveryRequestsLive = true;
                if (ctx->isEnding) {
                    // Finished output may still own a private sliding-window slot until drained.
                    if (hasPrefillRequests && preallocatedPagedCache &&
                        allocatedTokens(ctx->pastKeyValues[model->kvCacheId].first) > 0)
                        ++activeRequests;
                    continue;
                }
                if (!ctx->NeedsPrefill() || ctx->prefillOffset > 0) {
                    // Rolling admission also checks for replay pressure during decode.
                    if (sharedKvPool && (hasPrefillRequests || kvAdmissionWindow > 0))
                        reservedPages[model->GetPagedKVCacheBudgetManager(ctx)] += remainingPages(ctx, reserveHorizon(ctx));
                    ++activeRequests;
                    if (!ctx->NeedsPrefill()) {
                        ++activeDecode;
                        if (batchPrefill) ++groupLoads.at(model->GetPrefillBatchGroup(ctx)).decoding;
                    }
                }
            }
            auto restartPrefill = [&](ResponseContext *ctx) {
                if (ctx->replayingKV) {
                    model->ReleaseKVForReplay(ctx);
                } else {
                    model->OnResponseContextRemoved(ctx);
                    for (auto &kv : ctx->pastKeyValues) {
                        ReleasePagedCachePages(kv.first, true);
                        ReleasePagedCachePages(kv.second, true);
                    }
                }
                ctx->currentTokens = ctx->allTokens;
                ctx->cacheLen = ctx->preTokens = ctx->prefillOffset = 0;
                ctx->intParams.clear();
                ctx->prefillPreview.reset();
                if (!ctx->replayingKV) model->OnResponseContextCreated(ctx);
            };
            auto retractForReplay = [&](ResponseContext *ctx) {
                if (ctx->originalCachedInputTokens < 0) ctx->originalCachedInputTokens = ctx->cacheLen;
                if (model->verbose)
                    std::printf("[fastq4] KV pressure: pausing request after %d output tokens; %zu tokens to replay.\n",
                                ctx->curTokens, ctx->allTokens.size());
                ctx->replayingKV = true;
                restartPrefill(ctx);
                recoveringKV = true;
            };
            // A short forecast can exhaust the budget while the next forward
            // still fits. Retract only when a real step would no longer fit.
            bool mustRetract = managedReplay && activeRequests > 1 && !model->HasKVForNextStep();
            if (kvAdmissionWindow > 0 && !reservedPages.empty()) {
                const long long available = freePagedPages(reservedPages.begin()->first);
                if (reservedPages.begin()->second > available) {
                    long long needed = 0;
                    for (const auto &entry : model->responseContextDict.dicts) {
                        auto *ctx = entry.second;
                        if (!ctx->isEnding && (!ctx->NeedsPrefill() || ctx->prefillOffset))
                            needed += remainingPages(ctx, canReplay(ctx) ? 1 : 0);
                    }
                    mustRetract |= needed > available;
                }
            }
            if (mustRetract) {
                ResponseContext *victim = nullptr;
                for (const auto &entry : model->responseContextDict.dicts) {
                    auto *ctx = entry.second;
                    if (ctx->isEnding || (ctx->NeedsPrefill() && !ctx->prefillOffset) || !canReplay(ctx)) continue;
                    if (!victim || ctx->queuedAt > victim->queuedAt) victim = ctx;
                }
                if (victim) {
                    retractForReplay(victim);
                    continue;
                }
            }
            // Requests that survived or resumed under pressure get full credit until
            // the retracted cohort exits. Continuous arrivals need not drain to idle.
            if (!recoveryRequestsLive) recoveringKV = false;
            auto reserveSharedRequest = [&](ResponseContext *ctx) {
                auto *domain = model->GetPagedKVCacheBudgetManager(ctx);
                const long long needed = remainingPages(ctx, reserveHorizon(ctx));
                if (reservedPages[domain] + needed > freePagedPages(domain)) {
                    // A waiting cache hit must not pin otherwise
                    // reclaimable pages needed by active decoders.
                    if (ctx->cacheLen) restartPrefill(ctx);
                    return false;
                }
                reservedPages[domain] += needed;
                return true;
            };
            struct ScheduleOrder {
                int first, second;
                ResponseContext *context;
                bool operator<(const ScheduleOrder &other) const {
                    return first != other.first ? first < other.first : second < other.second;
                }
            };
            std::vector<ScheduleOrder> orders;
            orders.reserve(model->responseContextDict.dicts.size());
            for (auto &it : model->responseContextDict.dicts) {
                orders.push_back({-(int)it.second->currentTokens.size(), it.first, it.second});
            }
            // Without prefill requests the admission comparator reduces
            // to pair ordering; avoid a map lookup on every comparison.
            if (hasPrefillRequests) {
                // Visit eligible prompts in arrival order even when only one
                // can run. Tool continuations must not starve shorter prompts.
                std::sort(orders.begin(), orders.end(), [&](const auto &a, const auto &b) {
                    // dictLocker pins request lifetimes throughout scheduling.
                    // Sort the captured pointers without O(log N) map lookups
                    // for both sides of every comparator invocation.
                    auto *left = a.context;
                    auto *right = b.context;
                    const bool lp = left->NeedsPrefill(), rp = right->NeedsPrefill();
                    if (lp != rp) return lp;
                    if (lp) {
                        if (interleaveKv && bool(left->prefillOffset) != bool(right->prefillOffset))
                            return left->prefillOffset > 0;
                        if (managedReplay && recoveringKV && left->replayingKV != right->replayingKV)
                            return left->replayingKV;
                        // A completed chunk rejoins behind work that has already
                        // waited. Original arrival order would let one long prompt
                        // monopolize its DP quota until every chunk completes.
                        const auto leftAt = left->prefillOffset ? left->prefillQueuedAt : left->queuedAt;
                        const auto rightAt = right->prefillOffset ? right->prefillQueuedAt : right->queuedAt;
                        if (leftAt != rightAt) return leftAt < rightAt;
                    }
                    return a < b;
                });
            } else sort(orders.begin(), orders.end());

            if (trace) trace->Mark("schedule_scan_ms");
            std::set<int> plannedPrefills;
            std::map<int, int> plannedTokens;
            bool deferPrefill = decodeBetweenChunks && activeDecode > 0;
            decodeBetweenChunks = false;
            if (batchPrefill) {
                inference_trace::DetailRegion previewRegion("prefill_preview");
                int pendingRequests = 0;
                for (const auto &order : orders)
                    pendingRequests += !order.context->isEnding && order.context->NeedsPrefill();
                const auto policy = scheduling.Effective(model->prefillBatchPolicy,
                                                        activeDecode + pendingRequests);
                if (activeDecode < std::max(1, policy.minDecodeRequests))
                    decodeBudget.Update(false, 0, false, scheduling.fairnessMs);
                const bool decodeOnly = decodeBudget.decodeDueMs > 0 && pendingRequests > 0;
                currentActivate = activeRequests;
                const int slots = std::max(0, maxBatch - activeRequests);
                const int requestLimit = policy.maxRequests > 0 ? policy.maxRequests : maxBatch;
                long long pendingTokens = 0;
                int candidates = 0, newCandidates = 0;
                bool capacityLimited = false, batchFull = false;
                auto oldest = PrefillBatchPolicy::Clock::time_point::max();
                auto oldestChunk = oldest;
                std::vector<int> candidatesToAdmit;
                PrefillBatchQueue prefillQueue;
                for (int i = 0; i < (int)orders.size(); ++i) {
                    const auto *ctx = orders[i].context;
                    if (!ctx->isEnding && ctx->NeedsPrefill())
                        prefillQueue.Push(i, model->GetPrefillBatchGroup(ctx));
                }
                // Select without pinning KV, including idle/zero-wait admission.
                // A decode-only slice needs neither this plan nor prefix queries.
                if (!decodeOnly) {
                    auto previewReserved = reservedPages;
                    std::map<PagedCacheManager *, long long> availablePages;
                    std::map<PagedCacheManager *, DenseIdSet<>> protectedDomains;
                    std::map<PagedCacheManager *, ResidentPrefixManagers> previewManagers;
                    auto previewQueue = prefillQueue;
                    for (int i; (i = previewQueue.Pop()) >= 0;) {
                        auto *ctx = orders[i].context;
                        const int group = model->GetPrefillBatchGroup(ctx);
                        if (ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxTotalLens ||
                            ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxPromptTokens) continue;
                        if (!model->CanAdmitResponseContext(ctx)) continue;
                        if (candidates >= requestLimit) { batchFull = capacityLimited = true; break; }
                        if (!ctx->prefillOffset && newCandidates >= slots) {
                            capacityLimited = true; continue;
                        }
                        if (scheduling.chunked && scheduling.balanceDP && groupLoads[group].tokens >=
                            std::max(1, prefillBatchLimit / prefillGroups)) {
                            groupLoads[group].capacityLimited = true;
                            continue;
                        }
                        auto *domain = sharedKvPool ? model->GetPagedKVCacheBudgetManager(ctx) : nullptr;
                        if (sharedKvPool && !availablePages.count(domain)) {
                            availablePages[domain] = freePagedPages(domain);
                            protectedDomains[domain].Reset(domain->maxPages);
                        }
                        std::vector<int> unreferenced;
                        const int prefix = ctx->prefillOffset ? 0 : PreviewResidentPrefix(model, ctx,
                            domain, unreferenced, previewManagers[domain], prefixPreviewExecutor);
                        int count = (int)ctx->currentTokens.size() - ctx->prefillOffset - prefix;
                        const bool chunked = scheduling.chunked && ctx->multimodalInput.empty();
                        const bool single = (!chunked && count > prefillChunk) || !ctx->multimodalInput.empty();
                        if (chunked) count = std::min(count, scheduledChunk);
                        if (chunked && scheduling.balanceDP && groupLoads[group].tokens + count >
                            std::max(1, prefillBatchLimit / prefillGroups)) {
                            groupLoads[group].capacityLimited = true;
                            continue;
                        }
                        if (candidates && (single || pendingTokens + count > prefillBatchLimit)) {
                            capacityLimited = true;
                            if (!scheduling.balanceDP) break;
                            continue;
                        }
                        if (sharedKvPool && !ctx->prefillOffset) {
                            auto &protectedPages = protectedDomains[domain];
                            long long pins = 0;
                            for (int page : unreferenced) pins += !protectedPages.Contains(page);
                            const long long growth = std::max(0LL, remainingPages(ctx, reserveHorizon(ctx)) - prefix / pageLen);
                            if (previewReserved[domain] + growth + pins > availablePages[domain]) {
                                capacityLimited = groupLoads[group].capacityLimited = true;
                                continue;
                            }
                            previewReserved[domain] += growth + pins;
                            for (int page : unreferenced) protectedPages.Insert(page);
                        }
                        candidatesToAdmit.push_back(i);
                        ++candidates;
                        newCandidates += ctx->prefillOffset == 0;
                        const int work = std::min(count, prefillChunk);
                        previewQueue.AddTokens(work);
                        pendingTokens += work;
                        groupLoads[group].tokens += work;
                        ++groupLoads[group].requests;
                        oldest = std::min(oldest, ctx->prefillOffset ? ctx->prefillQueuedAt : ctx->queuedAt);
                        if (ctx->prefillOffset) oldestChunk = std::min(oldestChunk, ctx->prefillQueuedAt);
                        capacityLimited |= single;
                        // Release targets decide when to run, not how many ready
                        // requests fit. Plan through the actual batch budget.
                        if (single || pendingTokens >= prefillBatchLimit) { batchFull = true; break; }
                    }
                    batchFull |= candidates >= requestLimit ||
                        (candidates > 0 && newCandidates >= slots) || pendingTokens >= prefillBatchLimit;
                    capacityLimited |= batchFull;
                }
                const auto now = PrefillBatchPolicy::Clock::now();
                // The experimental Qwen4 DP adapter needs both attention owners for
                // full throughput. Briefly yield the queue lock on an idle server
                // when the caller explicitly requests a collection window.
                if (model->model_type == "qwen4_exp" && !activeDecode && candidates == 1 &&
                    !capacityLimited && policy.maxWaitMs > 0 && now < policy.Deadline(oldest)) {
                    model->dictCV.wait_until(dictLocker, policy.Deadline(oldest));
                    continue;
                }
                const char *reason = scheduling.balanceDP
                    ? DecidePrefillGroups(policy, groupLoads, batchFull, oldest, now)
                    : policy.Decide(pendingTokens, candidates, activeDecode, capacityLimited, oldest, now);
                if (scheduling.chunked && oldestChunk != PrefillBatchPolicy::Clock::time_point::max() &&
                    now - oldestChunk >= std::chrono::milliseconds(scheduling.chunkWaitMs)) reason = "chunk_timeout";
                if (decodeOnly) reason = "decode_budget";
                deferPrefill = std::strcmp(reason, "wait") == 0 || std::strcmp(reason, "decode_budget") == 0;
                previewRegion.Stop();
                if (trace) {
                    trace->prefillDecision = reason;
                    trace->prefillCandidates = candidates;
                    trace->prefillCandidateTokens = pendingTokens;
                    trace->activeDecode = activeDecode;
                    trace->Mark("prefill_preview_ms");
                }
                if (!deferPrefill) {
                    pendingTokens = 0;
                    int admitted = 0;
                    std::vector<long long> admittedTokens(prefillGroups, 0);
                    // Restore only selected requests. Restore may find a shorter
                    // prefix than preview, so keep the actual token/page checks
                    // and rollback below; an estimate never authorizes allocation.
                    for (int i : candidatesToAdmit) {
                        if ((int)plannedPrefills.size() >= requestLimit) break;
                        const auto &order = orders[i];
                        auto *ctx = order.context;
                        if (ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxTotalLens ||
                            ctx->cacheLen + ctx->currentTokens.size() > (size_t)maxPromptTokens) continue;
                        if (!ctx->prefillOffset && (admitted >= slots || !model->CanAdmitResponseContext(ctx))) continue;
                        if (!ctx->prefillOffset && (modelPageAdmission || model->DeferHistoryCacheRestore()) &&
                            !restoreSelectedPrefix(ctx)) continue;
                        ctx->prefillPreview.reset();
                        int count = (int)ctx->currentTokens.size() - ctx->prefillOffset;
                        const bool chunked = scheduling.chunked && ctx->multimodalInput.empty();
                        const bool single = (!chunked && count > prefillChunk) || !ctx->multimodalInput.empty();
                        if (chunked) count = std::min(count, scheduledChunk);
                        const int group = model->GetPrefillBatchGroup(ctx);
                        if (chunked && scheduling.balanceDP && admittedTokens[group] + count >
                            std::max(1, prefillBatchLimit / prefillGroups)) {
                            if (!ctx->prefillOffset && ctx->cacheLen) restartPrefill(ctx);
                            continue;
                        }
                        if (!plannedPrefills.empty() && (single || pendingTokens + count > prefillBatchLimit)) {
                            if (!ctx->prefillOffset && ctx->cacheLen) restartPrefill(ctx);
                            if (!scheduling.balanceDP) break;
                            continue;
                        }
                        if (!ctx->prefillOffset && sharedKvPool && !reserveSharedRequest(ctx)) continue;
                        admitted += ctx->prefillOffset == 0;
                        plannedPrefills.insert(order.second);
                        plannedTokens[order.second] = count;
                        admittedTokens[group] += count;
                        pendingTokens += count;
                        if (single || pendingTokens >= (scheduling.balanceDP ? prefillBatchLimit : policy.targetTokens)) break;
                    }
                }
            }

            if (trace) trace->Mark("prefix_restore_plan_ms");
            bool requestStorageBlocked = false;
            for (int isPrompt = hasPrefillRequests || !(batchPrefill || sharedKvPool); isPrompt >= 0; --isPrompt) {
                int cnt = 0;
                if (isPrompt && deferPrefill) continue; // Keep decoding while collecting prompts.
                if (isPrompt == 0 && seqLens.size() > 0) {
                    continue;
                }
                int currentMaxLen = 0, admittedNew = 0;

                for (const auto &order : orders) {
                    const auto it = std::make_pair(order.second, order.context);
                    if (isPrompt && seqLens.size() > 0 && !batchPrefill) {
                        // TODO: multicuda支持多prompt一起推理
                        continue;
                    }
                    // Filter phases before counting active caches, so
                    // steady decode does not repeat a prefill scan.
                    if (it.second->isEnding) {
                        continue;
                    }
                    const bool pendingPrefill = ((batchPrefill || growthReserved || it.second->prefillOffset)
                        ? it.second->NeedsPrefill() : it.second->preTokens == 0);
                    if (isPrompt && !pendingPrefill) {
                        continue;
                    }
                    if (!isPrompt && pendingPrefill) {
                        continue;
                    }
                    if (!isPrompt && !CanBatchUnchunkedInput(seqLens, it.second->currentTokens.size(), prefillChunk)) {
                        continue;
                    }

                    if (isPrompt) {
                        if (batchPrefill && !plannedPrefills.count(it.first)) {
                            // Invalid requests still take the normal error path below.
                            if (it.second->cacheLen + it.second->currentTokens.size() <= (size_t)maxTotalLens &&
                                it.second->cacheLen + it.second->currentTokens.size() <= (size_t)maxPromptTokens)
                                continue;
                        }
                    }
                    const bool needsSlot = it.second->NeedsPrefill() && !it.second->prefillOffset;
                    if (managedReplay && recoveringKV && needsSlot &&
                        (activeRequests + admittedNew > 0 || !it.second->replayingKV)) continue;
                    if (needsSlot && activeRequests + admittedNew >= maxBatch) continue;

                    if (it.second->cacheLen + it.second->currentTokens.size() > maxTotalLens ||
                        it.second->cacheLen + it.second->currentTokens.size() >
                            (isPrompt ? maxPromptTokens : model->max_positions)) {
                        it.second->isEnding = true;
                        it.second->error = ResponseContextErrorPromptTooLong;
                        continue;
                    }

                    // The reserve is an admission-control heuristic.  It must not
                    // reject the only pending request forever when the configured
                    // token budget is smaller than the fixed 256-token reserve.
                    // A lone request can still make progress and the decode path
                    // below will stop it when no more KV space is available.
                    if (isPrompt && currentActivate > 0 &&
                        !fixedKvSlots && !growthReserved &&
                        lenSum + it.second->currentTokens.size() +
                            (currentActivate + 1) * 256 > maxTotalLens) {
                        continue;
                    }

                    if ((isPrompt || needsSlot) && !model->CanAdmitResponseContext(it.second)) {
                        if (modelPageAdmission) requestStorageBlocked = true;
                        continue;
                    }
                    if (isPrompt && !batchPrefill && !it.second->prefillOffset &&
                        (modelPageAdmission || model->DeferHistoryCacheRestore()) &&
                        !restoreSelectedPrefix(it.second)) continue;
                    if (isPrompt && !batchPrefill && sharedKvPool &&
                        !reserveSharedRequest(it.second)) continue;
                    const long long previousLenSum = lenSum;
                    if (!isPrompt) {
                        if (preallocatedPagedCache) {
                            if (!reservePagedAppend(it.second->pastKeyValues[model->kvCacheId].first,
                                                    it.second->currentTokens.size())) {
                                continue;
                            }
                        } else if (it.second->pastKeyValues[model->kvCacheId].first.isPagedKVCache) {
                            if (it.second->pastKeyValues[model->kvCacheId].first.pageLen == it.second->pastKeyValues[model->kvCacheId].first.lastPageLen) {
                                int sur = it.second->generationConfig.output_token_limit - it.second->curTokens;
                                int predictLen = 256;
                                if (sur > 0) {
                                    predictLen = std::min(predictLen, ((sur - 1) / 128 + 1) * 128);
                                }
                                if (lenSum + predictLen > limit) {
                                    continue;
                                }
                                lenSum += predictLen;
                            }
                        } else if (!fixedKvSlots) {
                            // Fixed host-backed slots are already admitted. Their logical KV
                            // views have no growable contiguous allocation.
                            if (it.second->pastKeyValues[model->kvCacheId].first.expansionDims[1] == it.second->pastKeyValues[model->kvCacheId].first.dims[1]) {
                                int sur = it.second->generationConfig.output_token_limit - it.second->curTokens;
                                int predictLen = 256;
                                if (sur > 0) {
                                    predictLen = std::min(predictLen, ((sur - 1) / 128 + 1) * 128);
                                }
                                if (lenSum + predictLen > limit) {
                                    continue;
                                }
                                lenSum += predictLen;
                            }
                        }
                    } else {
                        if (!batchPrefill && it.second->currentTokens.size() * 2 < currentMaxLen) {
                            continue;
                        }
                        if (preallocatedPagedCache) {
                            if (!reservePagedAppend(it.second->pastKeyValues[model->kvCacheId].first,
                                                    it.second->currentTokens.size())) {
                                continue;
                            }
                        } else {
                            lenSum += it.second->currentTokens.size();
                        }
                    }
                    if ((isPrompt || needsSlot) && !model->TryAdmitResponseContext(it.second)) {
                        lenSum = previousLenSum;
                        requestStorageBlocked = true;
                        continue;
                    }
                    if (isPrompt) {
                        currentMaxLen = std::max(currentMaxLen, (int)it.second->currentTokens.size());
                        ++currentActivate;
                    }
                    if (needsSlot) ++admittedNew;

                    const bool textPrompt = isPrompt && it.second->multimodalInput.empty();
                    const int remaining = int(it.second->currentTokens.size()) - it.second->prefillOffset;
                    const bool slice = interleaveKv && textPrompt &&
                        (it.second->prefillOffset || (activeDecode > 0 && remaining > prefillChunk));
                    const bool scheduledPrefill = slice || (textPrompt && batchPrefill && scheduling.chunked);
                    const int chunkTokens = slice ? std::min(prefillChunk, remaining) :
                        scheduledPrefill ? plannedTokens.at(it.first) : 0;
                    generationConfigs.push_back(it.second->generationConfig);
                    if (scheduledPrefill)
                        generationConfigs.back().prefill_chunk_remaining =
                            (int)it.second->currentTokens.size() - it.second->prefillOffset - chunkTokens;
                    if (generationConfigs.back().prefill_chunk_remaining <= 0)
                        model->PrepareToolCallConstraint(it.second, generationConfigs.back());
                    logits.push_back(CreatePendingResultLogits(it.second->generationConfig));

                    SetSamplingHistory(tokensManager, handles.size(),
                                       generationConfigs.back(), it.second->tokens);
                    handles.push_back(it.first);
                    selectedContexts.push_back(it.second);

                    const int prefillBase = it.second->cacheLen;
                    if (scheduledPrefill || it.second->preTokens == 0) {
                        it.second->intParams["add_special_tokens"] = it.second->cacheLen > 0 ? false : it.second->generationConfig.add_special_tokens;
                        it.second->intParams["promptLen"] = prefillBase + it.second->currentTokens.size();
                        it.second->intParams["index"] = 0;
                    } else {
                        it.second->intParams["index"]++;
                    }
                    if (scheduledPrefill) {
                        std::vector<float> positions(chunkTokens);
                        for (int j = 0; j < chunkTokens; ++j) {
                            ids.push_back(it.second->currentTokens[it.second->prefillOffset + j]);
                            positions[j] = prefillBase + it.second->prefillOffset + j;
                        }
                        seqLens.push_back(chunkTokens);
                        prefillTokens += chunkTokens;
                        attentionMasks.push_back(nullptr);
                        positionIds.push_back(new Data(FLOAT32, {1, chunkTokens}, positions));
                        ownedPositionIds.push_back(positionIds.back());
                    } else if (!isPrompt && it.second->multimodalInput.empty() &&
                        it.second->currentTokens.size() == 1) {
                        const size_t row = seqLens.size();
                        decodePositions[row] = (float)it.second->intParams["promptLen"] +
                            it.second->intParams["index"] - 1;
                        if (decodePositionIds.size() <= row)
                            decodePositionIds.emplace_back(FLOAT32, std::vector<int>{1, 1},
                                DataDevice::CPU, &decodePositions[row]);
                        ids.push_back((float)it.second->currentTokens[0]);
                        seqLens.push_back(1);
                        attentionMasks.push_back(nullptr);
                        positionIds.push_back(&decodePositionIds[row]);
                    } else {
                        Data inputIds, attentionMask, curPositionIds;
                        std::vector<std::vector<float> > tokens;
                        tokens.resize(1);
                        for (int i: it.second->currentTokens) {
                            tokens[0].push_back(i);
                        }
                        model->FillLLMInputs(tokens, it.second->intParams, inputIds, attentionMask, curPositionIds);
                        ToDataType(attentionMask, model->dataType);

                        seqLens.push_back(inputIds.Count(0));
                        if (isPrompt) {
                            prefillTokens += seqLens.back();
                        }
                        for (int i = 0; i < inputIds.Count(0); i++) {
                            ids.push_back(((float *) inputIds.cpuData)[i]);
                        }
                        if (attentionMask.dims.size() == 0) {
                            attentionMasks.push_back(nullptr);
                        } else {
                            attentionMasks.push_back(new Data());
                            attentionMask.ToDevice(DataDevice::CPU);
                            attentionMasks.back()->CopyFrom(attentionMask);
                        }
                        if (curPositionIds.dims.size() == 0) {
                            positionIds.push_back(nullptr);
                        } else {
                            positionIds.push_back(new Data());
                            ownedPositionIds.push_back(positionIds.back());
                            positionIds.back()->CopyFrom(curPositionIds);
                        }
                    }
                    it.second->preTokens += seqLens.back();
                    const size_t row = handles.size() - 1, begin = row * model->block_cnt;
                    const size_t end = begin + model->block_cnt;
                    const auto &cache = it.second->pastKeyValues;
                    if (pastKeyValues.size() < end ||
                        bindingGenerations[row] != it.second->generation ||
                        pastKeyValues[begin].first != &cache.front().first) {
                        if (pastKeyValues.size() < end) pastKeyValues.resize(end);
                        for (int layer = 0; layer < model->block_cnt; ++layer) {
                            auto &pair = it.second->pastKeyValues[layer];
                            pastKeyValues[begin + layer] = {&pair.first, &pair.second};
                        }
                        bindingGenerations[row] = it.second->generation;
                    }
                    if (isPrompt) {
                        cnt += scheduledPrefill ? chunkTokens : it.second->currentTokens.size();

                        if (batchPrefill ? cnt >= prefillBatchLimit || seqLens[0] > prefillChunk : cnt > 1024) {
                            break;
                        }
                        // break;
                    }

                    // Fixed slots and shared physical pools already reserve
                    // decode growth. A logical-length sum would double-count
                    // shared prefixes and serialize a fully admitted batch.
                    if (seqLens.size() >= maxBatch ||
                        (!fixedKvSlots && !growthReserved && lenSum + seqLens.size() * 128 > limit)) {
                        break;
                    }
                }
            }
            pastKeyValues.resize(handles.size() * model->block_cnt);
            tokensManager.units.resize(handles.size());
            if (trace) trace->Mark("batch_input_build_ms");
            if (seqLens.size() > 0) {
                if (trace) {
                    trace->submitted = true;
                    trace->phase = prefillTokens > 0 ? "prefill" : "decode";
                    trace->handles = handles;
                    trace->lengths = seqLens;
                    for (size_t row = 0; row < handles.size(); ++row) {
                        const Data *position = positionIds[row];
                        trace->contextBefore.push_back(position && position->dataDevice == DataDevice::CPU &&
                            position->dataType == FLOAT32 && position->cpuData && position->Count(0) > 0
                            ? (int)((const float *)position->cpuData)[0] : -1);
                        trace->cachedPrefix.push_back(model->responseContextDict.dicts.at(handles[row])->cacheLen);
                    }
                }
                std::vector <std::pair <Data, Data> > *pastKeyValue1;
                ResponseContext *singleContext = nullptr;
                bool isSingleText = false;
                if (seqLens.size() == 1) {
                    // Capture the selected request while holding dictLocker.
                    // The first map entry may be a different queued or
                    // completed request and can disappear during forward.
                    singleContext = model->responseContextDict.dicts.at(handles[0]);
                    pastKeyValue1 = &singleContext->pastKeyValues;
                    isSingleText = singleContext->multimodalInput.empty();
                }
                if (trace) trace->Mark("batch_finalize_ms");
                dictLocker.unlock();
                forwardLocker.lock();
                if (trace) trace->Mark("forward_lock_ms");
                if (prefillTokens) RelendExpertPages(*model);
                if (model->RetainCudaWorkspace()) {
                    Q4CudaTrimBigBuffer();
                } else {
                    Q4CudaClearBigBuffer();
                }
                Data inputIds = Data(DataType::FLOAT32, {1, (int) ids.size()}, ids);
                std::vector<int> ret;
                if (trace) trace->Mark("workspace_input_ms");
                std::chrono::system_clock::time_point profileStartTime;
                if (printProfile) {
                    profileStartTime = std::chrono::system_clock::now();
                    ClearProfiler();
                }
                auto prefillStartTime = std::chrono::steady_clock::now();
                if (trace) trace->Mark("pre_forward_ms");
                try {
                RequestWorkspaceScope recovery(model->recoverWorkspaceCapacity);
                std::vector<bool> mediaForward;
                for (size_t row = 0; row < selectedContexts.size(); ++row) {
                    auto &ctx = *selectedContexts[row];
                    if (ctx.multimodalInput.empty()) continue;
                    if (!prefillTokens && !ctx.replayingKV && seqLens[row] == 1 && positionIds[row] &&
                        model->PrepareMediaDecode(ctx, *positionIds[row])) continue;
                    if (mediaForward.empty()) mediaForward.resize(selectedContexts.size());
                    mediaForward[row] = true;
                }
                if (seqLens.size() > 1) {
                    if (!model->canDoBatchForward || !mediaForward.empty()) {
                        // Capture request owners under dictLocker above, as
                        // the single-request and batched paths already do.
                        // Forward must not block token consumers, new
                        // requests or cancellation behind GPU/NUMA work.
                        int offset = 0;
                        for (int i = 0; i < handles.size(); i++) {
                            Data inputIdNow;
                            SplitPrefillInput(inputIds, offset, seqLens[i], inputIdNow);
                            offset += seqLens[i];
                            LastTokensManager singleTokens;
                            singleTokens.units.push_back(tokensManager.units[i]);
                            if (!mediaForward.empty() && mediaForward[i]) {
                                std::vector<std::vector<float> *> rowLogits{logits[i]};
                                ret.push_back(ForwardMediaRequest(model, *selectedContexts[i], inputIdNow,
                                    attentionMasks[i] == nullptr ? Data() : *attentionMasks[i], *positionIds[i],
                                    generationConfigs[i], singleTokens, &rowLogits).at(0));
                                continue;
                            }
                            ret.push_back(model->Forward(inputIdNow,
                                                attentionMasks[i] == nullptr ? Data() : *attentionMasks[i],
                                                *positionIds[i],
                                                selectedContexts[i]->pastKeyValues,
                                                generationConfigs[i], singleTokens, logits[i]));
                        }
                    } else {
                        ret = model->ForwardBatch(seqLens.size(), inputIds, attentionMasks,
                                                positionIds, seqLens, pastKeyValues, generationConfigs,
                                                tokensManager, &logits);
                    }
                } else {
                    const int part = model->GetChunkedPrefillSize();
                    const int first = isSingleText ? model->PrefillPart(ids, 0, part) : part;
                    int chunkedPrefillToken = -1;
                    if (isSingleText && seqLens[0] > part &&
                        model->TryForwardChunkedPrefill(
                            inputIds, attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                            positionIds[0] == nullptr ? Data() : *positionIds[0],
                            *pastKeyValue1, generationConfigs[0], tokensManager,
                            logits[0], chunkedPrefillToken)) {
                        ret = {chunkedPrefillToken};
                    } else if (isSingleText && seqLens[0] > first) {
                        // A multimodal model owns its chunking and must receive the image payload.
                        int len = seqLens[0];
                        if (!pastKeyValue1->empty()) {
                            model->HintPrefillTokens(&(*pastKeyValue1)[0].first, inputIds, part);
                        }
                        for (int st = 0; st < len; ) {
                            auto chunkStartTime = std::chrono::steady_clock::now();
                            const int curLen = st == 0 ? first : model->PrefillPart(ids, st, part);
                            Data curInput, curPositionIds;
                            SplitPrefillInput(inputIds, st, curLen, curInput);
                            SplitPrefillInput(*positionIds[0], st, curLen, curPositionIds);

                            ret = std::vector <int> {model->Forward(curInput, Data(), curPositionIds,
                                *pastKeyValue1, generationConfigs[0], tokensManager, logits[0])};
                            st += curLen;
                            if (model->verbose) {
                                double spend = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - chunkStartTime).count();
                                printf("[Prompt] Long Prefill ... (%d/%d, %d%%). Speed: %.2f tokens / s.\n",
                                       st, len, st * 100 / len, spend > 0 ? curLen / spend : 0);
                                fflush(stdout);
                            }
                        }
                    } else {
                        if (!mediaForward.empty()) {
                            ret = ForwardMediaRequest(model, *singleContext, inputIds,
                                                attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                                                *positionIds[0],
                                                generationConfigs[0], tokensManager, &logits);
                        } else {
                            if (isSingleText && !pastKeyValue1->empty()) {
                                const bool diskNgram = model->ngramDevice == "disk";
                                const auto &tokens = singleContext->currentTokens;
                                if (diskNgram && singleContext->prefillOffset == 0 &&
                                    seqLens[0] > 1 && tokens.size() > (size_t)seqLens[0]) {
                                    Data fullInputIds(DataType::FLOAT32, {1, (int)tokens.size()});
                                    fullInputIds.Allocate(false);
                                    std::copy(tokens.begin(), tokens.end(), reinterpret_cast<float *>(fullInputIds.cpuData));
                                    model->HintPrefillTokens(&(*pastKeyValue1)[0].first, fullInputIds, part);
                                } else if (seqLens[0] >= 64 && (!diskNgram || singleContext->prefillOffset == 0)) {
                                    model->HintPrefillTokens(&(*pastKeyValue1)[0].first, inputIds, part);
                                }
                            }
                            ret = std::vector <int> {model->Forward(inputIds,
                                                            attentionMasks[0] == nullptr ? Data() : *attentionMasks[0],
                                                            *positionIds[0],
                                                            *pastKeyValue1, generationConfigs[0], tokensManager, logits[0])};
                        }
                    }
                }
                decodeBudget.Update(prefillTokens > 0, std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - prefillStartTime).count(),
                    activeDecode >= std::max(1, model->prefillBatchPolicy.minDecodeRequests), scheduling.fairnessMs);
                if (trace) trace->Mark("forward_dispatch_ms");
                if (model->verbose && prefillTokens > 0) {
                    double spend = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - prefillStartTime).count();
                    printf("[Prompt] %d Tokens. Time: %.3f s. Speed: %.2f tokens / s. Batch: %d.\n",
                           prefillTokens, spend, spend > 0 ? prefillTokens / spend : 0, (int)seqLens.size());
                    fflush(stdout);
                }
                if (printProfile) {
                    PrintLoopProfile("old", seqLens, (int)ret.size(), profileStartTime);
                }
                if (trace) trace->Mark("legacy_forward_log_ms");
                } catch (const std::exception &error) {
                    const bool diskReadFailed = dynamic_cast<const DiskEmbeddingReadError *>(&error);
                    if (!diskReadFailed && !dynamic_cast<const CudaWorkspaceExhausted *>(&error)) throw;
                    if (trace) trace->failed = true;
                    forwardLocker.unlock();
                    if (!dictLocker.owns_lock()) dictLocker.lock();
                    fprintf(stderr, "[fastq4] %s\n", error.what());
                    fflush(stderr);
                    bool retryPages = false;
                    // A peer can reject a grant after prefix COW or snapshot retention.
                    // Forward may already have touched private state, but has not
                    // published tokens. Rebuild affected rows from committed history.
                    retryPages = managedReplay && dynamic_cast<const PagedKVExhausted *>(&error) &&
                        std::all_of(selectedContexts.begin(), selectedContexts.end(), canReplay) &&
                        (handles.size() > 1 || std::any_of(model->responseContextDict.dicts.begin(),
                            model->responseContextDict.dicts.end(), [&](const auto &entry) {
                                return entry.first != handles.front() && !entry.second->isEnding &&
                                    (!entry.second->NeedsPrefill() || entry.second->prefillOffset);
                            }));
                    for (int handle : handles) {
                        auto *context = model->responseContextDict.GetHandle(handle);
                        if (context) {
                            if (retryPages) {
                                retractForReplay(context);
                                continue;
                            }
                            context->isEnding = true;
                            context->error = diskReadFailed ? ResponseContextErrorRuntime :
                                                              ResponseContextErrorPromptTooLong;
                        }
                    }
                    model->NotifyResponseReady();
                    ReleasePendingResultLogits(logits);
                    for (auto *mask : attentionMasks) delete mask;
                    for (auto *position : ownedPositionIds) delete position;
                    continue;
                }
                forwardLocker.unlock();
                dictLocker.lock();
                if (trace) trace->Mark("result_lock_ms");

                if (model->verbose) {
                    auto nowTime = std::chrono::system_clock::now();
                    if (prefillTokens > 0) {
                        lastRecordTime = nowTime;
                        genTokens = 0;
                    } else {
                        genTokens += seqLens.size();
                    }
                    float spend = GetSpan(lastRecordTime, nowTime);
                    if (spend > 1) {
                        int alive = 0, pending = 0;
                        long long aliveLen = 0;
                        for (auto &it: model->responseContextDict.dicts) {
                            if (it.second->isEnding) {
                                continue;
                            }
                            if (!it.second->NeedsPrefill() || it.second->prefillOffset > 0) {
                                alive++;
                                aliveLen += allocatedTokens(it.second->pastKeyValues[model->kvCacheId].first);
                            } else {
                                pending++;
                            }
                        }
                        printf("[Decode] alive = %d, pending = %d, contextLen = %lld, Speed: %f tokens / s.\n", alive, pending, aliveLen, (float)genTokens / spend);
                        fflush(stdout);
                        lastRecordTime = nowTime;
                        genTokens = 0;
                    }
                }

                if (trace) trace->Mark("legacy_decode_log_ms");
                inference_trace::DetailRegion postRegion("postprocess");
                const bool haveSuffixes = !prefillTokens && model->TakeVerifiedSuffixes(
                    selectedContexts, ret, maxTotalLens, verifiedSuffixes);
                if (detail) detail->Count("requests", handles.size());
                for (int i = 0; i < handles.size(); i++) {
                    inference_trace::DetailSpan tokenTrace("lookup", detail);
                    auto &it = *model->responseContextDict.dicts.find(handles[i]);
                    tokenTrace.Next("stop_check_and_record");
                    if (generationConfigs[i].prefill_chunk_remaining > 0) {
                        decodeBetweenChunks = interleaveKv;
                        it.second->prefillOffset += seqLens[i];
                        it.second->prefillQueuedAt = PrefillBatchPolicy::Clock::now();
                        continue; // No sampling, output, EOS, grammar or output-limit update.
                    }
                    it.second->prefillOffset = 0;
                    it.second->replayingKV = false;
                    int curRet = ret[i];
                    size_t suffixIndex = 0;
                    do {
                        tokenTrace.Next("token_state_and_queue");
                        if (model->CommitGeneratedToken(*it.second, curRet, maxTotalLens))
                            QueueGeneratedResultLogits(it.second, logits, i);
                        if (it.second->isEnding) break;
                        if (haveSuffixes) {
                            if (suffixIndex == verifiedSuffixes[i].size()) break;
                            curRet = verifiedSuffixes[i][suffixIndex++];
                        } else if (!model->PopPendingResponseToken(it.second, curRet, curRet)) break;
                        ++it.second->intParams["index"];
                        ++it.second->preTokens;
                        if (model->verbose) ++genTokens;
                    } while (true);
                }
                {
                    inference_trace::DetailSpan notifyTrace("notify_consumers", detail);
                    model->NotifyResponseReady();
                }
                {
                    inference_trace::DetailSpan logitsTrace("release_logits", detail);
                    ReleasePendingResultLogits(logits);
                }
                postRegion.Stop();
                if (trace) trace->Mark("postprocess_ms");
            } else {
                if (requestStorageBlocked) {
                    // A retained slot may be released by an output
                    // consumer or another owner. Retry without
                    // terminating an unrelated active request.
                    model->dictCV.wait_for(dictLocker, std::chrono::milliseconds(10));
                    continue;
                }
                // Finished requests keep their pages until the
                // caller drains their output and removes them.
                // Wait for that release instead of terminating a
                // live request which could then fit in the pool.
                if (preallocatedPagedCache && std::any_of(
                        model->responseContextDict.dicts.begin(),
                        model->responseContextDict.dicts.end(),
                        [&](const auto &entry) {
                            return entry.second->isEnding && allocatedTokens(
                                entry.second->pastKeyValues[model->kvCacheId].first) > 0;
                        })) {
                    model->dictCV.wait(dictLocker);
                    continue;
                }
                long long maxLen = 0;
                int select = -1;
                for (auto &it: model->responseContextDict.dicts) {
                    if (it.second->isEnding) continue;
                    const auto used = allocatedTokens(it.second->pastKeyValues[model->kvCacheId].first);
                    if (used > maxLen) {
                        maxLen = used;
                        select = it.first;
                    }
                }
                if (select != -1) {
                    model->responseContextDict.dicts[select]->isEnding = true;
                    continue;
                }
            }

            for (int i = 0; i < attentionMasks.size(); i++) {
                delete attentionMasks[i];
            }
            for (Data *position : ownedPositionIds) delete position;
            if (trace) trace->Mark("cleanup_ms");

            if (seqLens.size() == 0) {
                model->dictCV.wait(dictLocker);
            }
        }
    }

    int ModelRuntime::LaunchResponseTokens(const std::vector<int> &inputTokens,
                                      const q4core::GenerationConfig &generationConfig,
                                      const std::map <std::string, std::vector <Data*> > &multimodalInput,
                                      const RequestMetadata &metadata) {
        if (metadata.sessionKey.size() > 512)
            throw std::invalid_argument("session key exceeds 512 bytes");
        if (!multimodalInput.empty()) {
            if (const char *error = MultimodalRequestError()) throw std::invalid_argument(error);
        }
        {
            std::lock_guard<std::mutex> lock(mainLoopLocker);
            if (!mainLoop) mainLoop = new std::thread(&ModelRuntime::RunScheduler, this);
        }

        dictLocker.lock();
        int handleId = responseContextDict.CreateHandle();
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        context->Init(this->block_cnt, this->dataType, this->kvCacheDataType);
        context->requestMetadata = metadata;
        context->inputTokens = (int)inputTokens.size();
        context->currentTokens = inputTokens;
        context->allTokens = inputTokens;
        context->generationConfig = generationConfig;
        context->generationConfig.thinking = PromptThinkingMask(inputTokens);
        context->multimodalInput = multimodalInput;
        context->tokens = LastTokensUnit(generationConfig.last_n);

        // A restored text prefix can bypass the multimodal prefill path, while
        // a restored media prefix may belong to different images with the same
        // placeholder tokens. Keep request-local KV reuse, but do not restore
        // cross-request token-only caches for multimodal prompts.
        bool allowHistoryCache = context->multimodalInput.empty();
        bool restoredNativeHistory = !ManagesPagedKVAdmission() && !this->DeferHistoryCacheRestore() &&
            (allowHistoryCache ? this->TryRestoreRequestHistory(context) :
                                 this->TryRestoreMultimodalHistoryCache(context));

        auto cache = !allowHistoryCache || restoredNativeHistory || !this->UseGenericHistoryCache() ?
                     std::make_pair((PastKVCacheMemory*)nullptr, 0) :
                     pastKVCacheManager.Get(inputTokens);
        if (cache.first != nullptr && cache.second > 0) {
            int len = cache.second;

            forwardLocker.lock();
            for (int i = 0; i < this->block_cnt; i++) {
                if (cache.first->kv[i].first.isLinearAttention) {
                    context->pastKeyValues[i].first.CopyFrom(cache.first->kv[i].first);
                    context->pastKeyValues[i].second.CopyFrom(cache.first->kv[i].second);
                } else {
                    Split(cache.first->kv[i].first, 1, 0, len, context->pastKeyValues[i].first);
                    Split(cache.first->kv[i].second, 1, 0, len, context->pastKeyValues[i].second);
                    auto kdims = context->pastKeyValues[i].first.dims, vdims = context->pastKeyValues[i].second.dims;
                    kdims[1] = ((kdims[1] - 1) / 128 + 1) * 128;
                    vdims[1] = ((vdims[1] - 1) / 128 + 1) * 128;
                    context->pastKeyValues[i].first.Expansion(kdims);
                    context->pastKeyValues[i].second.Expansion(vdims);
                    // context->pastKeyValues[i].first.CopyFrom(cache.first->kv[i].first);
                    // context->pastKeyValues[i].second.CopyFrom(cache.first->kv[i].second);
                }
            }
            forwardLocker.unlock();
            context->currentTokens.erase(context->currentTokens.begin(), context->currentTokens.begin() + len);
            context->cacheLen = len;
        }

        this->OnResponseContextCreated(context);

        dictLocker.unlock();
        // Scheduler and token consumers share this condition variable. A
        // single notification can wake only a consumer and strand new work.
        NotifyResponseReady();
        return handleId;
    }

    bool ModelRuntime::CanFetchResponse(int handleId) {
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return true;
        } else {
            return (context->resultTokenQueue.size() > 0 || context->isEnding);
        }
    }

    static void CopyResponseStatistics(const ResponseContext &context, int *statistics) {
        int inputTokens = std::max(0, context.inputTokens);
                       const int cached = context.originalCachedInputTokens >= 0 ? context.originalCachedInputTokens : context.cacheLen;
        statistics[0] = std::min(inputTokens, std::max(0, cached));
        statistics[1] = inputTokens - statistics[0];
        statistics[2] = std::max(0, context.curTokens);
    }

    bool ModelRuntime::GetResponseStatistics(int handleId, int &cachedInputTokens,
                                        int &missedInputTokens, int &outputTokens) {
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        cachedInputTokens = 0;
        missedInputTokens = 0;
        outputTokens = 0;
        if (context == nullptr) {
            return false;
        }

        int statistics[3];
        CopyResponseStatistics(*context, statistics);
        cachedInputTokens = statistics[0];
        missedInputTokens = statistics[1];
        outputTokens = statistics[2];
        return true;
    }

    void ModelRuntime::AbortResponse(int handleId) {
        AbortResponse(handleId, 0);
    }

    void ModelRuntime::AbortResponse(int handleId, uint64_t generation) {
        {
            std::lock_guard<std::mutex> lock(dictLocker);
            ResponseContext *context = responseContextDict.GetHandle(handleId);
            if (!context || (generation && context->generation != generation)) return;
            context->isAbort = true;
        }
        NotifyResponseReady();
    }

    uint64_t ModelRuntime::GetResponseGeneration(int handleId) {
        std::lock_guard<std::mutex> lock(dictLocker);
        const auto *context = responseContextDict.GetHandle(handleId);
        return context ? context->generation : 0;
    }

    void ModelRuntime::WakeResponseOutput() {
        {
            std::lock_guard<std::mutex> lock(responseOutputMutex);
            ++responseOutputVersion;
        }
        responseOutputCV.notify_all();
    }

    void ModelRuntime::NotifyResponseReady() {
        // Preserve the scheduler and old blocking readers' notification semantics.
        dictCV.notify_all();
        WakeResponseOutput();
    }

    int ModelRuntime::FetchResponses(const int *handles, const uint64_t *generations, int requests,
                               int maxTokensPerRequest, int *tokens, int tokenCapacity,
                               int *records, int recordCapacity, int timeoutMs, uint64_t &version) {
        if (requests < 0 || maxTokensPerRequest <= 0 || tokenCapacity < 0 || recordCapacity < 0 ||
            (requests && (!handles || !generations)) || (tokenCapacity && !tokens) ||
            (recordCapacity && !records)) return -2;
        int written = 0, used = 0;
        bool retired = false;
        {
            std::lock_guard<std::mutex> lock(dictLocker);
            if (isFree) return -1;
            for (int i = 0; i < requests && written < recordCapacity; ++i) {
                auto *context = responseContextDict.GetHandle(handles[i]);
                int statistics[3] = {-1, -1, -1};
                int status = 0, count = 0, offset = used;
                if (!context || !generations[i] || context->generation != generations[i] || context->isAbort) {
                    status = -1;
                } else {
                    CopyResponseStatistics(*context, statistics);
                    while (!context->resultTokenQueue.empty() &&
                           count < maxTokensPerRequest && used < tokenCapacity) {
                        tokens[used++] = context->resultTokenQueue.front();
                        context->resultTokenQueue.pop();
                        ++count;
                    }
                    if (context->resultTokenQueue.empty() && context->isEnding) {
                        const auto error = context->error;
                        status = error == ResponseContextErrorPromptTooLong ? -2 :
                            error == ResponseContextErrorRuntime ? -3 : -1;
                        RemoveResponseContext(handles[i]);
                        retired = true;
                    }
                }
                if (count || status) {
                    int *record = records + written++ * 7;
                    record[0] = i; record[1] = offset; record[2] = count; record[3] = status;
                    std::copy(statistics, statistics + 3, record + 4);
                }
            }
        }
        if (retired) NotifyResponseReady();
        // Never hold the output mutex while acquiring dictLocker. A persistent version also
        // catches a Python registration/cancel/credit wake before this call starts waiting.
        std::unique_lock<std::mutex> lock(responseOutputMutex);
        if (!written && timeoutMs > 0 && responseOutputVersion == version) {
            responseOutputCV.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                [&] { return responseOutputVersion != version; });
        }
        version = responseOutputVersion;
        return written;
    }

    int ModelRuntime::FetchResponseTokens(int handleId) {
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return -1;
        } else {
            const uint64_t generation = context->generation;
            while (true) {
                context = responseContextDict.GetHandle(handleId);
                if (context == nullptr || context->isAbort) return -1;
                if (context->resultTokenQueue.size() > 0) {
                    int ret = context->resultTokenQueue.front();
                    context->resultTokenQueue.pop();
                    return ret;
                } else {
                    if (context->isEnding) {
                        ResponseContextError err = context->error;
                        RemoveResponseContext(handleId);
                        dictLocker.unlock();
                        NotifyResponseReady();
                        if (err == ResponseContextErrorPromptTooLong) {
                            return -2;
                        }
                        if (err == ResponseContextErrorRuntime) return -3;
                        return -1;
                    }
                }
                dictCV.wait_for(dictLocker, std::chrono::seconds(1));
                context = responseContextDict.GetHandle(handleId);
                if (!context || context->generation != generation) return -1;
            }
        }
    }

    int ModelRuntime::FetchResponseTokensBatch(int handleId, int *output,
                                          int maxTokens) {
        return FetchResponseTokensBatch(handleId, output, maxTokens, nullptr);
    }

    int ModelRuntime::FetchResponseTokensBatch(int handleId, int *output,
                                          int maxTokens, int *statistics) {
        if (statistics != nullptr) {
            std::fill(statistics, statistics + 3, -1);
        }
        if (output == nullptr || maxTokens <= 0) {
            return 0;
        }
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return -1;
        }
        const uint64_t generation = context->generation;
        while (true) {
            if (context->isAbort) return -1;
            if (statistics != nullptr) {
                CopyResponseStatistics(*context, statistics);
            }
            if (!context->resultTokenQueue.empty()) {
                int count = 0;
                while (count < maxTokens &&
                       !context->resultTokenQueue.empty()) {
                    output[count++] = context->resultTokenQueue.front();
                    context->resultTokenQueue.pop();
                }
                return count;
            }
            if (context->isEnding) {
                ResponseContextError err = context->error;
                RemoveResponseContext(handleId);
                dictLocker.unlock();
                NotifyResponseReady();
                return err == ResponseContextErrorPromptTooLong ? -2 :
                       err == ResponseContextErrorRuntime ? -3 : -1;
            }
            // The async Python server used to pair CanFetchResponse() with a
            // zero-sleep polling loop here.  During a long CUDA graph replay
            // that loop continuously reacquired dictLocker and delayed the
            // scheduler precisely when it wanted to publish the accepted
            // speculative block.  Wait for the scheduler notification instead.
            // The bounded timeout preserves the server's periodic prefill
            // keepalive even if a legacy scheduler misses a notification.
            const auto status = dictCV.wait_for(dictLocker, std::chrono::seconds(1));
            context = responseContextDict.GetHandle(handleId);
            if (context == nullptr || context->generation != generation) {
                return -1;
            }
            if (status == std::cv_status::timeout) return 0;
        }
    }

    int ModelRuntime::FetchResponseLogits(int handleId, std::vector<float> &logits) {
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        ResponseContext *context = responseContextDict.GetHandle(handleId);
        if (context == nullptr) {
            return -1;
        } else {
            const uint64_t generation = context->generation;
            while (true) {
                context = responseContextDict.GetHandle(handleId);
                if (context == nullptr || context->isAbort) return -1;
                if (context->resultTokenQueue.size() > 0) {
                    int ret = context->resultTokenQueue.front();
                    context->resultTokenQueue.pop();
                    if (!context->resultLogits.empty()) {
                        logits = *context->resultLogits.front();
                        delete context->resultLogits.front();
                        context->resultLogits.pop();
                    }
                    return ret;
                } else {
                    if (context->isEnding) {
                        RemoveResponseContext(handleId);
                        dictLocker.unlock();
                        NotifyResponseReady();
                        return -1;
                    }
                }
                dictCV.wait_for(dictLocker, std::chrono::seconds(1));
                context = responseContextDict.GetHandle(handleId);
                if (!context || context->generation != generation) return -1;
            }
        }
    }

    void ModelRuntime::AddPromptCache(const std::vector <int> &inputTokens) {
        std::unique_lock<std::mutex> dictLocker(this->dictLocker);
        auto cache = pastKVCacheManager.Get(inputTokens);
        if (cache.first != nullptr && cache.first->inputToken.size() == inputTokens.size()) {
            return;
        }
        Data inputIds, attentionMask, positionIds;
        std::vector<std::pair<Data, Data> > pastKeyValues;
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValues.push_back(std::make_pair(Data(this->kvCacheDataType), Data(this->kvCacheDataType)));
            pastKeyValues.back().first.SetKVCache();
            pastKeyValues.back().second.SetKVCache();
        }

        int promptLen = inputTokens.size(), index = 0;
        int add_special_tokens = false;
        std::vector <std::vector <float> > fInputTokens;
        fInputTokens.resize(1);
        for (int i = 0; i < inputTokens.size(); i++) {
            fInputTokens[0].push_back(inputTokens[i]);
        }
        FillLLMInputs(fInputTokens, {{"promptLen", promptLen}, {"index", index}, {"add_special_tokens", add_special_tokens}},
                      inputIds, attentionMask, positionIds);
        ToDataType(attentionMask, this->dataType);
        int ret = Forward(inputIds, attentionMask, positionIds, pastKeyValues);
        pastKVCacheManager.Record(inputTokens, inputTokens.size(), &pastKeyValues);
    }

    bool ModelRuntime::NeedAttentionMask(int qlen, int klen) {
        return true;
    }

    // 根据输入的tokens生成LLM推理的输入
    void ModelRuntime::FillLLMInputs(std::vector <std::vector <float> > &inputTokens,
                               const std::map <std::string, int> &params,
                               Data &inputIds, Data &attentionMask, Data &positionIds) {
        inputIds.ToDevice(DataDevice::CPU);
        attentionMask.ToDevice(DataDevice::CPU);
        positionIds.ToDevice(DataDevice::CPU);

        int index = params.find("index")->second;
        int promptLen = params.find("promptLen")->second;

        if (inputTokens[0].size() > 1) {
            int seqLen = inputTokens[0].size();
            std::vector <float> vpids = std::vector <float> (seqLen, 0);
            for (int i = 0; i < seqLen; i++) {
                vpids[i] = promptLen - seqLen + i;
            }
            inputIds.CopyFrom(Data(DataType::FLOAT32, {1, seqLen}, inputTokens[0]));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {1, seqLen}, vpids));

            if (NeedAttentionMask(seqLen, promptLen)) {
                std::vector <float> vmask = std::vector <float> (seqLen * promptLen, 0);
                for (int i = 0; i < seqLen; i++) {
                    vpids[i] = promptLen - seqLen + i;
                    for (int j = i + 1; j < seqLen; j++) {
                        vmask[i * promptLen + (promptLen - seqLen + j)] = 1;
                    }
                }
                attentionMask.CopyFrom(Data(DataType::FLOAT32, {seqLen, promptLen}, vmask));
            } else {
                attentionMask = Data();
            }
        } else {
            inputIds.CopyFrom(Data(DataType::FLOAT32, {1, 1}, inputTokens[0]));
            attentionMask = Data();
            positionIds.CopyFrom(Data(DataType::FLOAT32, {1, 1}, {(float) promptLen + index - 1}));
        }
    }

    // 根据输入的tokens生成LLM推理的输入
    void ModelRuntime::FillLLMInputsBatch(std::vector<std::vector<float>> &inputTokens,
                                     const std::vector<std::map<std::string, int>> &params, q4core::Data &inputIds,
                                     q4core::Data &attentionMask, q4core::Data &positionIds) {
        inputIds.ToDevice(DataDevice::CPU);
        attentionMask.ToDevice(DataDevice::CPU);
        positionIds.ToDevice(DataDevice::CPU);

        int batch = inputTokens.size();
        int index = params[0].find("index")->second;
        if (index == 0) {
            std::vector <int> seqLens;
            seqLens.resize(batch);
            int maxLen = 0;
            for (int i = 0; i < batch; i++) {
                maxLen = std::max(maxLen, (int)inputTokens[i].size());
                seqLens[i] = (int)inputTokens[i].size();
            }

            std::vector <float> ids = std::vector <float> (batch * maxLen, 0);
            std::vector <float> vpids = std::vector <float> (batch * maxLen, 0);
            std::vector <float> vmask = std::vector <float> (batch * maxLen * maxLen, 0);
            for (int i = 0; i < batch; i++) {
                auto &tokens = inputTokens[i];
                int len = tokens.size(), base = maxLen - len;
                for (int j = 0; j < len; j++) {
                    ids[i * maxLen + base + j] = tokens[j];
                }
                for (int j = 0; j < len; j++) {
                    vpids[i * maxLen + base + j] = j;
                }

                std::fill(vmask.data() + i * maxLen * maxLen,
                        vmask.data() + i * maxLen * maxLen + (maxLen - len) * maxLen, 1.0);
                for (int j = maxLen - len; j < maxLen; j++) {
                    std::fill(vmask.data() + i * maxLen * maxLen + j * maxLen,
                            vmask.data() + i * maxLen * maxLen + j * maxLen + maxLen - len, 1.0);
                }
                for (int j = 0; j < len; j++) {
                    for (int k = j + 1; k < len; k++) {
                        vmask[i * maxLen * maxLen + (base + j) * maxLen + base + k] = 1;
                    }
                }
            }

            inputIds.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen}, ids));
            attentionMask.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen, maxLen}, vmask));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen}, vpids));
        } else {
            std::vector <float> pids = std::vector <float> (batch);
            std::vector <float> fret;
            for (int i = 0; i < batch; i++) {
                fret.push_back(inputTokens[i][0]);
            }
            int maxLen = 0;
            for (int i = 0; i < batch; i++) {
                int promptLen = params[i].find("promptLen")->second;
                maxLen = std::max(promptLen, maxLen);
                pids[i] = promptLen + index - 1;
            }
            maxLen += index;
            std::vector <float> vmasks = std::vector <float> (batch * maxLen, 0.0f);
            for (int i = 0; i < batch; i++) {
                int curLen = params[i].find("promptLen")->second + index;
                for (int j = 0; j < maxLen - curLen; j++) {
                    vmasks[i * maxLen + j] = 1.0f;
                }
            }

            inputIds.CopyFrom(Data(DataType::FLOAT32, {batch, 1}, fret));
            attentionMask.CopyFrom(Data(DataType::FLOAT32, {batch, 1, maxLen}, vmasks));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {batch, 1}, pids));
        }
    }

    void ModelRuntime::SetAdapter(const std::string &name) {
        if (weight.peftDict.find(name) == weight.peftDict.end()) {
            Q4Error("Can`t find adapter name: " + name);
        }
        adapterName = name;
    }

    void ModelRuntime::DisableAdapter() {
        adapterName = "";
    }

    bool ModelRuntime::SetSaveHistoryChat(bool save) {
        this->saveHistoryChat = save;
            return true;
    }

    void ModelRuntime::SetMoeExperts(int experts) {
        this->num_experts_per_tok = std::max(1, experts - this->n_shared_experts);
        return;
    }

    void ModelRuntime::SetChunkedPrefillSize(int size) {
        this->chunkedPrefillSize = size;
    }

    int ModelRuntime::GetChunkedPrefillSize() {
        if (kvMemConfig.enabled) return kvMemConfig.prefillTokens;
        if (this->chunkedPrefillSize >= 0) {
            return this->chunkedPrefillSize;
        }
        return this->defaultChunkedPrefillSize;
    }

    int ModelRuntime::GetBatchedPrefillTokenLimit() {
        if (SupportsPrefillBatching() && prefillBatchPolicy.targetTokens > 0)
            // KVMem can use smaller per-request chunks than the explicitly
            // configured aggregate prefill budget. Keep the release target
            // independent of that hard budget, as in ordinary chunked prefill.
            return std::max({GetChunkedPrefillSize(), chunkedPrefillSize, prefillBatchPolicy.targetTokens});
        return this->GetChunkedPrefillSize();
    }

    bool ModelRuntime::SetKVAdmissionReserve(int tokens) {
        std::lock_guard<std::mutex> lock(mainLoopLocker);
        if (mainLoop || tokens < 0) return false;
        kvAdmissionReserve = tokens;
        return true;
    }

    void ModelRuntime::ReleaseKVForReplay(ResponseContext *context) {
        for (auto &kv : context->pastKeyValues) {
            ReleasePagedCachePages(kv.first, true);
            ReleasePagedCachePages(kv.second, true);
        }
    }

    bool ModelRuntime::SetPrefillScheduling(bool balanceDP, int adaptiveRequests, bool chunked,
                                       int chunkWaitMs, int fairnessMs) {
        std::lock_guard<std::mutex> lock(mainLoopLocker);
        if (mainLoop || prefillBatchPolicy.targetTokens <= 0 || adaptiveRequests < 0 ||
            chunkWaitMs < 0 || fairnessMs < 0 || (!chunked && (chunkWaitMs || fairnessMs)) ||
            (chunked && (!SupportsChunkedPrefillScheduling() || GetChunkedPrefillSize() <= 0))) return false;
        prefillScheduling = {balanceDP, chunked, adaptiveRequests, chunkWaitMs, fairnessMs};
        return true;
    }

    bool ModelRuntime::SetPrefillBatching(int targetTokens, int maxWaitMs, int targetRequests,
                                    int maxRequests, int minDecodeRequests) {
        std::lock_guard<std::mutex> lock(mainLoopLocker);
        if (mainLoop != nullptr || targetTokens < 0 || maxWaitMs < 0 || targetRequests < 0 ||
            maxRequests < 0 || minDecodeRequests < 0 ||
            ((maxWaitMs > 0 || targetRequests > 0 || maxRequests > 0 || minDecodeRequests > 0) && targetTokens == 0) ||
            (maxRequests > 0 && targetRequests > maxRequests) ||
            (targetTokens > 0 && !SupportsPrefillBatching())) return false;
        prefillBatchPolicy = {targetTokens, maxWaitMs, targetRequests, maxRequests, minDecodeRequests};
        if (targetTokens == 0) prefillScheduling = {};
        return true;
    }

    void ModelRuntime::SetDataType(DataType dataType) {
        if (dataType != FLOAT32 && dataType != FLOAT16 && dataType != BFLOAT16)
            throw std::invalid_argument("Compute type must be float32, float16 or bfloat16.");
        this->dataType = dataType;
        if (!this->useCustomKVCacheDataType) {
            this->kvCacheDataType = dataType;
        }
    }

    void ModelRuntime::SetIndexerDataType(DataType dataType) {
        Q4Check(dataType == DATA_AUTO_NONE, "--indexer_dtype is not supported by this model.");
    }

    void ModelRuntime::SetKVCacheDataType(DataType dataType) {
        if (dataType == DataType::FP4_E2M1 && model_type != "qwen4_exp") {
            Q4Error("FP4 KV cache requires Qwen4-Exp CUDA attention.");
        }
        if (dataType == DataType::FLOAT32 ||
            dataType == DataType::FLOAT16 ||
            dataType == DataType::BFLOAT16 ||
            dataType == DataType::FP8_E4M3 || dataType == DataType::FP4_E2M1) {
            this->kvCacheDataType = dataType;
            this->useCustomKVCacheDataType = true;
        } else {
            Q4Error("SetKVCacheDataType Error: datatype should be float32, float16, bfloat16, fp8_e4m3 or fp4_e2m1");
        }
    }

    void ModelRuntime::SetMoeAtype(DataType type) {
        if (type == DataType::DATA_AUTO_NONE) {
            this->moeAtype = DataType::FLOAT32;
            this->useCustomMoeAtype = false;
        } else if (type == DataType::FLOAT32 || type == DataType::FLOAT16 || type == DataType::BFLOAT16) {
            this->moeAtype = type;
            this->useCustomMoeAtype = true;
        } else {
            Q4Error("SetMoeAtype Error: moe_atype should be auto, float32, float16 or bfloat16");
        }
    }

    void ModelRuntime::UpdateRotaryPtr(Data **sinDataPtr, Data **cosDataPtr, const std::string &device) {
        if (this->deviceSinDatas.find(device) == this->deviceSinDatas.end()) {
            this->deviceSinDatas[device] = new Data();
            this->deviceCosDatas[device] = new Data();
            Mul(sinData, 1.0f, *this->deviceSinDatas[device]);
            Mul(cosData, 1.0f, *this->deviceCosDatas[device]);
        }

        *sinDataPtr = this->deviceSinDatas[device];
        *cosDataPtr = this->deviceCosDatas[device];
    }

    static int GetCacheLen(const Data &cache) {
        if (cache.kvMemConfig) return cache.dims.size() > 1 ? cache.dims[1] : 0;
        if (cache.isPagedKVCache) {
            if (cache.pageIndex.empty()) {
                return 0;
            }
            return (cache.pageIndex.size() - 1) * cache.pageLen + cache.lastPageLen;
        }
        if (cache.dims.size() > 1) {
            return cache.dims[1];
        }
        if (cache.expansionDims.size() > 1) {
            return cache.expansionDims[1];
        }
        return 0;
    }

    static int GetTokenGrowingCacheLen(const ModelRuntime *model, std::vector <std::pair <Data, Data> > &pastKeyValues) {
        auto tryGetLen = [&](int idx) {
            if (idx < 0 || idx >= (int)pastKeyValues.size()) {
                return 0;
            }
            auto &pastKey = pastKeyValues[idx].first;
            auto &pastValue = pastKeyValues[idx].second;
            if (pastKey.isLinearAttention || pastValue.isLinearAttention) {
                return 0;
            }
            int len = GetCacheLen(pastKey);
            if (len > 0) {
                return len;
            }
            return GetCacheLen(pastValue);
        };

        int len = tryGetLen(model->kvCacheId);
        if (len > 0) {
            return len;
        }
        for (int i = 0; i < (int)pastKeyValues.size(); i++) {
            len = tryGetLen(i);
            if (len > 0) {
                return len;
            }
        }
        return 0;
    }

    static int GetTokenGrowingCacheLen(
            const ModelRuntime *model,
            const std::vector <std::pair <Data*, Data*> > &pastKeyValues,
            int requestIndex,
            int batch) {
        int cacheBegin = 0;
        int cacheEnd = (int)pastKeyValues.size();
        bool flattenedByRequest = batch > 0 && model->block_cnt > 0 &&
            (int)pastKeyValues.size() == batch * model->block_cnt;
        if (flattenedByRequest) {
            cacheBegin = requestIndex * model->block_cnt;
            cacheEnd = cacheBegin + model->block_cnt;
        }

        auto tryGetLen = [&](int layerIndex) {
            int idx = flattenedByRequest ? cacheBegin + layerIndex : layerIndex;
            if (idx < 0 || idx >= (int)pastKeyValues.size()) {
                return 0;
            }
            auto *pastKey = pastKeyValues[idx].first;
            auto *pastValue = pastKeyValues[idx].second;
            if (pastKey == nullptr || pastValue == nullptr) {
                return 0;
            }
            if (pastKey->isLinearAttention || pastValue->isLinearAttention) {
                return 0;
            }
            int len = GetCacheLen(*pastKey);
            if (len > 0) {
                return len;
            }
            return GetCacheLen(*pastValue);
        };

        int len = tryGetLen(model->kvCacheId);
        if (len > 0) {
            return len;
        }
        int layerCount = flattenedByRequest ? model->block_cnt : cacheEnd - cacheBegin;
        for (int i = 0; i < layerCount; i++) {
            len = tryGetLen(i);
            if (len > 0) {
                return len;
            }
        }
        return 0;
    }

    std::vector<int> ModelRuntime::GetMinOutputResetLengths(
            int batch,
            const std::vector<std::pair<Data*, Data*> > &pastKeyValues,
            const std::vector<GenerationConfig> &generationConfigs) const {
        std::vector<int> resetLengths(batch, 0);
        for (int b = 0; b < batch; b++) {
            const GenerationConfig &config = generationConfigs[b];
            if (config.output_token_least <= 0) {
                continue;
            }
            int cacheLen = GetTokenGrowingCacheLen(
                this, pastKeyValues, b, batch);
            resetLengths[b] = config.output_token_least - cacheLen +
                config.input_token_length;
        }
        return resetLengths;
    }

    // A thinking span excludes model EOS and tool delimiters. User stops only
    // enter the mask while the independently configured minimum length applies.
    static void MaskOutputTokens(const ModelRuntime &model, Data &logits, int batch,
                                 const GenerationConfig *configs, const int *minimum, bool shared) {
        if (batch <= 0 || logits.dims.empty()) return;
        const int vocab = logits.dims.back();
        auto active = [&](int i) { return configs[i].thinking || minimum[i] > 0; };
        const int count = shared ? 1 : batch;
        int first = 0;
        while (first < count && !active(first)) ++first;
        if (first == count) return;
        ToDataType(logits, DataType::FLOAT32);

        auto collect = [&](int i, std::vector<int> &ids) {
            const auto &cfg = configs[i];
            auto add = [&](int id) {
                if (id >= 0 && id < vocab) ids.push_back(id);
            };
            if (cfg.thinking) {
                for (int id : cfg.thinking->blocked) add(id);
            }
            if (minimum[i] > 0) {
                add(model.eos_token_id);
                for (int id : model.eos_token_ids) add(id);
                for (int id : cfg.stop_token_ids) add(id);
            }
        };
        std::vector<int> ids;
        collect(first, ids);
        bool uniform = first == 0;
        for (int i = 1; uniform && i < count; ++i) {
            uniform = configs[i].thinking == configs[0].thinking &&
                      (minimum[i] > 0) == (minimum[0] > 0) &&
                      (minimum[i] <= 0 || configs[i].stop_token_ids == configs[0].stop_token_ids);
        }
        if (logits.dataDevice == DataDevice::CUDA) {
            if (uniform) {
                Q4ResetLogitsOfEOSAll(batch, &logits, ids);
            } else {
                std::vector<int> counts(batch);
                counts[first] = int(ids.size());
                for (int i = first + 1; i < batch; ++i) {
                    const size_t start = ids.size();
                    collect(i, ids);
                    counts[i] = int(ids.size() - start);
                }
                // CUDA uses the first array only to test whether a row is active.
                if (!ids.empty()) Q4ResetLogitsOfEOS(batch, &logits, counts, counts, ids);
            }
            return;
        }
        for (int b = first; b < batch; ++b) {
            if (!uniform && b > first) {
                ids.clear();
                collect(b, ids);
            }
            auto *row = reinterpret_cast<float *>(logits.cpuData) + logits.Count(0) / batch * b;
            for (int id : ids) row[id] = -1.0e30f;
        }
    }

    void ModelRuntime::ResetLogitsOfEOS(int batch, Data *logits, std::vector<std::pair<Data, Data>> &pastKeyValues,
                                   const GenerationConfig &config) {
        if (!config.thinking && config.output_token_least <= 0) return;
        const int remaining = config.output_token_least > 0
            ? config.output_token_least - GetTokenGrowingCacheLen(this, pastKeyValues) + config.input_token_length : 0;
        MaskOutputTokens(*this, *logits, batch, &config, &remaining, true);
    }

    void ModelRuntime::ResetLogitsOfEOS(int batch, Data *logits, std::vector<std::pair<Data*, Data*>> &pastKeyValues,
                                   const std::vector<GenerationConfig> &generationConfigs) {
        const auto remaining = GetMinOutputResetLengths(batch, pastKeyValues, generationConfigs);
        MaskOutputTokens(*this, *logits, batch, generationConfigs.data(), remaining.data(), false);
    }

    void ModelRuntime::AutoWarmup() {
        if (GetBackendOptions().skipWarmup) {
            if (contextPlan.requestedLength > 0) {
                throw std::runtime_error("Explicit context length requires warmup to validate KV capacity.");
            }
            return;
        }
        struct AutoWarmupFinishGuard {
            ModelRuntime *model;
            int uncaughtExceptions;
            AutoWarmupFinishGuard(ModelRuntime *model)
                : model(model), uncaughtExceptions(std::uncaught_exceptions()) {}
            ~AutoWarmupFinishGuard() noexcept(false) {
                const bool unwinding =
                    std::uncaught_exceptions() != uncaughtExceptions;
                auto finishCudaWarmup = []() {
                    // warmup 结束后切回异步集合通信：此时内存池已热，稳态前向基本不再触发真实 cudaMalloc，
                    // 异步发射安全且能恢复通信/计算重叠的吞吐。warmup 及之前(权重加载)保持同步以防死锁。
                    Q4CudaSetNcclForceSync(false);
                };
                try {
                    model->OnAutoWarmupFinished();
                } catch (const std::exception &error) {
                    finishCudaWarmup();
                    if (!unwinding) {
                        throw;
                    }
                    fprintf(stderr,
                            "[fastq4] AutoWarmup cleanup failed while handling another exception: %s\n",
                            error.what());
                    fflush(stderr);
                    return;
                } catch (...) {
                    finishCudaWarmup();
                    if (!unwinding) {
                        throw;
                    }
                    fprintf(stderr,
                            "[fastq4] AutoWarmup cleanup failed with an unknown error while handling another exception.\n");
                    fflush(stderr);
                    return;
                }
                finishCudaWarmup();
                if (!unwinding) {
                    model->ValidateContextCapacity();
                    auto pools = ExpertPagePools(*model);
                    if (!pools.empty()) {
                        Q4CudaShareMoePages(model->weight, pools);
                        model->OnExpertPagesShared();
                    }
                }
            }
        } autoWarmupFinishGuard(this);
        struct AutoWarmupRunningGuard {
            ModelRuntime *model;
            AutoWarmupRunningGuard(ModelRuntime *model) : model(model) {
                model->autoWarmupRunning.store(true);
            }
            ~AutoWarmupRunningGuard() {
                model->autoWarmupRunning.store(false);
            }
        } autoWarmupRunningGuard(this);
        WarmupNumaMoeWeights();
        WarmUp();
        WarmupNumaMoeWeights();
    }
}
