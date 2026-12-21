#pragma once

#include "core/tensor.h"
#include <queue>

namespace q4core {
    struct ThinkingTokens;

    struct GenerationConfig {
        int output_token_limit = -1; // 最多输出多少, <= 0代表无限制
        int output_token_least = 0; // 最低输出的多少
        int input_token_length = 0;
        // Internal scheduler marker: -1 ordinary call, 0 final prompt chunk,
        // positive means more prompt tokens remain. Never a sampling option.
        int prefill_chunk_remaining = -1;
        // Scheduler-owned causal requests never change to arbitrary visibility masks.
        bool causalServingCache = false;
        int last_n = 64; // 末尾last_n个token计入重复惩罚
        float repeat_penalty = 1.0f; // 重复惩罚系数，1.0代表不惩罚
        bool do_sample = false; // false表示贪心解码，保留前端的采样语义
        int top_k = 1; // top_k采样
        float top_p = 1.0; // top_p采样
        float temperature = 1.0; // 温度参数，一般在0.1 ~ 1.0之间，设大这个参数可以带来结果的多样性
        bool output_logits = false; // 是否返回logits
        bool enable_hash_id = false; // 给会话添加hash id
        bool add_special_tokens = true; // prompt添加special tokens（chatglm模型生效）
        std::multiset <int> stop_token_ids;
        std::shared_ptr<const std::vector<uint32_t>> tool_call_token_mask;
        bool AllowsToolToken(int token) const {
            if (token < 0) return false;
            if (tool_call_token_mask && ((size_t)(token / 32) >= tool_call_token_mask->size() ||
                !((*tool_call_token_mask)[token / 32] & (uint32_t(1) << (token % 32))))) return false;
            return tool_call_allowed_token_ids.empty() || std::binary_search(
                tool_call_allowed_token_ids.begin(), tool_call_allowed_token_ids.end(), token);
        }
        bool tool_call_name_constraint_enabled = false;
        std::vector <std::string> tool_call_allowed_names;
        std::vector <std::string> tool_call_invoke_name_prefixes;
        std::string tool_call_name_terminator = "\"";
        bool tool_call_parameter_name_constraint_enabled = false;
        std::map <std::string, std::vector <std::string> > tool_call_allowed_parameter_names;
        std::vector <std::string> tool_call_parameter_name_prefixes;
        std::vector <int> tool_call_allowed_token_ids;
        // Emitted prefix snapshot; speculative branches advance a private copy.
        std::string tool_call_generated_text;
        bool tool_call_content_sampling_enabled = false;
        // Set on the per-step config after Kimi-K3 has drained DSpark's
        // scheduler-ahead queue. DSpark then samples from its batched target
        // verification logits while keeping target and draft caches aligned.
        bool tool_call_content_sampling_active = false;
        int tool_call_content_top_k = 1;
        float tool_call_content_top_p = 1.0f;
        float tool_call_content_temperature = 1.0f;
        // Borrowed from the model while this request is inside a reasoning span.
        const ThinkingTokens *thinking = nullptr;

        // History is consumed only by repetition penalties. Keep every
        // non-unit value: CPU and model-specific samplers use different epsilons.
        bool NeedsTokenHistory() const {
            return repeat_penalty != 1.0f;
        }

        bool IsSimpleGreedy() const {
            if (tool_call_token_mask || !tool_call_allowed_token_ids.empty()) {
                return false;
            }
            if (fabs(repeat_penalty - 1) > 1e-8) {
                return false;
            }
            if (top_k > 1) {
                return false;
            }
            return true;
        }
    };

    void ApplyToolTokenMask(Data &logits, int row, const GenerationConfig &config);
    void ApplyToolTokenMasks(Data &logits, const std::vector<GenerationConfig> &configs);

    struct LastTokensUnit {
        int tot = 0;
        std::multiset <int> tokenSet;
        std::queue <int> tokenQueue;

        LastTokensUnit () {}

        LastTokensUnit (int tot) {
            Init(tot);
        }

        void Init(int tot) {
            this->tot = tot;
            tokenSet.clear();
            while (tokenQueue.size() > 0) {
                tokenQueue.pop();
            }
        }

        void Push(int id) {
            if (tokenQueue.size() == tot && tot > 0) {
                tokenSet.erase(tokenSet.find(tokenQueue.front()));
                tokenQueue.pop();
            }
            tokenQueue.push(id);
            tokenSet.insert(id);
        }
    };

    struct LastTokensManager {
        std::vector <LastTokensUnit> units;

        LastTokensManager () {}

        LastTokensManager (int batch, int lastN) {
            units.resize(batch);
            for (int i = 0; i < batch; i++) {
                units[i].Init(lastN);
            }
        }
    };

    // Candidates are already temperature-scaled and ranked by score, then token ID.
    int LLMSamplingSortedCandidates(const std::vector<std::pair<float, int>> &scores, int topK, float topP);

    int LLMSamplingOnly(Data &logits, int outerOffset, const GenerationConfig &config);

    int LLMSampling(Data &logits, int outerOffset,
                    const GenerationConfig &config, const LastTokensUnit &tokens); // 对logits里[outerOffset * vocabSize, (outerOffset + 1) * vocabSize]做Sampling
}
