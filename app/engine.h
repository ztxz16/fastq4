#pragma once
#include "image.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fhv1 { struct Sample; }
namespace fastq4 {
struct Plan {
    std::string model, tokenizer, draft, mtp_file, vision, min_p = "0";
    std::string moe = "cuda:0", ngram = "disk", projection = "auto", precision = "auto";
    std::string kv = "fp16", activation = "fp16";
    int threads = 16, chunk = 4096, context = 32768, batch = 1, tp = 1, pp = 1, ep = 1, dp = 1, mtp = 0, block = 0;
    int peer = -1; // Optional GPU backing for cold experts, computation stays on GPU 0.
    int patches = 0, resident = 0, layers = -1;
    uint64_t experts = 0, target = 0;
    std::string tune, policy, profile;
    float gpuRatio = 0.9f;
    uint64_t kvBytes = 0;
    bool requireDSpine2 = false;
    bool strictThinking = true;
    bool strictMemory = true, graph = true, prefix = false, automatic = false;
    // Optional strict prefill shape. Unplanned rows use the resident token graph.
    int prefillRows = 0;
    // A fixed prompt can omit shorter, alternate mapped prefill windows.
    bool fixedPrompt = false;
    // Reuse complete prefill chunks only. Requires pooled single-device text serving.
    bool alignedPrefix = false;
    // Split before each assistant's reasoning. Independent of cache enablement.
    bool turnPrefill = false;
    float draftThreshold() const;
};
struct Sample {
    int limit = 128, top_k = 1;
    float temperature = 1, top_p = 0.95f, repetition = 1;
    bool force = false;
};
class Engine {
public:
    explicit Engine(const Plan &);
    Engine(const Plan &, bool serving);
    ~Engine();
    void warm();
    // Prompt rows completed by multi-row graphs for the last launch.
    // Strict multi-slot prefill may be deferred until fetch.
    fhv1::Sample metrics() const noexcept;
    int replayedPrefillRows() const noexcept;
    // Number of completed multi-request target graphs since strict warmup.
    uint64_t batchReplays() const noexcept;
    // A successful launch consumes the input before returning. Submit
    // concurrent prompts before fetching to allow prefill batching.
    int launch(const std::vector<int> &, const Sample &, const Images & = {});
    int fetch(int handle, int *tokens, int capacity, int *stats);
    void cancel(int handle);
private:
    struct State;
    std::unique_ptr<State> state;
};
}

