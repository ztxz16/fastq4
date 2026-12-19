#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4 {
struct Plan {
    std::string model, tokenizer, draft, mtp_file, vision, min_p = "0";
    std::string moe = "cuda:0", ngram = "disk", projection = "auto", precision = "auto";
    std::string kv = "fp16", activation = "fp16";
    int threads = 16, chunk = 4096, context = 32768, batch = 1, tp = 1, dp = 1, mtp = 0, block = 0;
    int resident = 0, layers = -1;
    uint64_t experts = 0;
    bool graph = true, prefix = false;
};
struct Sample {
    int limit = 128, top_k = 1;
    float temperature = 1, top_p = 0.95f, repetition = 1;
    bool force = false;
};
class Engine {
public:
    explicit Engine(const Plan &);
    ~Engine();
    void warm();
    int launch(const std::vector<int> &, const Sample &);
    int fetch(int handle, int *tokens, int capacity, int *stats);
    void cancel(int handle);
private:
    struct State;
    std::unique_ptr<State> state;
};
}

