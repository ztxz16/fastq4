#pragma once
#include "core/tensor.h"
#include <memory>
#include <string>
#include <vector>

namespace q4core {
struct GenerationConfig;
struct DSpineState {
    using Cache = std::vector<std::pair<Data, Data>>;
    const Cache *cache[2] = {}; // Borrowed only during the synchronized proposal step.
    Data boundary;
    Data indices[5];
};

class DSpine2 {
public:
    static constexpr int Candidates = 16;
    DSpine2(const std::string &path, int device, Data &head, int peer = -1);
    ~DSpine2();
    void bindTarget(Data &embedding, const Data &localHead, const Data *peerHead = nullptr);
    void advance(DSpineState &state, const std::vector<Data> &features, int committed,
                 int anchor, int width, const GenerationConfig &config,
                 std::vector<int> &tokens, std::vector<int> &ids, std::vector<float> &probs);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
