#pragma once
#include "engine.h"

namespace fastllm { class Qwen4ExpModel; }
namespace fastq4 {
// The owner, CUDA stream and all bound addresses live for the engine lifetime.
struct Replay {
    virtual ~Replay() = default;
    int replayedPrefillRows = 0;
    virtual int launch(const std::vector<int> &, const Sample &) = 0;
    virtual void cancel() = 0;
    virtual int fetch(int *, int *) = 0;
};
std::unique_ptr<Replay> prepareReplay(fastllm::Qwen4ExpModel &, int rows, int chunk);
}
