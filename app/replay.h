#pragma once
#include "engine.h"
#include <fastllm_runtime/hub/fastllm_hub_v1.h>

namespace q4core { class Qwen4ExpModel; }
namespace fastq4 {
// The owner, CUDA stream and all bound addresses live for the engine lifetime.
enum class PrefillPlan { Fixed, Bounded, Serving };
struct Replay {
    virtual ~Replay() = default;
    int replayedPrefillRows = 0;
    uint64_t batchReplays = 0;
    virtual void metrics(fhv1::Sample &) const noexcept = 0;
    virtual int launch(const std::vector<int> &, const Sample &) = 0;
    virtual void cancel(int handle) = 0;
    virtual int fetch(int handle, int *, int capacity, int *) = 0;
};
std::unique_ptr<Replay> prepareReplay(q4core::Qwen4ExpModel &, int rows, int chunk, int slots, bool prefix,
                                      int drafts, float threshold, PrefillPlan plan, uint64_t keepFree);
}
