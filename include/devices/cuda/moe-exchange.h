#pragma once

#include "core/tensor.h"

namespace q4core {
// The loader and the cache must agree on whether exchange is active.
int MoeExchangeLimit();
// Optional load-time handoff. Stage only final, independently owned matrices
// from a serialized loader callback. Their Data objects must remain stable.
struct MoeExchangeLoad;
std::shared_ptr<MoeExchangeLoad> BeginMoeExchangeLoad(const std::vector<std::string> &placements,
                                                    int device, int experts, int topk);
bool StageMoeExchangeWeight(MoeExchangeLoad &load, int layer, int expert, bool down, Data &weight);
void CancelMoeExchangeLoad(MoeExchangeLoad &load);
// A single CUDA stream owns the cache, including its prefill passes. Opt-in
// is explicit: while mounted, no other backend may read the original payload.
// Failed preparation leaves every input tensor intact. ReleaseMoeCache restores
// the original weights. Discard is for model destruction only.
bool PrepareMoeExchange(const std::vector<std::vector<Data *>> &tables,
                        const std::vector<std::string> &placements, int device, int topk,
                        MoeExchangeLoad *load = nullptr);
bool IsMoeExchangeWeight(const Data *weight);
// An expert-parallel rank owns its cache and consumes only its local routes.
// When resuming after a grouped prefix, output already contains those rows.
bool RunCachedMoeRows(const Data &input, const Data &ids, const Data &scores, Data &output,
                      Data **weights, int count, int first = 0);
void DiscardMoeExchange(const std::vector<std::vector<Data *>> &tables);
// Request a high-precision tail in the same pass on a warmed, single-owner exchange.
class MoeExchangeTailScope {
    int *rows = nullptr;
public:
    MoeExchangeTailScope() = default;
    MoeExchangeTailScope(const MoeExchangeTailScope &) = delete;
    MoeExchangeTailScope &operator=(const MoeExchangeTailScope &) = delete;
    bool Enable(Data *const *weights, int count, int tail);
    ~MoeExchangeTailScope() { if (rows) *rows = 0; }
};
// Eager decode and prefill use the same residency maps as captured decode.
bool RunMoeExchange(const Data &input, const Data &ids, const Data &scores, Data &output,
                    Data **weights, int count);
}
