#pragma once

#include <vector>

struct Q4CudaMoePrefillPlan;
struct Q4CudaMoePrefillResidents;

namespace q4core {
class Data;

// CPU and GPU experts use different reduction trees. Avoid timing-based
// placement decisions for greedy decoding and explicit logit requests.
class HybridExpertOrder {
    static inline thread_local bool ordered = false;
    const bool previous = ordered;
public:
    explicit HybridExpertOrder(bool required) { ordered |= required; }
    ~HybridExpertOrder() { ordered = previous; }
    HybridExpertOrder(const HybridExpertOrder &) = delete;
    HybridExpertOrder &operator=(const HybridExpertOrder &) = delete;
    static bool Ordered() { return ordered; }
};

void StartOrderedExperts(const std::vector<std::vector<Data *>> &weights);
void ReuseOrderedExperts(Q4CudaMoePrefillPlan &plan, Q4CudaMoePrefillResidents &resident);
} // namespace q4core
