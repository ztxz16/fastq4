#pragma once
#include <fastllm_runtime/adaptive_draft.h>

namespace q4core {
class AdaptiveDraftWindow : public flrt::draft::AdaptiveDraftWindow<> {
public:
    void Reset(int limit, int batch = 1) {
        // A cold MTP continuation may pay for several graph captures.
        flrt::draft::WindowPolicy policy;
        policy.probeColdWidth = true;
        flrt::draft::AdaptiveDraftWindow<>::Reset(limit, batch, policy);
    }
};
} // namespace q4core
