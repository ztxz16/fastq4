#pragma once
#include "gguf.h"

// Checked by the same CUDA layout table that restores host records.
bool Q4CudaCanLoadPackedGGUF(int original, int packed, int columns);

namespace q4core {
// Loader-owned descriptors. The NUMA layer consumes them synchronously and
// publishes ordinary registered matrices, never borrowed checkpoint pointers.
struct GGUFExpertSource {
    Data *weight;
    const ReadGGUFTask *first, *second;
};
void LoadGGUFExperts(const std::vector<GGUFExpertSource> &sources, bool unbound);
}
