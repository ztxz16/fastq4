#pragma once

#include "core/tensor.h"
#include <vector>

namespace q4_gguf_moe {

// Resident and streamed experts use the same caller-owned CUDA scratch policy.
inline void AllocateTensor(q4core::Data &data, q4core::DataType type,
                           const std::vector<int> &shape, int device) {
    if (data.dataType != type || (!data.cudaData && data.expansionSize)) data.FreeSpace();
    data.dataType = type;
    data.UpdateUnitSize();
    data.ToDevice(q4core::CUDA, {device}, false);
    data.Resize(shape);
    data.Allocate(false);
}

inline bool IsActivationType(q4core::DataType type) {
    return type == q4core::FLOAT32 || type == q4core::FLOAT16 || type == q4core::BFLOAT16;
}

} // namespace q4_gguf_moe
