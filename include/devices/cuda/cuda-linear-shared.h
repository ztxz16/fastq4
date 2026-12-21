#pragma once
namespace q4core { class Data; }

// Bias-free projections of the same resident, contiguous input. Outputs are
// preallocated and may have different widths and floating-point storage types.
// Each backend chooses grouped kernels or shared activation preparation.
// Unsupported layouts return false before writes; ordinary Linear is the fallback.
bool Q4CudaLinearShared(const q4core::Data &input, q4core::Data *const *weights,
                            q4core::Data *const *outputs, int count);
