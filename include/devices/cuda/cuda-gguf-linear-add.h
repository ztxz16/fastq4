#pragma once

namespace q4core {
class Data;
}

// In-place FP16 residual epilogue for 1..8 input rows. A false result leaves
// output untouched, so the existing Linear + AddTo fallback remains valid.
// Supported weights: IQ3_S, IQ3_XXS, IQ4_XS, Q4_K, Q2_K, IQ2_S and IQ2_XS.
bool Q4CudaGGUFLinearAdd(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias,
                              q4core::Data &output);

// Internal extended-MMVQ entry; uses the same activation quantization and
// reduction as the ordinary FP16 MMVQ path.
bool Q4CudaHalfMatMulGGUFMMVQAddTo(const void *input, const void *weight, void *output, int weightType,
                                        int rows, int columns, int outputRows, void *stream);
