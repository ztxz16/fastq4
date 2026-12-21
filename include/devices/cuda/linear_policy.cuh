#pragma once

namespace q4core {
extern "C" {
// Request the single-row reduction order below this thread-local threshold
// for paths that support it (notably the FP32 expert router). BF16-to-BF16
// batches of eight or more rows may use FP32-accumulating cuBLAS and must be
// compared with a numerical tolerance, not bitwise equality.
int Q4CudaGetLinearExactBatchThreshold();
void Q4CudaSetLinearExactBatchThreshold(int threshold);
}
}
