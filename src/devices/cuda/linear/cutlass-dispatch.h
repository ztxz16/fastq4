#pragma once

namespace fastllm {
bool CudaCutlassFp8Allowed(int rows);
bool CudaCutlassFp8Allowed(int rows, int defaultMinBatch);
}
