#pragma once

namespace q4core {
bool CudaCutlassFp8Allowed(int rows);
bool CudaCutlassFp8Allowed(int rows, int defaultMinBatch);
}
