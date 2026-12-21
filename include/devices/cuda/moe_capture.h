#pragma once

namespace q4core {
    // A non-capturable fallback invalidates the current graph segment only.
    void Q4CudaMergeMOEClearGraphUnsafeFallbackFlag();
    bool Q4CudaMergeMOEUsedGraphUnsafeFallback();
}
