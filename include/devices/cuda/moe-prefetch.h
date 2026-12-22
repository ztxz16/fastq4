#pragma once
#include <cstddef>
namespace q4core { class Data; }
// Per-device bounded lookahead of previously streamed, registered GGUF experts.
bool Q4CudaPrefetchMoeGGUFHost(q4core::Data **weights, int expertCount);
// Order a host-input readback after outstanding expert uploads.
void Q4CudaWaitMoeGGUFHostPrefetch(void *stream);
// Reserve lookahead only in a freshly borrowed, already fenced workspace.
bool Q4CudaBeginMoeGGUFPrefetchLoan(std::size_t bytes);
void Q4CudaReleaseMoeGGUFPrefetchLoan(int device);
void Q4CudaClearMoeGGUFHostPrefetch();

// FP32 staging buffer followed by one unique destination index per row.
void Q4CudaMoePackHostRows(void *buffer, const void *source, int rows, int width, void *stream);
void Q4CudaMoeAddHostRows(void *dst, const void *buffer, int rows, int width);
