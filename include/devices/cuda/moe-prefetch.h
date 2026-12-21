#pragma once
namespace q4core { class Data; }
// Per-device bounded lookahead of previously streamed, registered GGUF experts.
bool Q4CudaPrefetchMoeGGUFHost(q4core::Data **weights, int expertCount);
// Order a host-input readback after outstanding expert uploads.
void Q4CudaWaitMoeGGUFHostPrefetch(void *stream);
void Q4CudaClearMoeGGUFHostPrefetch();
