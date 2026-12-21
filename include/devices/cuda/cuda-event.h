#ifndef FASTQ4_CUDA_EVENT_H
#define FASTQ4_CUDA_EVENT_H

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

// Publish current-thread work through an explicit source-device stream before
// other devices wait on event. All three objects belong to the source device;
// callers serialize submissions and retain them until consumers finish.
void Q4CudaEventRecordForPeer(void *event, void *sourceEvent, void *relayStream);

// One pool per device. Its owner selects that device before reserving or
// recording. A shared handle protects one generation of a completion event.
class Q4CudaRetirementEvents {
    std::mutex mutex;
    std::vector<std::shared_ptr<void>> events;
  public:
    void Reserve(std::size_t count);
    std::shared_ptr<void> Record(void *stream, void *lastUse);
};

#endif
