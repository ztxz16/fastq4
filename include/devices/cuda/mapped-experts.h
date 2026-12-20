#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>

namespace fastq4 {
// The engine binds tables only while preparing its serial, strict replay
// graphs. A layer's table addresses never change after graph capture.
class MappedExperts {
public:
    struct Layer;
    explicit MappedExperts(uint64_t keepFree);
    ~MappedExperts();
    MappedExperts(const MappedExperts &) = delete;
    MappedExperts &operator=(const MappedExperts &) = delete;
    static Layer *bind(uint8_t **live, uint8_t **source);
    static uint8_t **prefill(Layer *layer, const int *ids, int rows);
    static void decode(Layer *layer, const int *ids, int rows);
    static bool prepareGate(Layer *layer, const int *ids, int rows);
    static void waitDown();
    static void *workspace(size_t bytes);
    void finish();
    static bool active();
private:
    struct Storage;
    std::unique_ptr<Storage> storage;
};
void shareExpertWorkspace(const void *group);
void resetExpertWorkspace(unsigned window = 32);
void recordExpertWindow(const std::vector<void *> &pins);
void beginExpertPipeline(const void *gate, const void *next);
void endExpertPipeline();
void finishExpertPrompt(MappedExperts::Layer *);
}
