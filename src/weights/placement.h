#pragma once
#include "json11.hpp"
#include "models/qwen4_options.h"
#include <cstdint>
#include <string>
#include <vector>

namespace fastq4 {
struct Placement {
    struct Slab { void *owner, *device; uint64_t bytes, used; bool registered = false; };
    std::vector<Slab> backing;
    Placement() = default;
    Placement(const Placement &) = delete;
    Placement &operator=(const Placement &) = delete;
    ~Placement();
    Qwen4Options options;
    std::string draftPath;
    json11::Json draftConfig;
    bool direct = false;
    int peer = -1;
    uint64_t localBudget = 0, mapped = 0;
    // Returns the final CPU write address or nullptr for a CUDA upload.
    void *place(uint64_t bytes, void *&deviceAddress);
    // A strict replay cache is sized after graph and KV allocations.
    bool packedPrefill = false, routeCache = false;
    uint64_t keepFree = 0;
    bool automatic = false;
    bool nvfp4 = false;
    bool hybrid = false, packedExperts = false;
    bool onDeviceTable = false;
    bool allowMappedEmbedding = false;
    int tokens = 0;
    int batch = 1;
    int chunk = 0;
    float gpuRatio = 1.f;
    uint64_t ceiling = 0;
    uint64_t experts = 0, fixed = 0, table = 0;
    void observe(const std::string &name, uint64_t bytes, bool packed = false);
    void apply();
};
}
