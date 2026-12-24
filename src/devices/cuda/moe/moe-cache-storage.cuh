#pragma once
#include "../../../../app/memory.h"
#include <fastllm_runtime/memory/mapping.cuh>

namespace q4core::cuda {
struct MappingGuard {
    static void check(const char *name, size_t bytes) {
        if (::fastq4::memory::sealed()) ::fastq4::memory::denied(name, bytes);
    }
};
using MoeCacheStorage = flrt::memory::MoeCacheStorage<MappingGuard>;
} // namespace q4core::cuda
