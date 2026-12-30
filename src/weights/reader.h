#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace fastq4::io {
// Destinations are allocated before any worker starts. No shared file cursor.
struct Slice {
    std::string path;
    uint64_t offset, size;
    void *destination;
    bool device;
    void (*convert)(void *, uint64_t) = nullptr;
};
void read(std::vector<Slice> &slices, int workers, int device);
}
