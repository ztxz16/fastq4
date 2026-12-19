#pragma once
#include <vector>

namespace fastq4::io {
// Layout of a complete device-resident projection before conversion.
// Two multipliers are used for gate+up. Both are identical for down.
struct Planar {
    unsigned char *base;
    int rows, cols;
    float first, second;
    unsigned char *host = nullptr; // mapped allocation for bulk staging at load time
};
bool packExperts(const std::vector<Planar> &all);
}
