#pragma once
#include <cstdint>
#include <string>

namespace fastq4 {
struct Placement {
    bool automatic = false;
    bool nvfp4 = false;
    bool hybrid = false;
    bool onDeviceTable = false;
    int tokens = 0;
    int batch = 1;
    int chunk = 0;
    int patches = 0;
    uint64_t ceiling = 0;
    uint64_t experts = 0, fixed = 0, table = 0;
    void observe(const std::string &name, uint64_t bytes, bool packed = false);
    void apply();
};
}
