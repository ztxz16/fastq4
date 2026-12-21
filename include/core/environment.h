#pragma once
#include <cstdlib>
#include <cstring>

namespace q4core {
// The public CLI is unchanged. Keep old backend tuning keys readable without
// rewriting the process environment or allocating in a sealed request.
inline const char *Environment(const char *key) noexcept {
    if (const char *value = std::getenv(key)) return value;
    constexpr char prefix[] = "FASTQ4_";
    if (std::strncmp(key, prefix, sizeof(prefix) - 1)) return nullptr;
    const char *suffix = key + sizeof(prefix) - 1;
    constexpr char legacy[] = "FASTLLM_";
    char name[128];
    const size_t bytes = std::strlen(suffix) + 1;
    if (bytes > sizeof(name) - (sizeof(legacy) - 1)) return nullptr;
    std::memcpy(name, legacy, sizeof(legacy) - 1);
    std::memcpy(name + sizeof(legacy) - 1, suffix, bytes);
    return std::getenv(name);
}
} // namespace q4core
