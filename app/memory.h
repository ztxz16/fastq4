#pragma once
#include <cstddef>

namespace fastq4::memory {
struct Stats {
    size_t capacity;
    size_t used;
    size_t peak;
    size_t committed;
    size_t borrows;
    size_t denied;
};
// One process, one engine. The seal is irreversible and covers worker threads.
void pin(size_t bytes);
void *stage(size_t bytes);
bool staged(const void *) noexcept;
void unstage(void *ptr) noexcept;
void seal(size_t hostBytes);
void sealStrict();
bool strict() noexcept;
size_t driverRequests() noexcept;
bool driverCaller(const void *) noexcept;
Stats stats() noexcept;
bool sealed() noexcept;
[[noreturn]] void denied(const char *name, size_t bytes) noexcept;
}
