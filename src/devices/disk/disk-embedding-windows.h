#pragma once
#include <windows.h>
#include <io.h>
#include <array>
#include <cstdint>
#include <unordered_map>

namespace q4core {
// One bounded queue per issuing worker. Checkpoint files may also be mapped
// or cached by the loader. Keep the reads buffered to avoid NTFS serializing
// direct I/O against those mappings.
class WinEmbeddingReads {
public:
    static constexpr size_t depth = 32;
    WinEmbeddingReads() = default;
    WinEmbeddingReads(const WinEmbeddingReads &) = delete;
    WinEmbeddingReads &operator=(const WinEmbeddingReads &) = delete;

    ~WinEmbeddingReads() {
        for (auto &s : slots) {
            if (s.file) Wait(s);
            if (s.op.hEvent) CloseHandle(s.op.hEvent);
        }
        for (const auto &p : handles)
            if (p.second != INVALID_HANDLE_VALUE) CloseHandle(p.second);
    }

    bool Open(int fd) {
        if (fd < 0) return false;
        const auto entry = handles.emplace(fd, INVALID_HANDLE_VALUE);
        if (!entry.second) return entry.first->second != INVALID_HANDLE_VALUE;
        auto &file = entry.first->second;
        file = ReOpenFile(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS);
        if (file == INVALID_HANDLE_VALUE) return false;
        if (handles.size() == 1) {
            for (auto &s : slots) {
                s.op.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!s.op.hEvent) return false;
            }
        }
        return true;
    }

    // Each destination is a unique row of a batch held until all its reads finish.
    void Issue(size_t i, int fd, uint64_t offset, uint8_t *dst, size_t bytes) {
        auto &s = slots[i];
        const auto file = handles.at(fd);
        const auto event = s.op.hEvent;
        s.op = {};
        s.op.hEvent = event;
        s.op.Offset = DWORD(offset);
        s.op.OffsetHigh = DWORD(offset >> 32);
        s.bytes = DWORD(bytes);
        if (ReadFile(file, dst, s.bytes, nullptr, &s.op) || GetLastError() == ERROR_IO_PENDING)
            s.file = file;
    }

    bool Collect(size_t i) { return slots[i].file && Wait(slots[i]); }

private:
    struct Slot {
        OVERLAPPED op{};
        HANDLE file = nullptr;
        DWORD bytes = 0;
    };
    static bool Wait(Slot &s) {
        DWORD bytes = 0;
        const BOOL ok = GetOverlappedResult(s.file, &s.op, &bytes, TRUE);
        s.file = nullptr;
        return ok && bytes == s.bytes;
    }
    std::array<Slot, depth> slots;
    std::unordered_map<int, HANDLE> handles;
};
}
