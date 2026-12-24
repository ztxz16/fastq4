#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <string>
#ifdef _WIN32
#include <filesystem>
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fastq4::io {
// A read-only descriptor shared by simultaneous readers. On Windows neither
// the CRT file position nor a shared event can represent concurrent reads.
#ifdef _WIN32
inline int openRead(const std::string &path, int = O_RDONLY) {
    const auto name = std::filesystem::u8path(path);
    HANDLE h = CreateFileW(name.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                          nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        errno = GetLastError() == ERROR_FILE_NOT_FOUND ? ENOENT : EACCES;
        return -1;
    }
    int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_BINARY | _O_RDONLY | _O_NOINHERIT);
    if (fd < 0) CloseHandle(h);
    return fd;
}
inline void closeRead(int fd) {
    _close(fd);
}
inline int64_t fileBytes(int fd) {
    LARGE_INTEGER size;
    return GetFileSizeEx(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), &size) ? size.QuadPart : -1;
}
inline std::ptrdiff_t readAt(int fd, void *data, size_t bytes, int64_t offset) {
    struct Event {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() { if (h) CloseHandle(h); }
    };
    static thread_local Event event;
    if (!event.h || offset < 0) {
        errno = event.h ? EINVAL : ENOMEM;
        return -1;
    }
    const auto file = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    OVERLAPPED op{};
    op.hEvent = event.h;
    op.Offset = DWORD(offset);
    op.OffsetHigh = DWORD(uint64_t(offset) >> 32);
    DWORD got = 0;
    // ReadFile resets hEvent before initiating a request. Wait before reusing
    // this thread's OVERLAPPED state. The caller handles partial reads.
    const DWORD request = DWORD(bytes > 0x40000000 ? 0x40000000 : bytes);
    if (ReadFile(file, data, request, nullptr, &op) || GetLastError() == ERROR_IO_PENDING) {
        if (GetOverlappedResult(file, &op, &got, TRUE)) return got;
    }
    if (GetLastError() == ERROR_HANDLE_EOF) return 0;
    errno = EIO;
    return -1;
}
// Views must start at allocation granularity, which can exceed the page size.
inline size_t mappingAlignment() {
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwAllocationGranularity;
}
inline void *mapReadOnly(int fd, uint64_t offset, size_t bytes) {
    auto section = CreateFileMappingW(reinterpret_cast<HANDLE>(_get_osfhandle(fd)),
                                      nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!section) return nullptr;
    void *view = MapViewOfFile(section, FILE_MAP_READ, DWORD(offset >> 32), DWORD(offset), bytes);
    CloseHandle(section);
    return view;
}
inline void unmap(void *view, size_t) { UnmapViewOfFile(view); }
#else
// The disk cache passes its own flags (including O_DIRECT). The reader
// and replay paths use close-on-exec as they did before the Windows port.
inline int openRead(const std::string &path, int flags = O_RDONLY | O_CLOEXEC) {
    return open(path.c_str(), flags);
}
inline void closeRead(int fd) {
    close(fd);
}
inline int64_t fileBytes(int fd) {
    struct stat st{};
    return fstat(fd, &st) ? -1 : st.st_size;
}
inline std::ptrdiff_t readAt(int fd, void *data, size_t bytes, int64_t offset) {
    return pread(fd, data, bytes, offset);
}
inline size_t mappingAlignment() {
    static const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? size_t(page) : 4096;
}
inline void *mapReadOnly(int fd, uint64_t offset, size_t bytes) {
    void *view = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, off_t(offset));
    return view == MAP_FAILED ? nullptr : view;
}
inline void unmap(void *view, size_t bytes) { munmap(view, bytes); }
#endif
}
