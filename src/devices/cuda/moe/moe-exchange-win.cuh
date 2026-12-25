#pragma once
#include <windows.h>

namespace q4core {
// A WDDM device allocation consumes system commit as well as VRAM. When there
// is little commit left for the backbone, back the writable CPU homes with a
// private temporary file. Exchange still registers and pins these very pages.
struct ExchangeHostStore {
    uint8_t *base = nullptr;
    size_t used = 0, capacity = 0, pinLimit = 0;
    std::unordered_map<Data *, uint8_t *> parts;

    ~ExchangeHostStore() { if (base) UnmapViewOfFile(base); }

    static std::shared_ptr<ExchangeHostStore> Create(size_t count, size_t record) {
        if (!count || !record || count > SIZE_MAX / record) return {};
        const size_t bytes = count * record;
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof(m);
        // Both physical availability and commit must cover anonymous homes,
        // the remaining backbone and the runtime. WDDM can exhaust either.
        constexpr size_t reserve = 8ull << 30;
        if (bytes < (1ull << 30) || !GlobalMemoryStatusEx(&m) ||
            std::min(m.ullAvailPageFile, m.ullAvailPhys) > bytes + reserve) return {};
        wchar_t dir[MAX_PATH];
        const auto len = GetTempPathW(MAX_PATH, dir);
        ULARGE_INTEGER freeBytes{};
        if (!len || len >= MAX_PATH || !GetDiskFreeSpaceExW(dir, &freeBytes, nullptr, nullptr) ||
            freeBytes.QuadPart < bytes + (8ull << 30)) return {};
        auto store = std::make_shared<ExchangeHostStore>();
        static std::atomic<unsigned> serial{0};
        const auto name = std::wstring(dir) + L"fastq4-exchange-" +
            std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(serial++) + L".tmp";
        HANDLE file = CreateFileW(name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                 FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (file == INVALID_HANDLE_VALUE) return {};
        HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READWRITE, DWORD(bytes >> 32),
                                        DWORD(bytes), nullptr);
        CloseHandle(file);
        if (!map) return {};
        store->base = static_cast<uint8_t *>(MapViewOfFile(map, FILE_MAP_WRITE, 0, 0, bytes));
        CloseHandle(map);
        if (!store->base) return {};
        store->capacity = bytes;
        store->pinLimit = m.ullAvailPhys > reserve ? m.ullAvailPhys - reserve : 0;
        std::fprintf(stderr, "[fastq4] Exchange host backing: %.2f MiB, temporary mapping.\n",
                     double(bytes) / (1u << 20));
        return store;
    }

    bool Stage(Data &w, size_t bytes) {
        if (bytes > capacity - used || !parts.emplace(&w, base + used).second) return false;
        std::memcpy(base + used, w.cpuData, bytes);
        used += bytes;
        delete[] w.cpuData;
        w.cpuData = nullptr;
        return true;
    }

    // Data never owns a view. Expose it only while the cache validates,
    // registers and publishes these complete matrices.
    struct Bind {
        ExchangeHostStore *store;
        explicit Bind(ExchangeHostStore *s) : store(s) {
            if (store) for (auto &p : store->parts) p.first->cpuData = p.second;
        }
        ~Bind() {
            if (store) for (auto &p : store->parts) p.first->cpuData = nullptr;
        }
    };
    void Restore() {
        for (auto &p : parts) {
            auto &w = *p.first;
            if (w.cpuData) continue;
            w.cpuData = new uint8_t[w.expansionBytes];
            std::memcpy(w.cpuData, p.second, w.GetBytes());
        }
    }
};
}
