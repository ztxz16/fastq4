#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace q4core {
// Opt in only for dedicated split workers. Respect process and thread CPU sets.
inline void PinHostMoeWorkers(const std::vector<HANDLE> &workers) {
#if defined(_WIN32_WINNT_WIN10) && _WIN32_WINNT >= _WIN32_WINNT_WIN10
    if (workers.empty() || GetActiveProcessorGroupCount() != 1) return;
    DWORD_PTR allowed = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system)) return;

    // CPU set APIs are optional on older Windows. A hard mask would override
    // an application's selected CPU sets. Defer to its placement in that case.
    const auto kernel = GetModuleHandleW(L"kernel32.dll");
    const auto topology = reinterpret_cast<decltype(&GetSystemCpuSetInformation)>(
        GetProcAddress(kernel, "GetSystemCpuSetInformation"));
    if (!topology) return;
    {
        const auto processSets = reinterpret_cast<decltype(&GetProcessDefaultCpuSets)>(
            GetProcAddress(kernel, "GetProcessDefaultCpuSets"));
        const auto threadSets = reinterpret_cast<decltype(&GetThreadSelectedCpuSets)>(
            GetProcAddress(kernel, "GetThreadSelectedCpuSets"));
        ULONG count = 0;
        if (!processSets || !threadSets || !processSets(GetCurrentProcess(), nullptr, 0, &count) || count) return;
        for (HANDLE worker : workers) {
            GROUP_AFFINITY current{};
            if (!threadSets(worker, nullptr, 0, &count) || count ||
                !GetThreadGroupAffinity(worker, &current) || current.Group != 0) return;
            allowed &= current.Mask;
        }
    }
    ULONG bytes = 0;
    topology(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    if (!bytes) return;
    std::vector<unsigned char> buffer(bytes);
    if (!topology(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()), bytes,
                  &bytes, GetCurrentProcess(), 0)) return;
    std::array<DWORD_PTR, 256> coreMasks{}; // CoreIndex is a byte.
    int fastest = -1, slowest = 256;
    for (ULONG pos = 0; pos < bytes;) {
        auto *entry = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION *>(buffer.data() + pos);
        if (!entry->Size || entry->Size > bytes - pos) return;
        pos += entry->Size;
        if (entry->Type != CpuSetInformation) continue;
        const auto &cpu = entry->CpuSet;
        const int level = cpu.EfficiencyClass;
        slowest = std::min(slowest, level);
        if (level > fastest) {
            fastest = level;
            coreMasks.fill(0);
        }
        if (level != fastest || cpu.Group || cpu.LogicalProcessorIndex >= sizeof(DWORD_PTR) * 8 ||
            (cpu.Allocated && !cpu.AllocatedToTargetProcess)) continue;
        coreMasks[cpu.CoreIndex] |= allowed & (DWORD_PTR(1) << cpu.LogicalProcessorIndex);
    }
    if (fastest == slowest) return;
    std::vector<DWORD> cpus;
    for (auto mask : coreMasks) {
        if (!mask) continue;
        DWORD first = 0;
        while (!(mask & 1)) { mask >>= 1; ++first; }
        cpus.push_back(first);
    }
    if (cpus.size() < workers.size()) return;
    std::sort(cpus.begin(), cpus.end());
    std::vector<DWORD_PTR> previous(workers.size());
    for (size_t i = 0; i < workers.size(); ++i) {
        const DWORD lp = cpus[i * cpus.size() / workers.size()];
        previous[i] = SetThreadAffinityMask(workers[i], DWORD_PTR(1) << lp);
        if (previous[i]) continue;
        const DWORD error = GetLastError();
        std::fprintf(stderr, "[fastq4] Could not pin MoE workers (Windows error %lu).\n", error);
        while (i > 0) {
            --i;
            if (!SetThreadAffinityMask(workers[i], previous[i]))
                std::fprintf(stderr, "[fastq4] Could not restore MoE worker affinity (Windows error %lu).\n",
                             GetLastError());
        }
        return;
    }
    std::fprintf(stderr, "[fastq4] MoE performance cores:");
    for (size_t i = 0; i < workers.size(); ++i)
        std::fprintf(stderr, " %lu", cpus[i * cpus.size() / workers.size()]);
    std::fprintf(stderr, "\n");
#if defined(THREAD_POWER_THROTTLING_EXECUTION_SPEED)
    // Affinity alone can leave a background worker running at efficiency
    // frequencies even on a P-core. Request high QoS only for the dedicated
    // workers after the entire opt-in pin operation succeeded. Older systems
    // may reject the hint. Keep the affinity and normal scheduling priority.
    const auto setInfo = reinterpret_cast<decltype(&SetThreadInformation)>(
        GetProcAddress(kernel, "SetThreadInformation"));
    if (setInfo) {
        THREAD_POWER_THROTTLING_STATE qos{THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                          THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0};
        for (HANDLE worker : workers)
            setInfo(worker, ThreadPowerThrottling, &qos, sizeof(qos));
    }
#endif
#else
    (void) workers;
#endif
}
} // namespace q4core
