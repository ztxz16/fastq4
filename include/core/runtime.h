#pragma once

#include "core/tensor.h"
#include <iostream>
#include <chrono>
#include <mutex>
#include <thread>
#include <atomic>
#include <unordered_map>
#include <unordered_set>

namespace q4core {
    class BackendOptions {
    public:
        BackendOptions();

        bool activateNuma = false;
        int numaThreads = -1;
        bool cudaSync = false;
        bool printProfile = false;
        bool skipWarmup = false;
        bool cudaGraph = false;
        bool cudaMemCheck = false;
        bool useFusedTransferAttn = true;
    };

    const BackendOptions &GetBackendOptions();
    void SetCudaGraph(bool v);

    void SetDeviceMap(const std::map <std::string, int> &deviceMap);
    void SetMoeDeviceMap(const std::map <std::string, int> &moeDeviceMap);
    void SetLayeredMoeDeviceMap(const std::map <std::string, int> &moeDeviceMap);
    void SetMoeDeviceLayers(int layers);
    void SetNgramDevice(const std::string &device);

    std::map <std::string, int> GetDeviceMap();
    std::map <std::string, int> GetMoeDeviceMap();
    std::map <std::string, int> GetLayeredMoeDeviceMap();
    int GetMoeDeviceLayers();
    std::string GetNgramDevice();
    std::string SelectDeviceFromMap(const std::map <std::string, int> &deviceMap, int current, int total);

    Data *GetEmptyData();
    void PrintInstructionInfo();
    void SetThreads(int t);
    void SetLowMemMode(bool m);
    void SetKVCacheInCPU(bool kvCacheInCPU);
    void SetCudaSharedExpert(bool v);
    bool GetCudaSharedExpert();
    void SetHistoryCacheInCPU(bool v);
    bool GetLowMemMode();
    void SetCudaEmbedding(bool v);
    bool GetCudaEmbedding();
    bool GetCudaEmbeddingRequested();
    void SetCudaSlabMB(int mb);
    int GetCudaSlabMB();
    void SetMoeCudaCacheBytes(uint64_t bytes);
    uint64_t GetMoeCudaCacheBytes();
    void SetMoeCpuCacheBytes(uint64_t bytes);
    uint64_t GetMoeCpuCacheBytes();
    int GetThreads();
    bool GetKVCacheInCPU();
    bool GetHistoryCacheInCPU();
    void EnableAMX(bool enable);
    bool GetEnableAMX();
    void SetMaxTokens(int maxTokens);
    int GetMaxTokens();
    void SetPageLen(int pageLen);
    int GetPageLen();
    void SetGpuMemRatio(float ratio);
    float GetGpuMemRatio();
    AliveThreadPool *GetAlivePool();

    class Executor;
    Executor *GetExecutor();

    void SetCurrentThreadExecutor(Executor *executor);

    bool HasDeviceType(const std::string &deviceType);

    void ClearProfiler();

    void PrintProfiler();

    void ApplyDeviceMap(const std::map <std::string, int> &deviceMap, int current, int total); // 执行到了current, 一共total，使用deviceMap切换设备
}
