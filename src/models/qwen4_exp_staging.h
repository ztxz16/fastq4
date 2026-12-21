#pragma once
#include "../../app/memory.h"
#include "qwen4_exp.h"
#include "cuda_common.cuh"
#include "devices/cuda/tensor_ops.cuh"

namespace q4core {
    struct Qwen4ExpModel::PinnedInputStaging {
        int device = -1;
        Data storage;
        void *host = nullptr;
        void *ready = nullptr;
        void *uploadStream = nullptr;
        void *rawConsumed = nullptr;

        size_t hostBytes = 0;
        std::vector<const Data*> pleShards;
        const Data *pleScale = nullptr;

        static PinnedInputStaging &ForDevice(std::shared_ptr<PinnedInputStaging> &slot, int device) {
            if (!slot || slot->device != device) {
                slot = std::make_shared<PinnedInputStaging>();
                slot->device = device;
            }
            return *slot;
        }

        void ReserveHost(size_t bytes) {
            // This storage can be reused after request migration or rollback,
            // so protect the host buffer explicitly instead of relying on a
            // particular caller's stream synchronization.
            if (ready) Q4CudaEventSynchronize(ready);
            else ready = Q4CudaEventCreate();
            if (hostBytes < bytes) {
                fastq4::memory::unstage(host);
                host = fastq4::memory::stage(bytes);
                hostBytes = bytes;
            }
            Q4Check(host && ready, "Qwen4 input staging allocation failed.");
        }
        void Upload(Data &destination, const void *source, size_t bytes) {
            ReserveHost(bytes);
            std::memcpy(host, source, bytes);
            Submit(destination, bytes);
        }
        void Submit(Data &destination, size_t bytes) {
            Q4Check(Q4CudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                destination.cudaData, host, bytes), "Qwen4 input staging copy failed.");
            Q4CudaEventRecordCurrentThread(ready);
        }
        bool DecodePLE(Data &destination, size_t bytes, float scale, int device, bool overlapUpload) {
            // A cold or growing buffer is acquired on the compute stream. Upload
            // there once. Subsequent transfers can reuse it on the copy stream as
            // soon as the previous lookup kernel has finished reading it.
            const bool reuseRaw = overlapUpload && rawConsumed && this->device == device &&
                                  storage.expansionBytes >= bytes;
            if (overlapUpload && !reuseRaw && rawConsumed) Q4CudaEventSynchronize(rawConsumed);
            this->device = device;
            if (!Qwen4PrepareDecodeGraphWorkspace(storage, INT8, {int(bytes)}, device)) return false;
            if (reuseRaw) {
                if (!uploadStream) uploadStream = Q4CudaStreamCreate();
                Q4CudaStreamWaitEvent(uploadStream, rawConsumed);
                Q4CudaCopyFromPinnedHostToDeviceAsync(storage.cudaData, host, bytes, uploadStream);
                Q4CudaEventRecord(ready, uploadStream);
                Q4CudaCurrentThreadStreamWaitEvent(ready);
            } else {
                Submit(storage, bytes);
            }
            static const FP8E4M3ToFP32Manager decoder;
            float table[256];
            for (int i = 0; i < 256; ++i) table[i] = decoder.dict[i] * scale;
            Q4Check(Q4CudaDecodeFp8Lookup(static_cast<uint8_t*>(storage.cudaData),
                static_cast<float*>(destination.cudaData), int(bytes), table), "Qwen PLE lookup failed");
            if (overlapUpload) {
                if (!rawConsumed) rawConsumed = Q4CudaEventCreate();
                Q4CudaEventRecordCurrentThread(rawConsumed);
            }
            return true;
        }

        ~PinnedInputStaging() {
            const int previousDevice = Q4CudaGetDevice();
            if (device >= 0) Q4CudaSetDevice(device);
            if (rawConsumed) {
                Q4CudaEventSynchronize(rawConsumed);
                Q4CudaEventDestroy(rawConsumed);
            }
            if (uploadStream) Q4CudaStreamDestroy(uploadStream);
            if (ready) {
                Q4CudaEventSynchronize(ready);
                Q4CudaEventDestroy(ready);
            }
            fastq4::memory::unstage(host);
            storage.FreeSpace();
            if (previousDevice >= 0) Q4CudaSetDevice(previousDevice);
        }
    };
} // namespace q4core
