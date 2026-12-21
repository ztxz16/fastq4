#pragma once
#include "qwen4_exp.h"
#include "models/qwen4_paged_cache.h"
#include "cuda_common.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/cuda-device-scope.h"

namespace q4core {
    struct Qwen4CudaCopyBatch {
        std::vector<void *> destinations;
        std::vector<const void *> sources;
        std::vector<size_t> sizes;

        void Add(Data &destination, const Data &source) {
            destinations.push_back(destination.cudaData);
            sources.push_back(source.cudaData);
            sizes.push_back(source.GetBytes());
        }

        bool Copy(void *stream = nullptr) const {
            if (stream) return Q4CudaBatchCopyFromDeviceToDeviceAsync(
                destinations.data(), sources.data(), sizes.data(),
                (int)destinations.size(), stream);
            return Q4CudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                destinations.data(), sources.data(), sizes.data(),
                (int)destinations.size());
        }
    };

    struct Qwen4RuntimeTensorCopies {
        std::map<int, Qwen4CudaCopyBatch> devices;
        bool AddLinear(Data &destination, const Data &source) {
            if (destination.dataDevice != DataDevice::CUDA ||
                source.dataDevice != DataDevice::CUDA ||
                destination.cudaData == nullptr || source.cudaData == nullptr ||
                destination.dataType != source.dataType ||
                destination.dims != source.dims ||
                destination.GetBytes() != source.GetBytes() ||
                destination.dataDeviceIds != source.dataDeviceIds) return false;
            const int device = source.dataDeviceIds.empty()
                ? Q4CudaGetDevice() : source.dataDeviceIds[0];
            devices[device].Add(destination, source);
            return true;
        }
        bool AddRange(Data &destination, size_t destinationOffset,
                      const Data &source, size_t sourceOffset, size_t bytes) {
            if (source.dataDevice != CUDA || destination.dataDevice != CUDA ||
                !source.cudaData || !destination.cudaData || source.multiDeviceData ||
                destination.multiDeviceData || source.dataDeviceIds.size() != 1 ||
                destination.dataDeviceIds != source.dataDeviceIds ||
                sourceOffset > source.GetBytes() || bytes > source.GetBytes() - sourceOffset ||
                destinationOffset > destination.GetBytes() || bytes > destination.GetBytes() - destinationOffset)
                return false;
            auto &copy = devices[source.dataDeviceIds.front()];
            copy.destinations.push_back(static_cast<uint8_t *>(destination.cudaData) + destinationOffset);
            copy.sources.push_back(static_cast<const uint8_t *>(source.cudaData) + sourceOffset);
            copy.sizes.push_back(bytes);
            return true;
        }
        bool Add(Data &destination, const Data &source) {
            // Checkpoint histories are plain, compact tensors. The first
            // copy and any layout/device change keep Data::CopyFrom's
            // allocation and metadata path; reuse batches only stable
            // storage, including logically resized QSA tails.
            if (source.dataDevice != DataDevice::CUDA ||
                destination.dataDevice != DataDevice::CUDA ||
                source.cudaData == nullptr || destination.cudaData == nullptr ||
                source.dataType != DataType::FLOAT32 ||
                destination.dataType != source.dataType ||
                source.dataDeviceIds.size() != 1 ||
                destination.dataDeviceIds != source.dataDeviceIds ||
                destination.dims != source.dims ||
                destination.strides != source.strides ||
                destination.expansionDims != source.expansionDims ||
                source.strides.size() != source.dims.size() ||
                source.name != destination.name ||
                source.isKVCache || destination.isKVCache ||
                source.isLinearAttention || destination.isLinearAttention ||
                source.tpLayout != TP_LAYOUT_NONE || destination.tpLayout != TP_LAYOUT_NONE ||
                source.multiDeviceData || destination.multiDeviceData) {
                return false;
            }
            uint64_t stride = 1;
            for (int i = (int)source.dims.size() - 1; i >= 0; --i) {
                if (source.strides[i] != stride) return false;
                stride *= source.dims[i];
            }
            if (source.GetBytes() != stride * sizeof(float) ||
                destination.GetBytes() != source.GetBytes()) return false;
            const int device = source.dataDeviceIds[0];
            // CopyFrom resolves the allocation's device independently of
            // tensor metadata. A device-copy kernel cannot use its peer
            // fallback, so preserve that path when metadata is stale.
            if (GetPointerDeviceId(source.cudaData) != device ||
                GetPointerDeviceId(destination.cudaData) != device) return false;
            devices[device].Add(destination, source);
            return true;
        }
        void Copy(bool synchronize = true) const {
            for (const auto &device : devices) {
                Qwen4CudaDeviceGuard guard({device.first});
                Q4Check(device.second.Copy(),
                    "Qwen4-Exp failed to batch runtime checkpoint copies.");
            }
            if (synchronize) {
                for (const auto &device : devices) {
                    Qwen4CudaDeviceGuard guard({device.first});
                    Q4CudaSyncCurrentThreadStream();
                }
            }
        }
    };

    struct Qwen4TargetCommitPlan {
        struct Group {
            std::vector<Q4CudaQwen4LinearCommitItem> items;
            std::vector<Q4CudaQwen4LinearUpdate> updates;
            std::vector<int> layers;
        };
        std::map<int, Group> groups;
        bool ready = false;
        int submittedPrefix = 0;
        const void *checkpoint = nullptr;
        int rows = 0;

        bool Matches(const void *source, int prefix) const {
            return ready && checkpoint == source && prefix > 0 && prefix <= rows;
        }

        // Only a local, non-deferred update can run ahead of rollback.
        void SubmitLocalPrefix(const void *source, int prefix) {
            if (!Matches(source, prefix) || groups.size() != 1) return;
            const auto &entry = *groups.begin();
            if (entry.second.updates.empty() || entry.first != Q4CudaGetDevice()) return;
            Q4CudaQwen4LaunchLinearUpdates(entry.second.updates, prefix, nullptr, 0);
            submittedPrefix = prefix;
        }
    };

    struct Qwen4RuntimeTensorTransfer {
        struct Device {
            int id = Q4CudaGetDevice();
            void *stream = Q4CudaStreamCreate();
            void *ready = Q4CudaEventCreate();
            void *verifyReady = Q4CudaEventCreate();
            void *done = Q4CudaEventCreate();
            bool pending = false;
            bool verifyReadyValid = false;
            bool linearUpdatesLaunched = false;
            std::vector<Q4CudaQwen4LinearUpdate> linearUpdates;
            int committedInputs = 0;
            int linearUpdateMode = 0;

            void RecordLaunchedUpdates() {
                if (linearUpdatesLaunched) {
                    Q4CudaEventRecord(done, stream);
                    linearUpdatesLaunched = false;
                    pending = true;
                }
            }
            void Synchronize() {
                if (!pending && !linearUpdatesLaunched) return;
                Qwen4CudaDeviceGuard guard({id});
                RecordLaunchedUpdates();
                Q4CudaEventSynchronize(done);
                pending = false;
            }
            ~Device() {
                Qwen4CudaDeviceGuard guard({id});
                RecordLaunchedUpdates();
                Q4CudaEventSynchronize(done);
                pending = false;
                Q4CudaEventDestroy(ready);
                Q4CudaEventDestroy(verifyReady);
                Q4CudaEventDestroy(done);
                Q4CudaStreamDestroy(stream);
            }
        };
        std::map<int, std::unique_ptr<Device>> devices;

        void Synchronize() {
            for (auto &item : devices) item.second->Synchronize();
        }
        void WaitOnCurrentStream() {
            for (auto &item : devices) {
                auto &d = *item.second;
                if (!d.pending && !d.linearUpdatesLaunched) continue;
                Qwen4CudaDeviceGuard guard({d.id});
                d.RecordLaunchedUpdates();
                Q4CudaCurrentThreadStreamWaitEvent(d.done);
                d.pending = false;
            }
        }
        void MarkVerifyReady(int device) {
            Qwen4CudaDeviceGuard guard({device});
            auto &entry = devices[device];
            if (!entry) entry.reset(new Device());
            Q4CudaEventRecordCurrentThread(entry->verifyReady);
            entry->verifyReadyValid = true;
        }
        void AddStreamWaitEvent(int device, void *event) {
            if (!event) return;
            Qwen4CudaDeviceGuard guard({device});
            auto &entry = devices[device];
            if (!entry) entry.reset(new Device());
            Q4CudaStreamWaitEvent(entry->stream, event);
        }
        void QueueLinearUpdates(int device, std::vector<Q4CudaQwen4LinearUpdate> updates, int inputs, int mode = 0) {
            Qwen4CudaDeviceGuard guard({device});
            auto &entry = devices[device];
            if (!entry) entry.reset(new Device());
            Q4Check(entry->linearUpdates.empty(), "Qwen4 unsubmitted recurrent updates.");
            if (entry->verifyReadyValid && !updates.empty()) {
                // Launch linear updates immediately waiting ONLY on verifyReady
                // (recorded before Draft) so they execute in parallel with Draft!
                Q4CudaStreamWaitEvent(entry->stream, entry->verifyReady);
                entry->verifyReadyValid = false;
                Q4CudaQwen4LaunchLinearUpdates(updates, inputs, entry->stream, mode);
                entry->linearUpdatesLaunched = true;
            } else {
                entry->linearUpdates = std::move(updates);
                entry->committedInputs = inputs;
                entry->linearUpdateMode = mode;
            }
        }
        void Submit(const Qwen4RuntimeTensorCopies &copies) {
            for (const auto &item : copies.devices) {
                Qwen4CudaDeviceGuard guard({item.first});
                auto &entry = devices[item.first];
                if (!entry) entry.reset(new Device());
                if (entry->verifyReadyValid && entry->linearUpdates.empty() && !entry->linearUpdatesLaunched) {
                    // Full-acceptance path: all checkpoint sources were already
                    // produced before verifyReady, so overlap copies behind Draft!
                    Q4CudaStreamWaitEvent(entry->stream, entry->verifyReady);
                    entry->verifyReadyValid = false;
                    Q4Check(item.second.Copy(entry->stream),
                        "Qwen4-Exp failed to submit its target state transfer.");
                    Q4CudaEventRecord(entry->done, entry->stream);
                    entry->pending = true;
                    continue;
                }
                // Rejection replay and PLE/QSA repair produce these sources on
                // this thread's stream. Drafting owns separate state and does
                // not consume this checkpoint, so it need not wait for copies.
                Q4CudaEventRecordCurrentThread(entry->ready);
                Q4CudaStreamWaitEvent(entry->stream, entry->ready);
                entry->verifyReadyValid = false;
                // Commit uses the old convolution checkpoint. Its replacement
                // copy follows on this stream; independent drafting proceeds
                // on the caller's stream until serving publication joins both.
                if (!entry->linearUpdates.empty()) {
                    Q4CudaQwen4LaunchLinearUpdates(entry->linearUpdates, entry->committedInputs, entry->stream, entry->linearUpdateMode);
                    entry->linearUpdates.clear();
                    entry->linearUpdateMode = 0;
                }
                entry->linearUpdatesLaunched = false;
                Q4Check(item.second.Copy(entry->stream),
                    "Qwen4-Exp failed to submit its target state transfer.");
                Q4CudaEventRecord(entry->done, entry->stream);
                entry->pending = true;
            }
            for (auto &item : devices) {
                auto &d = *item.second;
                if (d.linearUpdatesLaunched) {
                    Qwen4CudaDeviceGuard guard({d.id});
                    d.RecordLaunchedUpdates();
                }
            }
        }
    };
} // namespace q4core
