#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>

namespace fastq4 {
// The caller has selected the source device. Invalid ordinals and errors
// unrelated to peer mappings remain hard failures.
inline bool enablePeer(int peer) {
    int source, access = 0;
    auto rc = cudaGetDevice(&source);
    if (rc == cudaSuccess) rc = cudaDeviceCanAccessPeer(&access, source, peer);
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    if (!access) return false;
    rc = cudaDeviceEnablePeerAccess(peer, 0);
    if (rc == cudaSuccess) return true;
    if (rc == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return true;
    }
    if (rc == cudaErrorTooManyPeers || rc == cudaErrorPeerAccessUnsupported || rc == cudaErrorInvalidDevice ||
        rc == cudaErrorNotSupported || rc == cudaErrorNotPermitted) {
        cudaGetLastError();
        return false;
    }
    throw std::runtime_error(cudaGetErrorString(rc));
}
} // namespace fastq4
