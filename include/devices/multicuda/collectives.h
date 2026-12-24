#pragma once

#ifndef _WIN32
#include <nccl.h>
#else
#include <cuda_runtime_api.h>
#include <cstddef>
#include <memory>
#include <vector>

// Process-local CUDA transport for FastQ4's eager collectives. These names
// are internal source adapters only. No external NCCL ABI or DLL is used.
namespace q4win { struct Group; struct Rank; }
using ncclComm_t = std::shared_ptr<q4win::Rank>;
using ncclUniqueId = std::shared_ptr<q4win::Group>;
enum ncclResult_t { ncclSuccess, ncclInvalidArgument, ncclCudaError, ncclAborted, ncclTimeout, ncclUnsupported };
enum ncclDataType_t {
    ncclInt8, ncclUint8, ncclInt32, ncclUint64, ncclFloat, ncclFloat32 = ncclFloat, ncclHalf, ncclBfloat16
};
enum ncclRedOp_t { ncclSum, ncclMax };
const char *ncclGetErrorString(ncclResult_t);
ncclResult_t ncclGetUniqueId(ncclUniqueId *);
ncclResult_t ncclCommInitRank(ncclComm_t *, int, const ncclUniqueId &, int);
ncclResult_t ncclCommInitAll(ncclComm_t *, int, const int *);
ncclResult_t ncclCommGetAsyncError(const ncclComm_t &, ncclResult_t *);
ncclResult_t ncclCommAbort(const ncclComm_t &);
inline ncclResult_t ncclCommDestroy(ncclComm_t &comm) { comm.reset(); return ncclSuccess; }
ncclResult_t ncclBroadcast(const void *, void *, size_t, ncclDataType_t, int, const ncclComm_t &, cudaStream_t);
ncclResult_t ncclAllGather(const void *, void *, size_t, ncclDataType_t, const ncclComm_t &, cudaStream_t);
ncclResult_t Q4WinAllGatherV(void *, const std::vector<int> &, ncclDataType_t, const ncclComm_t &, cudaStream_t);
ncclResult_t ncclAllReduce(const void *, void *, size_t, ncclDataType_t, ncclRedOp_t, const ncclComm_t &, cudaStream_t);
ncclResult_t ncclReduce(const void *, void *, size_t, ncclDataType_t, ncclRedOp_t, int, const ncclComm_t &, cudaStream_t);
ncclResult_t ncclReduceScatter(const void *, void *, size_t, ncclDataType_t, ncclRedOp_t, const ncclComm_t &, cudaStream_t);
#endif
