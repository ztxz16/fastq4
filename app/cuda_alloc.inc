// Shared by the direct --wrap guards and the executable ABI interposer.
// Each entry specifies return type, function, arguments, forwarding and bytes.
FASTQ4_GUARD(cudaError_t, cudaMalloc, (void **p, size_t n), (p,n), n)
FASTQ4_GUARD(cudaError_t, cudaMallocHost, (void **p, size_t n), (p,n), n)
FASTQ4_GUARD(cudaError_t, cudaMallocManaged, (void **p, size_t n, unsigned f), (p,n,f), n)
FASTQ4_GUARD(cudaError_t, cudaHostAlloc, (void **p, size_t n, unsigned f), (p,n,f), n)
FASTQ4_GUARD(cudaError_t, cudaHostRegister, (void *p, size_t n, unsigned f), (p,n,f), n)
FASTQ4_GUARD(cudaError_t, cudaMallocPitch, (void **p, size_t *pitch, size_t w, size_t h), (p,pitch,w,h), w*h)
FASTQ4_GUARD(cudaError_t, cudaMalloc3D, (cudaPitchedPtr *p, cudaExtent e), (p,e), e.width*e.height*e.depth)
FASTQ4_GUARD(cudaError_t, cudaMallocArray, (cudaArray_t *p, const cudaChannelFormatDesc *d, size_t w, size_t h, unsigned f), (p,d,w,h,f), 0)
FASTQ4_GUARD(cudaError_t, cudaMalloc3DArray, (cudaArray_t *p, const cudaChannelFormatDesc *d, cudaExtent e, unsigned f), (p,d,e,f), 0)
FASTQ4_GUARD(cudaError_t, cudaMallocMipmappedArray, (cudaMipmappedArray_t *p, const cudaChannelFormatDesc *d, cudaExtent e, unsigned l, unsigned f), (p,d,e,l,f), 0)
FASTQ4_GUARD(cudaError_t, cudaMemPoolCreate, (cudaMemPool_t *p, const cudaMemPoolProps *props), (p,props), 0)
FASTQ4_GUARD(CUresult, cuMemAlloc_v2, (CUdeviceptr *p, size_t n), (p,n), n)
FASTQ4_GUARD(CUresult, cuMemAllocPitch_v2, (CUdeviceptr *p, size_t *pitch, size_t w, size_t h, unsigned e), (p,pitch,w,h,e), w*h)
FASTQ4_GUARD(CUresult, cuMemAllocHost_v2, (void **p, size_t n), (p,n), n)
FASTQ4_GUARD(CUresult, cuMemHostAlloc, (void **p, size_t n, unsigned f), (p,n,f), n)
FASTQ4_GUARD(CUresult, cuMemHostRegister_v2, (void *p, size_t n, unsigned f), (p,n,f), n)
FASTQ4_GUARD(CUresult, cuMemAllocManaged, (CUdeviceptr *p, size_t n, unsigned f), (p,n,f), n)
FASTQ4_GUARD(CUresult, cuMemCreate, (CUmemGenericAllocationHandle *p, size_t n, const CUmemAllocationProp *props, unsigned long long f), (p,n,props,f), n)
FASTQ4_GUARD(CUresult, cuMemAddressReserve, (CUdeviceptr *p, size_t n, size_t a, CUdeviceptr addr, unsigned long long f), (p,n,a,addr,f), n)
FASTQ4_GUARD(CUresult, cuMemPoolCreate, (CUmemoryPool *p, const CUmemPoolProps *props), (p,props), 0)
#define FASTQ4_ASYNC(S) \
    FASTQ4_GUARD(CUresult, cuMemAllocAsync##S, (CUdeviceptr *p, size_t n, CUstream s), (p,n,s), n) \
    FASTQ4_GUARD(CUresult, cuMemAllocFromPoolAsync##S, (CUdeviceptr *p, size_t n, CUmemoryPool pool, CUstream s), (p,n,pool,s), n) \
    FASTQ4_GUARD(cudaError_t, cudaMallocAsync##S, (void **p, size_t n, cudaStream_t s), (p,n,s), n) \
    FASTQ4_GUARD(cudaError_t, cudaMallocFromPoolAsync##S, \
             (void **p, size_t n, cudaMemPool_t pool, cudaStream_t s), (p,n,pool,s), n)
FASTQ4_ASYNC()
FASTQ4_ASYNC(_ptsz)
#undef FASTQ4_ASYNC
