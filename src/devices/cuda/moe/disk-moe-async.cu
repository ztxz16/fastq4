#include "cuda-disk-moe-async.h"
#include "cuda_common.cuh"
#include "devices/cuda/moe_api.cuh"
#include "utils.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <set>
#include <tuple>

namespace {
struct alignas(64) DiskMailboxControl {
    alignas(64) unsigned published;
    alignas(64) unsigned completed;
    alignas(64) unsigned failed;
    int32_t ids[16], gpu[16];
    float scores[16];
};
__global__ void DiskMailboxPublish(DiskMailboxControl *control, float *hostInput,
        const float *input, const int32_t *ids, const float *scores,
        const uint8_t *const *records, const uint8_t **localRecords,
        int32_t *localSlots, int32_t *localIds, float *localScores,
        int hidden, int experts, int topk, unsigned sequence) {
    for (int c=threadIdx.x;c<hidden;c+=blockDim.x) hostInput[c]=input[c];
    if (threadIdx.x<topk) {
        const int r=threadIdx.x, e=max(0,min(ids[r],experts-1));
        const auto *record=records[e];
        localRecords[r]=record; localSlots[r]=record?r:-1;
        localIds[r]=e; localScores[r]=scores[r];
        control->ids[r]=e; control->scores[r]=scores[r]; control->gpu[r]=record?1:0;
    }
    __threadfence_system();
    __syncthreads();
    if (!threadIdx.x) *reinterpret_cast<volatile unsigned *>(&control->published)=sequence;
}
__global__ void DiskMailboxWait(const DiskMailboxControl *control, volatile unsigned *failed,
                               unsigned sequence, unsigned long long timeoutCycles) {
    if (threadIdx.x) return;
    const auto begin=clock64();
    while (*reinterpret_cast<const volatile unsigned *>(&control->completed)!=sequence) {
        if(*failed || clock64()-begin>timeoutCycles){*failed=1;__threadfence_system();return;}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=700
        __nanosleep(200);
#endif
    }
    __threadfence_system();
}
__global__ void DiskMailboxMerge(const float *gpu, const float *host, float *output,
        const int32_t *slots,const int32_t *ids,const float *scores,int hidden,int topk) {
    __shared__ int order[16];
    if (!threadIdx.x) {
        for(int r=0;r<topk;++r) {
            int at=r;
            while(at && ids[order[at-1]]>ids[r]) {order[at]=order[at-1];--at;}
            order[at]=r;
        }
    }
    __syncthreads();
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=hidden)return;
    float sum=0;
    for(int j=0;j<topk;++j) {
        const int r=order[j];
        const float value=slots[r]>=0?__fmul_rn(gpu[size_t(r)*hidden+col],scores[r]):host[size_t(r)*hidden+col];
        sum=__fadd_rn(sum,value);
    }
    output[col]=sum;
}
size_t Align(size_t n){return (n+255)&~size_t(255);}
}
struct Q4CudaDiskMoeAsync::Impl {
    int device,hidden,maxInter;
    unsigned long long timeoutCycles=0;
    std::vector<Q4CudaDiskMoeAsyncLayout> layers;
    void *host=nullptr,*mapped=nullptr,*gpu=nullptr;
    size_t rowBytes=0,inputOffset=0,outputOffset=0,recordsOffset=0;
    const uint8_t **localRecords=nullptr;
    int32_t *slots=nullptr,*ids=nullptr;
    float *scores=nullptr,*partial=nullptr;
    void *scratch=nullptr;size_t scratchBytes=0;
    q4core::Data activation,result,warmInput,warmIndex,warmScore;
    ~Impl(){
        const int previous=Q4CudaGetDevice();Q4CudaSetDevice(device);
        if(gpu)Q4CudaDirectFree(gpu);
        if(host)cudaFreeHost(host);
        Q4CudaSetDevice(previous);
    }
    DiskMailboxControl *Control(int layer,bool deviceSide=false)const{
        return reinterpret_cast<DiskMailboxControl *>(static_cast<uint8_t *>(deviceSide?mapped:host)+rowBytes*layer);
    }
    uint8_t *Row(int layer,bool deviceSide=false)const{
        return static_cast<uint8_t *>(deviceSide?mapped:host)+rowBytes*layer;
    }
    bool Launch(int layer,const q4core::Data &x,const q4core::Data &index,
                const q4core::Data &score,unsigned sequence,const std::function<void()> &shared,float *target=nullptr){
        const auto &l=layers[layer];
        const int k=index.dims[1];
        DiskMailboxPublish<<<1,256,0,cudaStreamPerThread>>>(Control(layer,true),
            reinterpret_cast<float *>(Row(layer,true)+inputOffset),static_cast<const float *>(x.cudaData),
            static_cast<const int32_t *>(index.cudaData),static_cast<const float *>(score.cudaData),
            reinterpret_cast<const uint8_t *const *>(Row(layer,true)+recordsOffset),
            localRecords,slots,ids,scores,hidden,l.experts,k,sequence);
        if(shared)shared();
        Q4CudaMoeGGUFCacheView view{nullptr,slots,l.recordBytes,l.gateBytes,
            l.gateType,l.downType,hidden,l.inter,scratch,scratchBytes};
        view.recordPointers=localRecords;
        if(!Q4CudaMoeGGUFCacheCompute(x,activation,result,view,scores,k,partial))return false;
        DiskMailboxWait<<<1,32,0,cudaStreamPerThread>>>(Control(layer,true),&Control(0,true)->failed,sequence,timeoutCycles);
        DiskMailboxMerge<<<(hidden+255)/256,256,0,cudaStreamPerThread>>>(partial,
            reinterpret_cast<const float *>(Row(layer,true)+outputOffset),
            target?target:static_cast<float *>(result.cudaData),slots,ids,scores,hidden,k);
        return cudaPeekAtLastError()==cudaSuccess;
    }
};
Q4CudaDiskMoeAsync::Q4CudaDiskMoeAsync(std::unique_ptr<Impl> state):impl(std::move(state)){}
Q4CudaDiskMoeAsync::~Q4CudaDiskMoeAsync()=default;
std::unique_ptr<Q4CudaDiskMoeAsync> Q4CudaDiskMoeAsync::Create(
        const std::vector<Q4CudaDiskMoeAsyncLayout> &layers,int device){
    if(layers.empty())return {};
    cudaDeviceProp prop{};
    if(cudaGetDeviceProperties(&prop,device)!=cudaSuccess || !prop.canMapHostMemory || !prop.unifiedAddressing)return {};
    int clockRate=0;
    if(cudaDeviceGetAttribute(&clockRate,cudaDevAttrClockRate,device)!=cudaSuccess || clockRate<=0)return {};
    auto p=std::make_unique<Impl>();p->device=device;
    p->timeoutCycles=static_cast<unsigned long long>(clockRate)*1000*10;p->layers=layers;p->hidden=layers[0].hidden;p->maxInter=0;
    int experts=0;
    for(const auto &l:layers){
        if(l.hidden!=p->hidden || l.hidden<=0 || l.inter<=0 || l.experts<=0 ||
           !Q4CudaMoeGGUFCacheQ8Supported(l.gateType,l.downType,l.hidden,l.inter))return {};
        p->maxInter=std::max(p->maxInter,l.inter);experts=std::max(experts,l.experts);
        p->scratchBytes=std::max(p->scratchBytes,Q4CudaMoeGGUFCacheBatchWorkspaceBytes(l.hidden,l.inter,1,16));
    }
    p->inputOffset=Align(sizeof(DiskMailboxControl));
    p->outputOffset=p->inputOffset+Align(size_t(p->hidden)*4);
    p->recordsOffset=p->outputOffset+Align(size_t(16)*p->hidden*4);
    p->rowBytes=p->recordsOffset+Align(size_t(experts)*sizeof(void *));
    const size_t hostBytes=p->rowBytes*layers.size();
    const int previous=Q4CudaGetDevice();Q4CudaSetDevice(device);
    struct Restore{int device;~Restore(){Q4CudaSetDevice(device);}}restore{previous};
    if(cudaHostAlloc(&p->host,hostBytes,cudaHostAllocPortable|cudaHostAllocMapped)!=cudaSuccess){cudaGetLastError();return {};}
    if(cudaHostGetDevicePointer(&p->mapped,p->host,0)!=cudaSuccess){cudaGetLastError();return {};}
    std::memset(p->host,0,hostBytes);
    size_t size=0;
    auto take=[&](size_t n){const auto at=size;size+=Align(n);return at;};
    const size_t pointers=take(16*sizeof(void *)),slots=take(16*4),ids=take(16*4),scores=take(16*4);
    const size_t activation=take(size_t(16)*p->maxInter*4),partial=take(size_t(16)*p->hidden*4);
    const size_t result=take(size_t(p->hidden)*4),scratch=take(p->scratchBytes),warm=take(size_t(p->hidden)*4);
    if(Q4CudaTryDirectMalloc(&p->gpu,size)!=FASTQ4_CUDA_TRY_MALLOC_SUCCESS)return {};
    auto *base=static_cast<uint8_t *>(p->gpu);
    p->localRecords=reinterpret_cast<const uint8_t **>(base+pointers);
    p->slots=reinterpret_cast<int32_t *>(base+slots);p->ids=reinterpret_cast<int32_t *>(base+ids);
    p->scores=reinterpret_cast<float *>(base+scores);p->partial=reinterpret_cast<float *>(base+partial);
    p->scratch=base+scratch;
    auto borrow=[&](q4core::Data &data,q4core::DataType type,std::vector<int> dims,size_t offset){
        data.dataType=type;data.UpdateUnitSize();data.Resize(dims);data.dataDevice=q4core::CUDA;
        data.dataDeviceIds={device};data.cudaData=base+offset;data.cudaDataBorrowed=true;
    };
    borrow(p->activation,q4core::FLOAT32,{1,16,p->maxInter},activation);
    borrow(p->result,q4core::FLOAT32,{1,p->hidden},result);
    borrow(p->warmInput,q4core::FLOAT32,{1,p->hidden},warm);
    borrow(p->warmIndex,q4core::INT32,{1,16},ids);
    borrow(p->warmScore,q4core::FLOAT32,{1,16},scores);
    if(cudaMemsetAsync(p->gpu,0,size,cudaStreamPerThread)!=cudaSuccess)return {};
    // Load every kernel before a real GPU waiter can be queued. The dummy
    // sequence is already completed, so warmup never needs a CPU coordinator.
    std::set<std::tuple<int,int,int>> warmed;
    for(size_t i=0;i<layers.size();++i)if(warmed.emplace(layers[i].gateType,layers[i].downType,layers[i].inter).second){
        if(!p->Launch(i,p->warmInput,p->warmIndex,p->warmScore,0,{}))return {};
    }
    if(cudaStreamSynchronize(cudaStreamPerThread)!=cudaSuccess)return {};
    return std::unique_ptr<Q4CudaDiskMoeAsync>(new Q4CudaDiskMoeAsync(std::move(p)));
}
const uint8_t **Q4CudaDiskMoeAsync::Records(int layer){return reinterpret_cast<const uint8_t **>(impl->Row(layer)+impl->recordsOffset);}
unsigned Q4CudaDiskMoeAsync::Published(int layer)const{return __atomic_load_n(&impl->Control(layer)->published,__ATOMIC_ACQUIRE);}
bool Q4CudaDiskMoeAsync::Failed()const{return __atomic_load_n(&impl->Control(0)->failed,__ATOMIC_ACQUIRE)!=0;}
void Q4CudaDiskMoeAsync::ResetFailure(){__atomic_store_n(&impl->Control(0)->failed,0u,__ATOMIC_RELEASE);}
Q4CudaDiskMoeAsync::HostRequest Q4CudaDiskMoeAsync::Request(int layer)const{
    auto *c=impl->Control(layer);auto *row=impl->Row(layer);
    return {reinterpret_cast<float *>(row+impl->inputOffset),c->ids,c->scores,c->gpu,reinterpret_cast<float *>(row+impl->outputOffset)};
}
void Q4CudaDiskMoeAsync::Complete(int layer,unsigned sequence){__atomic_store_n(&impl->Control(layer)->completed,sequence,__ATOMIC_RELEASE);}
bool Q4CudaDiskMoeAsync::CanRun(int layer,const q4core::Data &input,const q4core::Data &index,
        const q4core::Data &score,const q4core::Data &output)const{
    if(layer<0 || layer>=int(impl->layers.size()) || input.dataType!=q4core::FLOAT32 ||
       (input.dims.size()!=2 || input.dims[0]!=1 || input.dims[1]!=impl->hidden) || input.dataDevice!=q4core::CUDA ||
       (index.dataType!=q4core::INT32 && index.dataType!=q4core::INT32PARAM) || score.dataType!=q4core::FLOAT32 ||
       index.dims!=score.dims || index.dims.size()!=2 || index.dims[0]!=1 || index.dims[1]<1 || index.dims[1]>16 ||
       index.dataDevice!=q4core::CUDA || score.dataDevice!=q4core::CUDA ||
       !input.cudaData || !index.cudaData || !score.cudaData ||
       (!input.dataDeviceIds.empty() && input.dataDeviceIds[0]!=impl->device) ||
       (!index.dataDeviceIds.empty() && index.dataDeviceIds[0]!=impl->device) ||
       (!score.dataDeviceIds.empty() && score.dataDeviceIds[0]!=impl->device) ||
       input.multiDeviceData || index.multiDeviceData || score.multiDeviceData || output.multiDeviceData ||
       output.isFake || output.cudaDataBorrowed)return false;
    return true;
}
bool Q4CudaDiskMoeAsync::Run(int layer,const q4core::Data &input,const q4core::Data &index,
        const q4core::Data &score,q4core::Data &output,unsigned sequence,const std::function<void()> &shared){
    if(!CanRun(layer,input,index,score,output))return false;
    if(output.dataType!=q4core::FLOAT32)output.FreeSpace();
    output.dataType=q4core::FLOAT32;output.UpdateUnitSize();output.Resize(input.dims);
    output.ToDevice(q4core::CUDA,{impl->device},false);output.Allocate(false);
    const bool ok=impl->Launch(layer,input,index,score,sequence,shared,static_cast<float *>(output.cudaData));
    q4core::Q4Check(ok,"Disk asynchronous GGUF launch failed.\n");
    return true;
}

#include "disk-v41-graph.cuh"
