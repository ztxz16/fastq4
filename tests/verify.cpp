#include "devices/cuda/fastq4-state.h"
#include "devices/cuda/fastq4-verify.h"
#include "utils/dflash_sampling.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace fastq4;

// Duplicate proposal IDs, a zero target mass and a bonus after acceptance.
static void rejection() {
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> u;
    int ids[] = {0,0,1,2}, count[] = {2,1}, target[][2] = {{0,1},{3,0}};
    float q[] = {.3f,.3f,.1f,.3f}, p[][2] = {{.2f,.8f},{1.f,0.f}};
    int accepted = 0, zero = 0;
    for (int i=0; i<100000; ++i) {
        const float v = u(rng);
        int proposal = v < .6f ? 0 : v < .7f ? 1 : 2, out[2]{};
        int n = fastllm::dflash::RejectProposals(1,4,&proposal,ids,q,count,target,p,out,[&]{ return u(rng); });
        assert((out[0] == 0 || out[0] == 1) && (!n || (out[0] == proposal && out[1] == 3)));
        accepted += n;
        zero += out[0] == 0;
    }
    assert(std::abs(accepted-30000) < 700 && std::abs(zero-20000) < 700);
    float logits[] = {1,0,0,-1}, probs[4];
    assert(fastllm::dflash::FilterTopP(4,.6f,[&](int i){ return logits[i]; },probs) == 3);
    assert(std::abs(probs[0]+probs[1]+probs[2]-1.f) < 1e-6f);
}

template<class T> static T *device(size_t n) {
    T *p;
    assert(cudaMalloc(&p,n*sizeof(T)) == cudaSuccess);
    return p;
}
static void upload(void *dst, const void *src, size_t n) {
    assert(cudaMemcpy(dst,src,n,cudaMemcpyHostToDevice) == cudaSuccess);
}
static void download(void *dst, const void *src, size_t n) {
    assert(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    assert(cudaMemcpy(dst,src,n,cudaMemcpyDeviceToHost) == cudaSuccess);
}
static void candidates() {
    constexpr int n = 8, vocab = 8192;
    std::vector<float> logits(n*vocab,1.f);
    uint8_t blocked[vocab]{};
    blocked[1]=1; blocked[2]=2;
    for (int i=0; i<n; ++i) {
        logits[i*vocab] = NAN;
        logits[i*vocab+vocab-1-i] = 3.f;
    }
    auto *mask = device<uint8_t>(vocab);
    auto *input = device<float>(n*vocab);
    auto *scratch = device<float>(n*vocab);
    auto *radix = device<uint8_t>(1<<20);
    auto *result = device<VerifyCandidates>(1);
    VerifyCandidates *host;
    assert(cudaMallocHost(&host,sizeof(*host)) == cudaSuccess);
    upload(mask,blocked,sizeof(blocked));
    upload(input,logits.data(),logits.size()*sizeof(float));
    for (int k : {2,20,64}) {
        VerifyFilter filter{{0,1,2,3,3,2,1,0},.5f,k};
        assert(collectCandidates(input,mask,filter,n,vocab,scratch,radix,result,host));
        assert(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
        for (int i=0; i<n; ++i) {
            assert(host->count[i] == k);
            for (int j=0; j<k; ++j)
                assert(host->scores[i][j] == 2*logits[i*vocab+host->ids[i][j]]);
            auto *ids = host->ids[i];
            std::sort(ids,ids+k);
            int next = 1;
            for (int j=0; j<k-1; ++j) {
                while (blocked[next] & filter.mask[i]) ++next;
                assert(ids[j] == next++);
            }
            assert(ids[k-1] == vocab-1-i);
        }
    }
    cudaFreeHost(host);
    cudaFree(mask); cudaFree(input); cudaFree(scratch); cudaFree(radix); cudaFree(result);
}

static void tails() {
    constexpr int dim=128, ratio=4, size=dim*ratio, conv=8192;
    float data[conv], result[conv];
    for (int i=0; i<conv; ++i) data[i]=float(i);
    auto *source = device<float>(conv), *backup = device<float>(conv);
    auto *key = device<float>(size+ratio), *saved = device<float>(size+ratio);
    auto *entries = device<VerifyState>(2);
    VerifyState states[] = {{source,backup},{key,saved,key+size,source+1024}};
    upload(source,data,sizeof(data));
    upload(entries,states,sizeof(states));
    VerifyLayout layout{1,1,conv,ratio,dim,entries,source+4096};
    assert(prepareVerifyState());
    for (int start=8190; start<=8194; ++start) for (int n=1; n<=8; ++n) {
        upload(key,data,(size+ratio)*sizeof(float));
        assert(saveVerifyState(layout));
        assert(cudaMemsetAsync(key,0,(size+ratio)*sizeof(float),cudaStreamPerThread)==cudaSuccess);
        assert(repairVerifyTail(layout,start,n));
        download(result,key,(size+ratio)*sizeof(float));
        int tail=(start+n)%ratio;
        for (int i=0; i<tail; ++i) {
            int row=n-tail+i;
            assert(result[size+i] == (row<0 ? size+i : 4096+row));
            for (int j=0; j<dim; ++j)
                assert(result[i*dim+j] == (row<0 ? i*dim+j : 1024+row*dim+j));
        }
    }
    download(result,backup,sizeof(data));
    assert(std::equal(data,data+conv,result));
    cudaFree(source); cudaFree(backup); cudaFree(key); cudaFree(saved); cudaFree(entries);
}
int main() {
    rejection();
    int n=0;
    if (cudaGetDeviceCount(&n)!=cudaSuccess || n==0) return 77;
    candidates();
    tails();
    std::puts("DFlash2 rejection, target masks, ties and QSA rollback OK");
}
