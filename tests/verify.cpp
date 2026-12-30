#include "devices/cuda/fastq4-state.h"
#include "devices/cuda/fastq4-verify.h"
#include "utils/adaptive_draft.h"
#include "utils/dflash_sampling.h"
#include "replay_policy.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace fastq4;

static_assert(servingChunk(34816, 4096, true, 1, true) == 4096);
static_assert(servingChunk(34816, 4096, true, 2, true) == 2048);
static_assert(servingChunk(34816, 4096, true, 1, false) == 2048);
static_assert(servingChunk(34816, 4096, false, 1, true) == 256);
static_assert(servingChunk(34816, 1024, true, 1, true) == 1024);
static_assert(servingPrefillRows(34816, 2048) == 34816);
static_assert(servingPrefillRows(262144, 2048) == 65536);
static_assert(stackedPrefillRows(131072) == 16384);
static_assert(stackedWorkspaceMiB(2048) - stackedWorkspaceMiB(4096) == 540);
static_assert(prefillGraphLimit(32, 32, 2048) >= 32 + 6);
static_assert(prefillGraphLimit(32, 1, 4096) == 32 + 32 + 6 + 3 + 7 + 15);
static_assert(prefillGraphLimit(32, 1, 2048) == 32 + 6 + 3 + 7 + 15);
static_assert(prefillGraphLimit(32, 4, 2048) == 32 + 6);
static_assert(fineTailSpan(131072, 1, 4096) == 8192);
static_assert(fineTailSpan(131072, 4, 2048) == 0);
static_assert(extraGraphMiB(34816, 2048, 32) > extraGraphMiB(8192, 2048, 32));
static_assert(strictMtpStride(32, 2048, 3) == 1);
static_assert(strictMtpStride(32, 34816, 3) == 8);
static_assert(draftWorkspaceMiB(32, 34816, 3, true) < draftWorkspaceMiB(32, 34816, 3, false));

static void prefillPlan() {
    struct Window { int start, rows; };
    const Window first{0,4096}, bridge{1024,1024}, half{2048,2048},
                 next{3072,1024}, last{4096,4096};
    std::vector<const Window *> windows{&first, &bridge, &half, &next, &last};
    for (int cached : {1024, 2048, 3072, 4096}) {
        int position = cached;
        assert(reusePrefill(windows, cached, 8192));
        const int end = walkPrefill(windows, cached, 8192, [&](const Window &w) {
            assert(w.start == position);
            position += w.rows;
        });
        assert(position == 8192 && end == position);
    }
    // Skip a slow partial hit, but keep exact hits and short extensions.
    assert(!reusePrefill(windows, 1025, 8192));
    assert(reusePrefill(windows, 1025, 1025));
    assert(reusePrefill(windows, 8191, 8192));
    windows.erase(windows.begin()+1);
    assert(!reusePrefill(windows, 1024, 8192));
    assert(reusePrefill(windows, 3072, 8192));
    assert(walkPrefill(windows, 0, 8191, [](const Window &) {}) == 4096);

    int count = 0;
    extraPrefillWindows(131072, 8192, true, [&](int at, int n) {
        assert(at >= 0 && at + n <= 32768 && at % n == 0);
        ++count;
        return true;
    });
    assert(count > 0 && count <= 84);
    count = 0;
    extraPrefillWindows(131072, 0, true, [&](int, int) { ++count; return true; });
    extraPrefillWindows(131072, 8192, true, [&](int at, int n) {
        assert(at == 1024 && n == 1024);
        ++count;
        return false;
    });
    assert(count == 1);
}

static void adaptiveMtp() {
    FullDraftStreak streak;
    streak.observe(3, 2);
    streak.observe(3, 3);
    assert(!streak.active());
    streak.observe(3, 3);
    assert(streak.active());
    streak.observe(3, 1);
    assert(!streak.active());

    using Window = q4core::AdaptiveDraftWindow;
    Window window;
    window.Reset(2);
    auto start = [&](float peak) {
        window.BeginSequence(1, 0);
        return window.Step(0, &peak, 2);
    };
    // Expensive first graph captures must not lock out a profitable width.
    for (int i = 0; i < 3; ++i) {
        start(1);
        window.ObserveTime(1, 18);
        window.ObservePrefix({1}, 1, 1);
    }
    for (int i = 0; i < 3; ++i) window.ObserveTime(2, 100);
    assert(start(1) == Window::Action::Continue);
    float peak = 1;
    assert(window.Step(1, &peak, 4) == Window::Action::Finish);
    assert(start(0.01f) == Window::Action::Finish);
    // Even a confident first proposal can have poor continuation. A run
    // of discarded probes must not force another speculative step forever.
    window.Reset(3);
    for (int i = 0; i < 20; ++i) {
        window.ObserveTime(1, 18);
        window.ObservePrefix({1, 0.01f}, 2, 1);
    }
    assert(start(1) == Window::Action::Continue);
    for (int i = 0; i < 3; ++i) start(1);
    assert(start(1) == Window::Action::Finish);
}

static void draftCoverage() {
    q4core::dflash::DraftCoverage recent;
    assert(recent.useMask());
    recent.observe(false);
    assert(!recent.useMask());
    recent.observe(true);
    assert(recent.useMask());
    recent.observe(false);
    for (int i=0; i<13; ++i) {
        recent.observe(true);
        assert(!recent.useMask());
    }
    recent.observe(true);
    assert(recent.useMask());
    recent.observe(false);
    recent = {};
    assert(recent.useMask());
}

static void verificationBudget() {
    using q4core::dflash::VerificationBudget;
    VerificationBudget certain, diffuse, mixed;
    for (int i=0; i<15; ++i) assert(certain.extend(i, 1.f));
    assert(diffuse.extend(0, 1.f/16) && !diffuse.extend(1, 1.f/16));
    assert(mixed.extend(0, .95f) && mixed.extend(1, .85f));
    assert(!mixed.extend(2, .2f));
}

// A diffuse second row after token 0 is omitted. After token 1 the second
// draft is verified and rejected with nonzero probability. Enumerate the
// draws and check both conditional target distributions, including bonuses.
static void adaptiveRejection() {
    using namespace q4core::dflash;
    const int ids[] = {0,1,2,3, 0,1,2,3};
    const int counts[] = {2,2,1}, target[][2] = {{0,1},{0,1},{2,0}};
    int joint[2][2]{};
    for (int first=0; first<2; ++first) {
        float q[] = {.5f,.5f,0,0, .25f,.25f,.25f,.25f};
        if (first) { q[4]=.75f; q[6]=q[7]=0; }
        float p[][2] = {{.5f,.5f}, {.75f,.25f}, {1,0}};
        if (first) std::swap(p[1][0],p[1][1]);
        VerificationBudget budget;
        assert(budget.extend(0, .5f));
        const int steps = 1 + int(budget.extend(1, q[4]));
        assert(steps == 1 + first);
        for (int pick=0; pick<4; ++pick) {
            const int proposal[] = {first, first ? int(pick==3) : pick};
            for (int bin=0; bin<12; ++bin) {
                int out[3]{}, draws=0;
                auto draw = [&] { return ++draws==2 ? (bin+.5f)/12.f : .5f; };
                const int n = RejectProposals(steps,4,proposal,ids,q,counts,target,p,out,draw);
                assert(n>=1 && out[0]==first && (out[1]==0 || out[1]==1));
                if (n==2) assert(out[2]==2);
                ++joint[first][out[1]];
            }
        }
    }
    assert(joint[0][0]==36 && joint[0][1]==12 && joint[1][0]==12 && joint[1][1]==36);
}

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
        int n = q4core::dflash::RejectProposals(1,4,&proposal,ids,q,count,target,p,out,[&]{ return u(rng); });
        assert((out[0] == 0 || out[0] == 1) && (!n || (out[0] == proposal && out[1] == 3)));
        accepted += n;
        zero += out[0] == 0;
    }
    assert(std::abs(accepted-30000) < 700 && std::abs(zero-20000) < 700);
    float logits[] = {1,0,0,-1}, probs[4];
    assert(q4core::dflash::FilterTopP(4,.6f,[&](int i){ return logits[i]; },probs) == 3);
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
static void batchRows() {
    constexpr int rows = 4, vocab = 513;
    float logits[rows][vocab]{};
    int masks[rows] = {0,1,2,3}, winners[rows]{};
    uint8_t blocked[vocab]{};
    blocked[0]=1;
    blocked[1]=2;
    for (int i=0; i<rows; ++i) {
        logits[i][0] = 10.f;
        logits[i][1] = 9.f;
        logits[i][2+i] = logits[i][vocab-1] = 8.f;
    }
    auto *scores = device<float>(rows*vocab);
    auto *dBlocked = device<uint8_t>(vocab);
    auto *dMasks = device<int>(rows);
    auto *answers = device<int>(rows);
    auto *scratch = device<float>(rows*512);
    auto *peaks = device<float>(rows);
    upload(scores,logits,sizeof(logits));
    upload(dBlocked,blocked,sizeof(blocked));
    upload(dMasks,masks,sizeof(masks));
    assert(greedyRows(scores,vocab,scratch,answers,dBlocked,0,rows,dMasks)==cudaSuccess);
    download(winners,answers,sizeof(winners));
    assert(winners[0]==0 && winners[1]==1 && winners[2]==0 && winners[3]==5);
    assert(filterLogitsRows(scores,scores,vocab,dBlocked,0,rows,dMasks)==cudaSuccess);
    assert(greedyRows(scores,vocab,scratch,answers,nullptr,0,rows)==cudaSuccess);
    assert(confidenceRows(scores,vocab,answers,scratch,rows,peaks)==cudaSuccess);
    float probabilities[rows];
    download(probabilities,peaks,sizeof(probabilities));
    int ids[rows];
    download(ids,answers,sizeof(ids));
    for (int i=0; i<rows; ++i) {
        assert(ids[i]==winners[i]);
        double sum = 0;
        for (int j=0; j<vocab; ++j) if (!(blocked[j]&masks[i]))
            sum += std::exp(double(logits[i][j]-logits[i][winners[i]]));
        assert(std::abs(probabilities[i]-1./sum)<1.e-6);
    }
    cudaFree(scores); cudaFree(dBlocked); cudaFree(dMasks);
    cudaFree(answers); cudaFree(scratch); cudaFree(peaks);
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
    prefillPlan();
    adaptiveMtp();
    draftCoverage();
    verificationBudget();
    adaptiveRejection();
    rejection();
    int n=0;
    if (cudaGetDeviceCount(&n)!=cudaSuccess || n==0) return 77;
    batchRows();
    candidates();
    tails();
    std::puts("DFlash2 rejection, target masks, ties and QSA rollback OK");
}
