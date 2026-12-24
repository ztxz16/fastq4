#pragma once

#include "models/qwen4_exp.h"
#include "models/qwen4_prefill_capture.h"
#include "qwen4_ple_history.h"
#include "devices/cpu/alivethreadpool.h"
#include "devices/cuda/cuda_common.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/gdn_api.cuh"
#include "gguf.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include "../../app/replay.h"
#include "devices/cuda/mapped-experts.h"
#include "devices/cuda/dflash-graph.h"
#include "devices/cuda/fastq4-verify.h"
#include "devices/cuda/fastq4-state.h"
#include "utils/dflash_sampling.h"
#include "../weights/file.h"
#ifdef _WIN32
#include <process.h>
#endif
#include <cuda_runtime.h>

cudaError_t fastq4Filter(const float *, float *, int, const uint8_t *, int);
cudaError_t fastq4Confidence(const float *, int, int *, float *);
cudaError_t fastq4Greedy(const float *, int, void *, int *, const uint8_t *, int);

namespace q4core {
struct FastQ4Replay {
    using Model = Qwen4ExpModel;
    using Graph = Model::BatchGraph;
    Model &m;
    bool mapped = false, verifyTail = false;
    std::vector<std::pair<Data, Data>> cache;
    Graph *graphs[2]{};

    // Each slot has its own serving pages, recurrent state and PLE history.
    // Only the descriptor table of a resident graph is rebound on a switch.
    int handle = -1, replayedPrefillRows = 0, cached = 0;
    Data descriptors[2], privateHistory, snapshot;
    std::vector<int> prefixIds;
    int prefixLength = 0, prefixP1 = 0, prefixP2 = 0;
    const float *logitSource = nullptr;
    static void copy(void *dst, const void *src, size_t bytes) {
        if (dst != src) check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    void bind();
    // A prompt checkpoint is valid while all of its KV pages are left
    // untouched. Appended tokens may overwrite the tail and GDN buffers.
    void checkpoint(bool save);
    // A live source may be decoding. Only read its immutable prompt
    // checkpoint and the pages covering the prompt. Destinations own all
    // their pages, including the partial tail, so no COW or allocator is needed.
    std::vector<const Data *> pageTables;
    void clonePrefix(const FastQ4Replay &source);
    int match(const std::vector<int> &ids) const;
    explicit FastQ4Replay(Model &model, int rows, int chunk, bool multi, bool prefix, int count, float threshold, fastq4::PrefillPlan plan);

    static constexpr int maxDraft = 8;
    struct SpecInput {
        float tokens[maxDraft+1], positions[maxDraft+1];
        int meta[2];
    };
    int drafts, pending = 0, tried = 0, accepted = 0, rounds = 0;
    float cutoff, threshold = 0;
    int proposed[maxDraft]{};
    size_t hiddenBytes = 0, tailBytes = 0;
    Data target, tailSnapshot;
    SpecInput *specInput = nullptr;
    std::vector<std::pair<void *, size_t>> draftTails;
    // All addresses below belong to graphs retained through slot teardown.
    // Resolve them once, before sealing, outside the request loop.
    struct Binding {
        Graph *g = nullptr;
        const float *logits = nullptr;
        void *descriptor = nullptr, *tokens = nullptr, *positions = nullptr, *meta = nullptr;
        Data table;
        void bind(Graph &graph);
        void replay() const;
    };
    struct Draft : Binding {
        void *hidden = nullptr, *finalHidden = nullptr;
    };
    Draft draftGraph[2][2];
    Graph &selectGraph(int phase, int rows, int layout);
    void bindQsa(Graph &g, int l, void *table, Data &k, Data &v, Model::RequestState &st, bool indexed);
    void prepareSpeculation(Model::RequestState &state);
    const Draft &runDraft(int start, const int *tokens, int n, const void *features);
    void saveTail(bool save);
    void propose(int count);
    struct Verification : Binding {
        std::vector<Q4CudaQwen4LinearUpdate> updates;
        Data entries;
        fastq4::VerifyLayout layout{};
        void *residual = nullptr, *historyIn = nullptr, *historyIds = nullptr;
        void *normalized = nullptr;
        Data *ple = nullptr, *flashProjection = nullptr;
    };
    struct VerificationInput {
        int ids[maxDraft+1], history[2], meta[2];
        float pos[maxDraft+1], peak;
    };
    VerificationInput *verifyInput = nullptr;
    Verification verifyGraph[maxDraft + 2][2];
    std::vector<Data> convBackup;
    Data tailBackup, historyBackup;
    int shifted[maxDraft+1]{}, committed = 0;
    static void reserveBytes(Data &v, size_t bytes);
    void prepareVerify(Model::RequestState &state);
    bool emit(int *dst);
    // Prompt tails already supply every input ID. They can use the same
    // causal verification graph without proposing, sampling or rolling back.
    Verification &runVerification(int n, const int *prompt);
    void commitVerification(Verification &b, int rows, int evaluated);
    int verify(int *out, int n);

    int flashWindow = 0, flashHeads = 0, flashMaskToken = 0;
    float flashEps = 0.f;
    Data *flashRope = nullptr;
    QwenDFlashRuntime *flash = nullptr;
    Data flashComb, flashProj, flashBf16, flashCtx, flashHalf, flashKvHalf, flashKv;
    Data flashCache[5][2], flashOutput, flashRows, flashViews;
    void *flashExec = nullptr, *flashPacket = nullptr;
    unsigned char *flashInput = nullptr;
    Data *flashNorm = nullptr;
    int flashStride = 0, flashBlock = 0, flashTopK = 0;
    size_t packetBytes = 0;
    float meanAccepted = 0.f;
    Data flashCandidates, flashMask;
    unsigned *hostMask = nullptr;
    enum class FlashSampling { GreedyDraft, Rejection, Adaptive };
    FlashSampling flashSampling = FlashSampling::GreedyDraft;
    dflash::DraftCoverage coverage;
    bool adaptiveVerification() const { return flashSampling == FlashSampling::Adaptive; }
    bool useFlashRejection() const { return flashSampling != FlashSampling::GreedyDraft; }
    bool useDraftMask() const { return hostMask && adaptiveVerification(); }
    void prepareFlashSampling(const std::vector<int> &prompt);
    using Candidates = fastq4::VerifyCandidates;
    Candidates *hostCandidates = nullptr;
    Q4DFlashKvView caches[5]{};
    void prepareFlash(Model::RequestState &state);
    void appendFlash(Data &projected, int start, int n);
    static float uniformDraw();
    void collectFlash(const float *logits, fastq4::VerifyFilter filter, int n);
    int rejectFlash(const float *logits, int n, int *out);
    void proposeFlash(int count);
    ~FastQ4Replay();
    struct Part { int fd; int64_t offset; int64_t end; };
    struct Sampling {
        uint64_t seed, offset;
        int k, ids[64], answer;
        float temperature, p, factors[64], token;
    };
    struct Input {
        Sampling sampling;
        int32_t token, history[2], packet[1 + Q4Qwen4PagedDecodeMeta::words], answer;
    };
    Input *host = nullptr;
    int *device = nullptr;
    size_t historyBytes = 0;
    int vocab = 0, position = 0, p1 = 0, p2 = 0, left = 0, next = 0;
    int previousToken = -1;
    const ThinkingTokens *thinking = nullptr;
    fastq4::Sample config;
    Data samplingRows, samplingScratch, samplingParams;
    size_t samplingBytes = 0;
    std::vector<uint8_t> blocked;
    int last[64]{};
    int generated = 0;
    void block(int id, int mask);
    int openToken();
    ggml_to_float_t gguf = nullptr;
    bool bf16 = false;
    void *history = nullptr;
    float lookup[256];
    std::vector<uint8_t> row;
    std::vector<Part> parts;
    std::vector<std::pair<void *,size_t>> zeros;
    void zero(Data &x);
    void openTable();
    [[noreturn]] static void fail(const char *why) {
        fprintf(stderr, "fastq4 strict replay failed: %s\n", why);
        _exit(1);
    }
    static void check(cudaError_t rc) {
        if (rc == cudaSuccess) return;
        if (FastQ4FixedPrefillCapture() && (rc == cudaErrorStreamCaptureUnsupported || rc == cudaErrorStreamCaptureInvalidated))
            throw std::runtime_error(cudaGetErrorString(rc));
        fail(cudaGetErrorString(rc));
    }
    void reset();
    void gather(int token, float *dst, int prev, int before, std::vector<uint8_t> &buf);
    // Preserve prompt logits and speculative rows. Combine duplicate IDs
    // before applying the last-64-token repetition penalty in parallel.
    void sampleDevice(const float *logits, int mask);
    void step(int token, bool sample);
    void selectToken(const float *logits);
    int launch(const std::vector<int> &ids, const fastq4::Sample &s, const FastQ4Replay *source);
    int fetch(int *ids, int capacity, int *stats);

    // The scheduler stays outside the sealed region. The only runtime inputs
    // of each contiguous window are IDs, PLE rows and the preceding KV state.
    // Use absolute offsets for RoPE, causal masks and compressed QSA tails.
    struct Window {
        int start, rows;
        Data positions;
        cudaGraphExec_t exec = nullptr;
        std::vector<void *> pins;
        Window(int start, int rows, const std::vector<float> &pos)
            : start(start), rows(rows), positions(FLOAT32, {1, rows}, pos) {
            // Two arguments with {0} select ToDevice(device, bool) and
            // skip the copy. Every captured RoPE kernel needs absolute IDs.
            positions.ToDevice(CUDA, std::vector<int>{0}, true);
        }
        ~Window() {
            if (exec) cudaGraphExecDestroy(exec);
            if (!pins.empty()) Q4CudaGraphMemoryPoolRelease(pins);
        }
    };
    struct ReadTask final : MultiThreadBaseOp {
        FastQ4Replay *owner;
        int start, end, offset;
        const int *ids;
        std::vector<uint8_t> buf;
        void Run() override {
            const int eos = owner->m.eosToken;
            int prev = start ? ids[start - 1] : eos;
            int before = start > 1 && prev != eos ? ids[start - 2] : eos;
            for (int i = start; i < end; ++i) {
                owner->gather(ids[i], owner->hostPle + size_t(i - offset) * owner->m.pleEmbedDim,
                              prev, before, buf);
                AdvancePLEHistory(ids[i], eos, prev, before);
            }
        }
    };
    AliveThreadPool *pool = nullptr;
    std::vector<ReadTask> readers;
    float *hostIds = nullptr, *hostPle = nullptr;
    int *hostPinnedIds = nullptr;
    Data inputIds, pinnedIds, ple, promptLogits;
    void *promptHistory = nullptr;
    std::vector<std::unique_ptr<Window>> windows;

    struct Capture;
    // Reject graphs that would depend on temporary host storage, CPU work,
    // or graph-internal allocations. All I/O copies are submitted explicitly.
    static void checkGraph(cudaGraph_t graph);
    void preparePrefill(int rows, int chunk, fastq4::PrefillPlan plan);
    void capture(Window &w, Model::RequestState &state);
    void checkDecodeState(const Model::RequestState &state) const;
    void prefill(const std::vector<int> &ids, const Window &w);
};

} // namespace q4core
