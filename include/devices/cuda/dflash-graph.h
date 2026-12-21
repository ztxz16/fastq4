#pragma once
#include <vector>

namespace q4core { class Data; }

// consumeLogits allows the sampler to reuse an exclusively owned target buffer
// after computing the row reductions. The read-only public sampler passes false.
bool Q4CudaDFlashSampleProposal(float *logits, const float *temperatures,
        const int *topKs, const float *topPs, const int *draftTokenIds,
        const int *draftCandidateIds, const float *draftCandidateProbs,
        int *outputTokenIds, int *acceptedDraftTokens, int batch, int draftTokens,
        int selectorTopK, int vocabSize, bool deviceProposal, bool consumeLogits);

// Gather an already rounded verification head from a local or peer device.
void Q4CudaDFlashGatherHalfShard(const void *source, float *destination,
                                     int rows, int columns, int vocab);
// Both partials must be ready on the current stream and peer access enabled.
bool Q4CudaDFlashReducePeer(const q4core::Data &local, const q4core::Data &peer,
                                q4core::Data &output);

bool Q4CudaDFlashSumPeers(const std::vector<const q4core::Data *> &partials, q4core::Data &output);
bool Q4CudaDFlashCopyFromPeer(void *dst, const void *src, size_t bytes);
bool Q4CudaDFlashConvAddRmsNorm(const q4core::Data &source, const q4core::Data &dynamicProjection,
                                     const q4core::Data &baseKernel, q4core::Data &residualInOut,
                                     const q4core::Data &normWeight, q4core::Data &normOut,
                                     int blockSize, int groupSize, float eps);

// Preserve the draft's FP16 matmul boundary even when reading/writing BF16.
bool Q4CudaDFlashNvfp4Sm75(const q4core::Data &input, const q4core::Data &weight,
                                q4core::Data &output, const std::vector<q4core::Data> *features = nullptr);
bool Q4CudaDFlashNvfp4SwigluSm75(const q4core::Data &input, const q4core::Data &weight,
                                      q4core::Data &output);
bool Q4CudaDFlashPackSm70(const q4core::Data &weight, q4core::Data &packed);
bool Q4CudaDFlashProjectSm70(const q4core::Data &input, const q4core::Data &packed,
                                 const q4core::Data &weight, q4core::Data &output,
                                 bool outputHalf = false);
bool Q4CudaDFlashProjectSwigluSm70(const q4core::Data &input, const q4core::Data &packed,
                                       const q4core::Data &weight, q4core::Data &output);
bool Q4CudaDFlashProjectDenseFp16Sm70(const q4core::Data &input, const q4core::Data &weight,
                                           q4core::Data &output, bool outputHalf = false);
bool Q4CudaDFlashProjectSwigluDenseFp16Sm70(const q4core::Data &input, const q4core::Data &weight,
                                                 q4core::Data &output);

// Refreshed before replay: a request can grow or compact either KV allocation.
struct Q4DFlashKvView {
    void *key, *value;
    int keyStride, valueStride, tokens;
};

bool Q4CudaDFlashCanWriteProposalKv(int batch);
bool Q4CudaDFlashPrepareQKVFused(
        const q4core::Data &qkv,
        const q4core::Data &qNormWeight,
        const q4core::Data &kNormWeight,
        const q4core::Data &positionIds,
        const q4core::Data &ropeInvFreq,
        q4core::Data &query,
        q4core::Data &key,
        q4core::Data &value,
        int tokens, int queryHeads, int kvHeads, int headDim, float eps,
        const Q4DFlashKvView *kvCacheView, int requestWidth = 0);

bool Q4CudaDFlashGraphAttentionSupported(int heads, int kvHeads, int rows, int window);
void Q4CudaDFlashGraphAttention(const q4core::Data &q, const q4core::Data &k,
        const q4core::Data &v, const Q4DFlashKvView *cache, q4core::Data &scratch,
        q4core::Data &output, int activeRows, int window, float scale, int batch = 1,
        bool skipWriteKv = false);

// Device-resident outputs and per-round draws, refreshed before graph replay.
struct Q4DFlashSelection {
    float *verifyIds;
    int *tokens, *candidateIds;
    float *probabilities;
    float temperature, uniforms[16];
    int anchor, vocab;
    // Greedy proposals with normalized confidence for adaptive verification.
    int greedyConfidence = 0;
    // Optional proposal-only mask, one bit per 16 output channels.
    const unsigned *tiles = nullptr;
};

void FastQ4DraftHead(const void *input, const void *weight, const void *scales,
                     void *scores, int rows, int vocab, const Q4DFlashSelection *selection);

void Q4CudaDFlashSelect(const float *candidates, const float *hidden,
        const void *predecessor, const void *successor, const Q4DFlashSelection *request,
        float *scores, int slots, int topK, int rank, int batch = 1);

struct Q4DFlashAcceptedRow {
    int source, request, offset, position;
};

// The row table is followed by one device pointer per captured feature.
void Q4CudaDFlashGatherAccepted(const Q4DFlashAcceptedRow *rows, void *output,
        int tokens, int features, int width, bool sourceHalf, bool outputHalf);
void Q4CudaDFlashWriteAcceptedKV(const q4core::Data &projected, const q4core::Data &norm,
        const q4core::Data &invFreq, const Q4DFlashAcceptedRow *rows,
        const Q4DFlashKvView *caches, int layers, int tokens, int heads, int dim, float eps,
        bool useSourceRow = false);
bool Q4CudaDFlashWriteAcceptedKVInline(const q4core::Data &projected, const q4core::Data &norm,
        const q4core::Data &invFreq, const Q4DFlashAcceptedRow *rows, int tokens,
        const Q4DFlashKvView *caches, int cacheCount, int layers, int heads, int dim, float eps,
        bool useSourceRow = false);

// Per-layer, per-rank proof of placement and non-aliasing for owned GDN states.
// Two layouts cover verification exchanging a live matrix with its backup.
struct Q4DFlashRestoreBindings {
    struct State {
        const q4core::Data *owner;
        void *address;
        long long request;
        bool operator==(const State &other) const {
            return owner == other.owner && address == other.address && request == other.request;
        }
    };
    int device = -1;
    unsigned next = 0;
    std::vector<State> layouts[2];
};

// A launch argument contains only independent rejected rows. Live/backup KV
// and verification features remain owned by their request until the rank sync.
struct Q4DFlashRestoreGroup {
    struct Row {
        const void *input, *conv, *ba;
        const float *norm, *aLog, *dtBias;
        void *key, *value;
        const void *initialKey, *initialValue;
        int accepted, seqLen, inputStride, keyHeads, valueHeads, headVDim;
        float eps;
    };
    static constexpr int capacity = 32;
    Row rows[capacity];
    int count = 0;
};
void Q4CudaFlushDFlashRestore(Q4DFlashRestoreGroup &group);
bool Q4CudaQueueDFlashRestore(
    q4core::Data &input, q4core::Data &conv, q4core::Data &ba,
    q4core::Data &norm, q4core::Data &aLog, q4core::Data &dtBias,
    const std::vector<q4core::Data*> &keys,
    const std::vector<q4core::Data*> &values,
    const std::vector<q4core::Data*> &initialKeys,
    const std::vector<q4core::Data*> &initialValues,
    const std::vector<int> &prefixLengths,
    int keyHeads, int valueHeads, int headKDim, int headVDim, float eps,
    Q4DFlashRestoreBindings *bindings, Q4DFlashRestoreGroup *group);
