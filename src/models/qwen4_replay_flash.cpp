#include "qwen4_replay_internal.h"

#include <random>

namespace q4core {

void FastQ4Replay::prepareFlashSampling(const std::vector<int> &prompt) {
    // Both proposal and verification use the same normalized request settings.
    flashSampling = FlashSampling::GreedyDraft;
    if (config.repetition == 1.f && config.top_k > 1 && config.top_k <= Candidates::width &&
        config.temperature > 0 && std::isfinite(1.f/config.temperature))
        flashSampling = mapped && cutoff < 0 ? FlashSampling::Adaptive : FlashSampling::Rejection;

    // Limit only adaptive, sampled proposals. Include complete vocabulary
    // tiles for the prompt in every language. Verification remains dense.
    if (!useDraftMask()) return;
    coverage = {};
    const size_t words = flashMask.GetBytes() / sizeof(unsigned);
    std::fill_n(hostMask, words, 0u);
    std::fill_n(hostMask, std::min<size_t>(words, 128), ~0u);
    for (int token : prompt) hostMask[token / 512] |= 1u << ((token / 16) % 32);
    hostMask[words-1] = ~0u;
    check(cudaMemcpyAsync(flashMask.cudaData, hostMask, flashMask.GetBytes(),
                          cudaMemcpyHostToDevice, cudaStreamPerThread));
}

void FastQ4Replay::appendFlash(Data &projected, int start, int n) {
    if (n < 1 || n > 8192 || !projected.cudaData || projected.dataType != BFLOAT16 ||
        std::max<size_t>(projected.GetBytes(), projected.expansionBytes) < size_t(n)*10*flashHeads*128*2) fail("invalid DFlash2 projection");
    auto *rows = reinterpret_cast<Q4DFlashAcceptedRow *>(flashInput);
    for (int i=0; i<n; ++i) rows[i]={i,0,start+i,start+i};
    check(cudaMemcpyAsync(flashRows.cudaData,rows,n*sizeof(*rows),cudaMemcpyHostToDevice,cudaStreamPerThread));
    Q4CudaDFlashWriteAcceptedKV(projected,*flashNorm,*flashRope,
        static_cast<const Q4DFlashAcceptedRow *>(flashRows.cudaData),
        static_cast<const Q4DFlashKvView *>(flashViews.cudaData),
        5,n,flashHeads,128,flashEps);
}

float FastQ4Replay::uniformDraw() {
    // Keep the largest representable draw below 1 even for RAND_MAX.
    return std::min(float(rand() / (RAND_MAX + 1.0)), 0x1.fffffep-1f);
}

void FastQ4Replay::collectFlash(const float *logits, fastq4::VerifyFilter filter, int n) {
    if (!fastq4::collectCandidates(logits, reinterpret_cast<const uint8_t *>(device+513), filter,
            n, vocab, static_cast<float *>(samplingRows.cudaData), samplingScratch.cudaData,
            static_cast<Candidates *>(flashCandidates.cudaData), hostCandidates))
        fail("DFlash2 target candidates");
    check(cudaStreamSynchronize(cudaStreamPerThread));
}

int FastQ4Replay::rejectFlash(const float *logits, int n, int *out) {
    fastq4::VerifyFilter filter{{}, config.temperature, config.top_k};
    // Row i is reachable only after accepting the first i proposals.
    bool inside = thinking != nullptr;
    for (int i=0; i<n; ++i) {
        if (i && inside && proposed[i-1] == thinking->close) inside = false;
        filter.mask[i] = (config.force ? 1 : 0) | (inside ? 2 : 0);
    }
    collectFlash(logits, filter, n);
    auto &c = *hostCandidates;
    for (int i=0; i<n; ++i) {
        const int k = c.count[i];
        if (k <= 0 || k > config.top_k) fail("invalid DFlash2 target candidates");
        std::pair<float,int> row[Candidates::width];
        for (int j=0; j<k; ++j) row[j] = {-c.scores[i][j],c.ids[i][j]};
        std::sort(row,row+k);
        for (int j=0; j<k; ++j) c.ids[i][j] = row[j].second;
        c.count[i] = dflash::FilterTopP(k,config.top_p,[&](int j){ return -row[j].first; },c.scores[i]);
        if (!c.count[i]) fail("invalid DFlash2 target distribution");
    }
    const auto *ids = reinterpret_cast<const int *>(flashInput+packetBytes) + drafts;
    const auto *probs = reinterpret_cast<const float *>(ids + drafts*flashTopK);
    return dflash::RejectProposals(n-1,flashTopK,proposed,ids,probs,c.count,c.ids,c.scores,out,uniformDraw);
}

void FastQ4Replay::proposeFlash(int count) {
    const bool adaptive = adaptiveVerification();
    if (!longDraft && !mapped && cutoff < 0 && useFlashRejection() && rounds >= 6 && meanAccepted < 1.6f)
        count = std::min(count, 5);
    ++rounds;
    pending = 0;
    auto stream = cudaStreamPerThread;
    const int start = std::max(0, position - flashWindow + 1);
    auto *views = reinterpret_cast<Q4DFlashKvView *>(flashInput);
    for (int l=0; l<5; ++l) {
        auto &v = views[l];
        v = caches[l];
        v.key = static_cast<unsigned char *>(v.key) + size_t(start)*128*2;
        v.value = static_cast<unsigned char *>(v.value) + size_t(start)*128*2;
        v.tokens = position-start;
    }
    auto *ids = reinterpret_cast<float *>(flashInput + sizeof(caches));
    for (int i=0; i<flashBlock; ++i) {
        ids[i] = i ? flashMaskToken : previousToken;
        ids[i+flashBlock] = position+i;
    }
    Q4DFlashSelection selection{};
    selection.tokens = static_cast<int *>(flashOutput.cudaData);
    selection.candidateIds = selection.tokens + drafts;
    selection.probabilities = reinterpret_cast<float *>(selection.candidateIds + drafts*flashTopK);
    selection.vocab = vocab;
    selection.anchor = previousToken;
    if (useDraftMask() && coverage.useMask())
        selection.tiles = static_cast<const unsigned *>(flashMask.cudaData);
    if (useFlashRejection()) {
        // Sharpen only the proposal. Rejection uses the exact probabilities
        // returned by the selector and the unmodified target temperature.
        const float draftTemp = config.temperature * .8f;
        selection.temperature = adaptive && std::isfinite(1.f / draftTemp) ? draftTemp : config.temperature;
        for (int i=0; i<drafts; ++i) selection.uniforms[i] = uniformDraw();
    } else {
        selection.temperature = threshold > 0.f ? 1.f : 0.f;
        selection.greedyConfidence = threshold > 0.f;
    }
    std::memcpy(ids+2*flashBlock,&selection,sizeof(selection));
    check(cudaMemcpyAsync(flashPacket,flashInput,packetBytes,cudaMemcpyHostToDevice,stream));
    check(cudaGraphLaunch(static_cast<cudaGraphExec_t>(flashExec),stream));
    auto *result = reinterpret_cast<int *>(flashInput+packetBytes);
    check(cudaMemcpyAsync(result,flashOutput.cudaData,flashOutput.GetBytes(),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    auto *probs = reinterpret_cast<float *>(result+drafts*(flashTopK+1));
    auto peak = [&](int i) {
        const float *row = probs + i * flashTopK;
        return *std::max_element(row, row + flashTopK);
    };
    if (longDraft) {
        // Decide causally. A later proposal may depend on an earlier draw.
        for (int i=0; i<count; ++i) draftPeaks[i] = peak(i);
        count = draftWindow.BlockWidth(1, count, [&](int, int i) { return draftPeaks[i]; });
    }
    dflash::VerificationBudget budget;
    for (int i=0; i<count; ++i) {
        if (result[i]<0 || result[i]>=vocab || result[drafts+i*flashTopK]<0) break;
        if (!longDraft && (adaptive ? !budget.extend(i, peak(i)) : peak(i) < threshold)) break;
        proposed[pending++] = result[i];
    }
    tried += pending;
    if (!longDraft && !adaptive && !pending && cutoff < 0) threshold = std::max(0.05f, threshold-0.025f);
}

} // namespace q4core
