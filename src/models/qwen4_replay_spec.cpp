#include "devices/cuda/gdn_api.cuh"
#include "qwen4_replay_internal.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include <chrono>

namespace q4core {

static double replayTimeMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const FastQ4Replay::Draft &FastQ4Replay::runDraft(int start, const int *tokens, int n, const void *features) {
    bool full = n > 1 || drafts == 1;
    int rows = full ? drafts+1 : 1;
    auto *b = &draftGraph[full][!qwen4::QsaFitsIndexBudget(start, rows, m.indexerBudget)];
    if (!b->g) b = &draftGraph[full][b == &draftGraph[full][0]];
    SpecInput &in = *specInput;
    for (int i=0; i<rows; ++i) {
        in.tokens[i] = tokens[std::min(i,n-1)];
        in.positions[i] = start + std::min(i,n-1);
    }
    in.meta[0] = start;
    in.meta[1] = n;
    auto upload = [](void *to, const void *from, size_t bytes) {
        check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
    };
    copy(b->hidden, features, hiddenBytes*n);
    for (int i=n; i<rows; ++i)
        copy(static_cast<unsigned char *>(b->hidden)+i*hiddenBytes,
             static_cast<const unsigned char *>(features)+(n-1)*hiddenBytes, hiddenBytes);
    copy(b->descriptor, b->table.cudaData, b->table.GetBytes());
    upload(b->tokens, in.tokens, rows*sizeof(float));
    upload(b->positions, in.positions, rows*sizeof(float));
    upload(b->meta, in.meta, sizeof(in.meta));
    b->replay();
    return *b;
}

void FastQ4Replay::saveTail(bool save) {
    auto *at = static_cast<unsigned char *>(tailSnapshot.cudaData);
    for (auto &v : draftTails) {
        if (save) copy(at, v.first, v.second);
        else copy(v.first, at, v.second);
        at += v.second;
    }
}

void FastQ4Replay::propose(int count) {
    pending = 0;
    ++rounds;
    // A short draft head emits row indices. Evaluate confidence in that
    // distribution, then feed full vocabulary IDs to both graphs.
    const auto &ids = m.mtpDraftSubsetIds;
    const int draftVocab = ids.empty() ? vocab : int(ids.size());
    auto *source = target.cudaData;
    const bool full = longDraft && fullDraft.active();
    const bool measure = !full && (longDraft || threshold > 0.f);
    if (longDraft && !full) draftWindow.BeginSequence(1, replayTimeMs());
    for (int i = 0; i < count; ++i) {
        const auto &output = i ? runDraft(position - 1 + i, proposed+i-1, 1, source)
                               : runDraft(position-committed, shifted, committed, source);
        if (!i) saveTail(true);
        auto *logits = output.logits;
        check(fastq4::greedyRows(logits, draftVocab, device, device+512, reinterpret_cast<const uint8_t *>(device+513), 0));
        check(cudaMemcpyAsync(&host->answer, device+512, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        if (measure) {
            check(fastq4::confidenceRows(logits, draftVocab, device+512, reinterpret_cast<float *>(device)));
            check(cudaMemcpyAsync(&verifyInput->peak, device, sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
        if (host->answer < 0 || host->answer >= draftVocab) fail("invalid draft");
        bool finish = false;
        if (longDraft && !full) {
            using Action = decltype(draftWindow)::Action;
            draftPeaks[i] = verifyInput->peak;
            const auto action = draftWindow.Step(i, &draftPeaks[i], replayTimeMs(), count);
            if (action == Action::Discard) break;
            finish = action == Action::Finish;
        } else if (measure && verifyInput->peak < threshold) {
            if (!i && cutoff < 0) threshold = std::max(0.05f, threshold-0.025f);
            break;
        }
        proposed[pending++] = ids.empty() ? host->answer : ids[host->answer];
        if (finish) break;
        source = output.finalHidden;
    }
    tried += pending;
    saveTail(false);
}

bool FastQ4Replay::emit(int *dst) {
    if (!config.force && (blocked[next] & 1)) { left=0; return false; }
    if (thinking && next == thinking->close) thinking = nullptr;
    if (useDraftMask()) coverage.observe(hostMask[next / 512] & (1u << ((next / 16) % 32)));
    last[generated++ % 64] = previousToken = *dst = next;
    --left;
    return true;
}

FastQ4Replay::Verification &FastQ4Replay::runVerification(int n, const int *prompt) {
    const bool indexed = !qwen4::QsaFitsIndexBudget(position, n, m.indexerBudget);
    auto &b = verifyGraph[n][indexed].g ? verifyGraph[n][indexed] : verifyGraph[n][!indexed];
    copy(b.descriptor,b.table.cudaData,b.table.GetBytes());
    stageVerification(b, n, prompt);
    b.replay();
    if (!prompt) flrt::paths::verification(n, true);
    return b;
}

void FastQ4Replay::stageVerification(Verification &b, int n, const int *prompt) {
    auto &in = *verifyInput;
    auto stream = cudaStreamPerThread;
    auto upload = [stream](void *to, const void *from, size_t bytes) {
        check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream));
    };
    in.history[0] = p1;
    in.history[1] = p2;
    for (int i=0; i<n; ++i) {
        in.ids[i] = prompt ? prompt[i] : (i ? proposed[i-1] : previousToken);
        in.pos[i] = position+i;
    }
    in.meta[0]=position;
    in.meta[1]=n;
    if (!history) {
        if (!prompt) fail("missing verification history");
        history = privateHistory.cudaData;
        check(cudaMemsetAsync(history, 0, historyBytes, stream));
    }
    copy(historyBackup.cudaData, history, historyBytes);
    copy(b.historyIn, history, historyBytes);
    // A short prompt tail commits every row, but the convolution still
    // reads the preceding taps from its checkpoint. No QSA rollback here.
    auto checkpoint = b.layout;
    if (prompt) {
        if (b.updates.empty() || n >= b.updates.front().kernel) checkpoint.conv = 0;
        checkpoint.tails = 0;
    }
    if ((checkpoint.conv || checkpoint.tails) && !fastq4::saveVerifyState(checkpoint))
        fail("verification checkpoint");
    upload(b.tokens,in.ids,n*sizeof(int));
    upload(b.positions,in.pos,n*sizeof(float));
    upload(b.meta,in.meta,sizeof(in.meta));
    if (b.historyIds) upload(b.historyIds,in.history,sizeof(in.history));
    else {
        gather(in.ids, n, reinterpret_cast<float *>(verifyInput+1));
        upload(b.ple->cudaData, verifyInput+1, b.ple->GetBytes());
    }
}

// The draft KV trails the target by one row. Join the previous window's
// last hidden state to all but the last target row of this window.
int FastQ4Replay::promptFeatures(Verification &b, int n) {
    const int bridge = position != 0;
    copy(static_cast<unsigned char *>(target.cudaData) + bridge*hiddenBytes, b.residual, (n-1)*hiddenBytes);
    return n-1+bridge;
}

void FastQ4Replay::commitVerification(Verification &b, int rows, int evaluated, bool prompt) {
    Q4CudaQwen4LaunchLinearUpdates(b.updates, rows, nullptr, 0);
    // Complete QSA groups have already been published by verification.
    if (rows < evaluated && !fastq4::repairVerifyTail(b.layout, position, rows))
        fail("verification tail repair");
    auto *dst = static_cast<unsigned char *>(privateHistory.cudaData);
    const size_t added = std::min(historyBytes, hiddenBytes * rows);
    const size_t kept = historyBytes - added;
    if (kept) copy(dst, static_cast<unsigned char *>(historyBackup.cudaData) + added, kept);
    auto *norm = static_cast<unsigned char *>(b.normalized);
    copy(dst + kept, norm + hiddenBytes * rows - added, added);
    history = dst;
    if (flash) appendFlash(*b.flashProjection, position, rows);
    else if (prompt) copy(target.cudaData, static_cast<unsigned char *>(b.residual)+(rows-1)*hiddenBytes, hiddenBytes);
    else copy(target.cudaData, b.residual, rows * hiddenBytes);
    for (int i = 0; i < rows; ++i) AdvancePLEHistory(verifyInput->ids[i], m.eosToken, p1, p2);
    position += rows;
}

int FastQ4Replay::verify(int *out, int n) {
    const double start = longDraft ? replayTimeMs() : 0;
    auto &b = runVerification(n, nullptr);
    const int result = finishVerification(b, out, n, n);
    check(cudaStreamSynchronize(cudaStreamPerThread));
    if (longDraft && left) draftWindow.ObserveTime(n-1, replayTimeMs()-start);
    return result;
}

int FastQ4Replay::finishVerification(Verification &b, int *out, int n, int evaluated, const int *samples) {
    int matched = 0;
    committed = 0;
    const auto *logits = b.logits;
    const int acceptedPrefix = useFlashRejection() ? rejectFlash(logits,n,shifted) : -1;
    for (int i=0; i<n; ++i) {
        if (acceptedPrefix >= 0) next = shifted[i];
        else if (samples) {
            next = samples[i];
            if (next < 0 || next >= vocab) fail("invalid batch sample");
        } else selectToken(logits+i*vocab);
        if (!emit(out+i)) break;
        shifted[committed++] = next;
        if (acceptedPrefix >= 0 ? i == acceptedPrefix : (i+1 == n || next != proposed[i])) break;
        ++matched;
    }
    accepted += matched;
    if (longDraft) {
        if (left && !fullDraft.active()) draftWindow.ObservePrefix(draftPeaks, n-1, matched);
        if (!flash) fullDraft.observe(drafts, matched);
    } else if ((n > 1 || flash) && cutoff < 0 && !adaptiveVerification()) {
        if (acceptedPrefix >= 0)
            meanAccepted += (matched-meanAccepted) / std::min(rounds, 8);
        threshold = std::clamp(threshold +
                (matched == n-1 ? -0.025f : matched == 0 ? 0.025f : 0.f), 0.05f, 0.7f);
    }
    if (left) commitVerification(b, committed, evaluated);
    return committed ? committed : -1;
}

} // namespace q4core
