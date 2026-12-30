#include "devices/cuda/sampling_api.cuh"
#include "qwen4_replay_internal.h"

#include "devices/cuda/cuda-sampling.h"
#include "utils.h"

namespace q4core {

void FastQ4Replay::checkpoint(bool save) {
    auto *at = static_cast<unsigned char *>(snapshot.cudaData);
    auto transfer = [&](void *live, size_t n) {
        if (save) copy(at, live, n);
        else copy(live, at, n);
        at += n;
    };
    for (auto &v : zeros) transfer(v.first, v.second);
    transfer(history, historyBytes);
    if (drafts && !flash) {
        transfer(target.cudaData, hiddenBytes);
        for (auto &v : draftTails) transfer(v.first, v.second);
    }
    if (save) {
        copy(at, logitSource, vocab * sizeof(float));
        check(cudaStreamSynchronize(cudaStreamPerThread));
    } else logitSource = reinterpret_cast<float *>(at);
}

void FastQ4Replay::clonePrefix(const FastQ4Replay &source) {
    const int rows = source.prefixLength;
    if (!rows || snapshot.GetBytes() != source.snapshot.GetBytes() ||
            pageTables.size() != source.pageTables.size()) fail("incompatible prompt slots");
    for (size_t i=0; i<pageTables.size(); ++i) {
        const auto &dst = *pageTables[i], &src = *source.pageTables[i];
        auto &pool = *dst.pagedKVCacheData;
        const int count = 1 + (rows-1)/pool.pageLen;
        if (&pool != src.pagedKVCacheData || count > int(dst.pageIndex.size()) ||
            count > int(src.pageIndex.size())) fail("invalid prompt pages");
        for (int first=0; first<count;) {
            int end = first+1;
            while (end < count && dst.pageIndex[end] == dst.pageIndex[end-1]+1 &&
                                  src.pageIndex[end] == src.pageIndex[end-1]+1) ++end;
            auto move = [&](Data &storage) {
                const size_t stride = storage.GetBytes()/pool.maxPages;
                auto *ptr = static_cast<unsigned char *>(storage.cudaData);
                copy(ptr + dst.pageIndex[first]*stride, ptr + src.pageIndex[first]*stride, (end-first)*stride);
            };
            move(pool);
            if (pool.auxiliaryPages) move(*pool.auxiliaryPages);
            first = end;
        }
    }
    if (flash) {
        const int start = std::max(0, rows - flashWindow);
        for (int l=0; l<5; ++l) for (int k=0; k<2; ++k)
            for (int h=0; h<flashHeads; ++h) {
                size_t offset = (size_t(h)*flashStride + start*128)*2;
                copy(static_cast<unsigned char *>(flashCache[l][k].cudaData)+offset,
                     static_cast<unsigned char *>(source.flashCache[l][k].cudaData)+offset,
                     size_t(rows-start)*128*2);
            }
    }
    copy(snapshot.cudaData,source.snapshot.cudaData,snapshot.GetBytes());
    prefixLength = rows;
    prefixP1 = source.prefixP1;
    prefixP2 = source.prefixP2;
    std::copy_n(source.prefixIds.begin(),rows,prefixIds.begin());
}

int FastQ4Replay::match(const std::vector<int> &ids) const {
    if (!prefixLength || ids.size() < size_t(prefixLength) ||
        !std::equal(prefixIds.begin(), prefixIds.begin() + prefixLength, ids.begin())) return 0;
    return fastq4::reusePrefill(windows, prefixLength, int(ids.size())) ? prefixLength : 0;
}

FastQ4Replay::~FastQ4Replay() {
    if (hostMask) cudaFreeHost(hostMask);
    if (flashInput) cudaFreeHost(flashInput);
    if (specInput) cudaFreeHost(specInput);
    if (verifyInput) cudaFreeHost(verifyInput);
    if (host) cudaFreeHost(host);
    if (hostIds) cudaFreeHost(hostIds);
    if (device) cudaFree(device);
}

void FastQ4Replay::reset() {
    for (auto &v : zeros) check(cudaMemsetAsync(v.first, 0, v.second, cudaStreamPerThread));
    history = nullptr;
    position = 0;
    for (auto &v : draftTails) check(cudaMemsetAsync(v.first, 0, v.second, cudaStreamPerThread));
    p1 = p2 = m.eosToken;
}

const uint8_t *FastQ4Replay::readRows(const int *tokens, int count) {
    // Hash against a private history. Only committed tokens advance p1/p2.
    if (size_t(count) * m.ngramHeads > pleRows.capacity()) fail("PLE batch size");
    int prev = p1, before = p2;
    pleRows.clear();
    for (int i = 0; i < count; ++i) m.AppendPLEDiskRows(tokens[i], prev, before, pleRows);
    const auto *buf = m.pleDiskReader->ReadReserved(pleRows);
    if (!buf) fail("disk PLE read");
    return buf;
}

void FastQ4Replay::gather(const int *tokens, int count, float *dst) {
    const size_t rows = size_t(count) * m.ngramHeads;
    const size_t stride = m.pleDiskReader->RowBytes();
    const auto *buf = tailRows ? tailRows : readRows(tokens, count);
    if (tailRows) tailRows += rows * stride;
    for (size_t h = 0; h < rows; ++h, buf += stride) {
        if (gguf) gguf(buf, dst, m.ngramHeadDim);
        else if (bf16) {
            for (int i = 0; i < m.ngramHeadDim; ++i) {
                uint16_t bits;
                std::memcpy(&bits, buf+i*2, 2);
                dst[i] = BFloat16BitsToFloat32(bits);
            }
        } else for (int i = 0; i < m.ngramHeadDim; ++i) dst[i] = lookup[buf[i]];
        dst += m.ngramHeadDim;
    }
}

// Row j is only consumed when all j preceding proposals match the target.
// Reconstruct its history without updating the live ring for rejected rows.
int FastQ4Replay::penaltyFactors(int *ids, float *factors, int prefix) const {
    if (config.repetition == 1.f) return 0;
    int n = 0;
    auto add = [&](int token) {
        int j = 0;
        while (j < n && ids[j] != token) ++j;
        if (j == n) { ids[n] = token; factors[n++] = 1.f; }
        factors[j] *= config.repetition;
    };
    for (int i = std::max(0, generated-(64-prefix)); i < generated; ++i) add(last[i%64]);
    for (int i = 0; i < prefix; ++i) add(proposed[i]);
    return n;
}

void FastQ4Replay::sampleDevice(const float *logits, int mask) {
    auto &a = host->sampling;
    a.k = std::clamp(config.top_k, 1, vocab);
    a.temperature = config.temperature > 0 ? config.temperature : 1.f;
    a.p = config.top_p;
    a.seed = (uint64_t(rand()) << 32) | unsigned(rand());
    a.offset = 0;
    const int n = penaltyFactors(a.ids, a.factors, 0);
    auto stream = cudaStreamPerThread;
    auto *params = static_cast<Sampling *>(samplingParams.cudaData);
    auto *row = static_cast<float *>(samplingRows.cudaData);
    check(cudaMemcpyAsync(params, &a, sizeof(a), cudaMemcpyHostToDevice, stream));
    check(fastq4::filterLogitsRows(logits, row, vocab, reinterpret_cast<const uint8_t *>(device+513), mask));
    if (!Q4CudaTopKFirstSamplingToDeviceWithRng(row, row+vocab, &params->temperature,
            &params->k, &params->p, params->ids, params->factors, n, &params->answer,
            &params->token, 1, vocab, &params->seed, &params->offset,
            samplingScratch.cudaData, samplingBytes)) fail("target sampling");
    check(cudaMemcpyAsync(&host->answer, &params->answer, sizeof(int), cudaMemcpyDeviceToHost, stream));
}

void FastQ4Replay::selectToken(const float *logits) {
    logitSource = logits;
    auto stream = cudaStreamPerThread;
    const int mask = (config.force ? 1 : 0) | (thinking ? 2 : 0);
    if (config.top_k == 1 && config.repetition == 1.f) {
        check(fastq4::greedyRows(logits, vocab, device, device+512,
                       reinterpret_cast<const uint8_t *>(device+513), mask));
        check(cudaMemcpyAsync(&host->answer, device+512, sizeof(int), cudaMemcpyDeviceToHost, stream));
    } else sampleDevice(logits, mask);
    check(cudaStreamSynchronize(stream));
    next = host->answer;
    if (next < 0 || next >= vocab) fail("no valid candidate");
}

int FastQ4Replay::launch(const std::vector<int> &ids, const fastq4::Sample &s, const FastQ4Replay *source) {
    if (left || ids.empty() || s.limit <= 0 || ids.size()+s.limit > size_t(m.max_positions) ||
        !std::isfinite(s.temperature) || s.temperature < 0 || !(s.repetition > 0) ||
        !std::isfinite(s.repetition) || !(s.top_p > 0 && s.top_p <= 1))
        return -1;
    for (int token : ids) if (unsigned(token) >= unsigned(vocab)) return -1;
    if (source && source != this) clonePrefix(*source);
    cached = match(ids);
    if (cached) {
        position = cached;
        p1 = prefixP1;
        p2 = prefixP2;
        history = privateHistory.cudaData;
        checkpoint(false);
    } else reset();
    generated = beginReady = endReady = batchedRounds = 0;
    pending = tried = accepted = rounds = committed = 0;
    meanAccepted = 0.f;
    threshold = cutoff < 0 ? 0.2f : cutoff;
    config = s;
    if (s.temperature == 0) config.top_k = 1;
    else if (s.top_k <= 0) config.top_k = vocab;
    if (flash) prepareFlashSampling(ids);
    longDraft = !mapped && cutoff < 0 && drafts > 1 && m.maxBatch == 1 &&
                ids.size() >= 8192 && (!flash || useFlashRejection());
    if (longDraft) {
        draftWindow = {};
        fullDraft = {};
        flrt::draft::WindowPolicy policy;
        policy.initialSlope = flash ? .10 : .05;
        draftWindow.Reset(drafts, 1, policy);
    }
    left = s.limit;
    thinking = m.PromptThinkingMask(ids);
    if (cached && position == ids.size()) selectToken(logitSource);
    replayedPrefillRows = 0;
    if (queued.capacity() && position < ids.size()) {
        // IDs belong to the caller only until launch returns. Allow the
        // next launch to join this batch without waiting for more traffic.
        queued.assign(ids.begin(), ids.end());
        prefixLength = 0;
        return 0;
    }
    runWindows(ids);
    finishTail(ids);
    return 0;
}

void FastQ4Replay::finishTail(const std::vector<int> &ids) {
    // The single submission thread consumes this whole suffix before
    // switching slots. Read it once, even when it spans several small graphs.
    const size_t tail = ids.size() - position;
    if (tail > 1 && tail * m.ngramHeads <= pleRows.capacity())
        tailRows = readRows(ids.data() + position, int(tail));
    while (verifyTail && ids.size() - position > 1) {
        const int n = std::min(int(ids.size()) - position, drafts + 1);
        const int *tokens = ids.data() + position;
        auto &b = runVerification(n, tokens);
        if (!flash) {
            const int valid = promptFeatures(b, n);
            const int next = position+n-valid;
            runDraft(next-1, ids.data()+next, valid, target.cudaData);
        }
        commitVerification(b, n, n, true);
        replayedPrefillRows += n;
        if (position == ids.size()) selectToken(b.logits + (n-1)*vocab);
        else check(cudaStreamSynchronize(cudaStreamPerThread));
    }
    for (size_t i = position; i < ids.size(); ++i) {
        if (drafts && !flash && i)
            runDraft(i - 1, &ids[i], 1, target.cudaData);
        step(ids[i], i+1 == ids.size());
    }
    tailRows = nullptr;
    savePrompt(ids);
}

void FastQ4Replay::finishPrompt(const float *logits) {
    if (remaining()) return;
    selectToken(logits);
    savePrompt(queued);
    queued.clear();
}

void FastQ4Replay::savePrompt(const std::vector<int> &ids) {
    if (!prefixIds.empty() && cached != position) {
        prefixLength = position;
        prefixP1 = p1;
        prefixP2 = p2;
        std::copy(ids.begin(), ids.end(), prefixIds.begin());
        checkpoint(true);
    }
}

int FastQ4Replay::fetch(int *ids, int capacity, int *stats) {
    stats[0] = cached;
    stats[1] = stats[2] = 0;
    if (beginReady < endReady) {
        const int n = std::min(capacity, endReady - beginReady);
        std::copy_n(ready + beginReady, n, ids);
        beginReady += n;
        return n;
    }
    if (!left) {
        if (longDraft)
            fprintf(stderr, "fastq4 %s rounds=%d proposed=%d accepted=%d window=statistical\n",
                    flash ? "DFlash2" : "MTP", rounds, tried, accepted);
        else if (adaptiveVerification())
            fprintf(stderr, "fastq4 DFlash2 rounds=%d proposed=%d accepted=%d window=adaptive\n", rounds, tried, accepted);
        else if (flash)
            fprintf(stderr, "fastq4 DFlash2 rounds=%d proposed=%d accepted=%d threshold=%.3f\n", rounds, tried, accepted, threshold);
        else if (drafts)
            fprintf(stderr, "fastq4 MTP rounds=%d proposed=%d accepted=%d threshold=%.3f batched=%d\n", rounds, tried, accepted, threshold, batchedRounds);
        return -1;
    }
    if (generated) {
        if (drafts) {
            if (!committed) { shifted[0] = previousToken; committed = 1; }
            const int count = std::min({left, capacity, drafts+1}) - 1;
            if (count) {
                if (flash) proposeFlash(count);
                else propose(count);
                if (pending) return verify(ids, pending+1);
            } else if (!flash) runDraft(position-committed, shifted, committed, target.cudaData);
            committed = 0;
        }
        step(previousToken, true);
    }
    return emit(ids) ? 1 : -1;
}

int FastQ4Replay::firstWindow() const {
    if (position || queued.empty()) return 0;
    for (auto &w : windows)
        if (!w->start && w->rows <= remaining()) return w->rows;
    return 0;
}

bool FastQ4Replay::replayGroup() {
    // A grouped graph owns a fixed set of KV addresses. The total lengths
    // can differ as long as each request selected the same first window.
    if (packed.empty()) return false;
    const int rows = firstWindow();
    if (!rows) return false;
    for (auto *s : peers) if (s->firstWindow() != rows) return false;
    for (auto &w : packed) {
        if (w->rows != rows) continue;
        for (auto *s : peers) s->uploadPrompt(s->queued, *w);
        check(cudaGraphLaunch(w->exec, cudaStreamPerThread));
        flrt::paths::replay(w->paths);
        for (auto *s : peers) {
            s->position = s->replayedPrefillRows = w->rows;
            s->history = s->promptHistory;
            s->finishPrompt(static_cast<const float *>(s->promptLogits.cudaData));
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;
}

void FastQ4Replay::runWindows(const std::vector<int> &ids) {
    fastq4::walkPrefill(windows, position, int(ids.size()), [&](const Window &w) {
        if (position && history != promptHistory) copy(promptHistory, history, historyBytes);
        if (drafts && !flash && w.start) runDraft(w.start-1, &ids[w.start], 1, target.cudaData);
        prefill(ids, w);
        replayedPrefillRows += w.rows;
    });
}

void FastQ4Replay::uploadPrompt(const std::vector<int> &ids, const Window &w) {
    auto stream = cudaStreamPerThread;
    if (!position) check(cudaMemsetAsync(promptHistory, 0, historyBytes, stream));
    if (hostPinnedIds) {
        hostPinnedIds[0] = p1;
        hostPinnedIds[1] = p2;
    }
    for (int i = 0; i < w.rows; ++i) {
        const int id = ids[w.start + i];
        if (id < 0 || id >= vocab) fail("prefill token");
        hostIds[i] = id;
        if (hostPinnedIds) hostPinnedIds[2 + i] = id;
    }
    check(cudaMemcpyAsync(inputIds.cudaData, hostIds, size_t(w.rows)*sizeof(float), cudaMemcpyHostToDevice, stream));
    if (hostPinnedIds) {
        check(cudaMemcpyAsync(pinnedIds.cudaData, hostPinnedIds, size_t(w.rows + 2)*sizeof(int),
                              cudaMemcpyHostToDevice, stream));
    } else {
        gather(ids.data() + w.start, w.rows, hostPle);
        check(cudaMemcpyAsync(ple.cudaData, hostPle, size_t(w.rows)*m.pleEmbedDim*sizeof(float),
                              cudaMemcpyHostToDevice, stream));
    }
    // Only the final two tokens can enter the next window's n-gram.
    for (int i = std::max(0, w.rows - 2); i < w.rows; ++i)
        AdvancePLEHistory(ids[w.start + i], m.eosToken, p1, p2);
}

void FastQ4Replay::prefill(const std::vector<int> &ids, const Window &w) {
    auto stream = cudaStreamPerThread;
    uploadPrompt(ids,w);
    check(cudaGraphLaunch(w.exec, stream));
    flrt::paths::replay(w.paths);
    if (flash) appendFlash(flashKv,position,w.rows);
    position += w.rows;
    history = promptHistory;
    if (position == ids.size()) selectToken(static_cast<const float *>(promptLogits.cudaData));
    else check(cudaStreamSynchronize(stream));
}

} // namespace q4core

namespace fastq4 {
// One submission thread owns the per-thread CUDA stream. Handles can be
// interleaved, but a caller cannot fetch from a slot after it was recycled.
class ReplaySlots final : public Replay {
    using Slot = q4core::FastQ4Replay;
    std::vector<std::unique_ptr<Slot>> slots;
    Slot::Batch batch;
    Slot *bound = nullptr;
    int nextHandle = 0;
    Slot *lastLaunch = nullptr;
    int64_t proposed = 0, accepted = 0, rows = 0, lastBatch = -1;
    Slot *find(int h) {
        if (h >= 0) for (auto &p : slots) if (p->handle == h) return p.get();
        return nullptr;
    }
    void bind(Slot *s) {
        if (bound != s) s->bind();
        bound = s;
    }
    void flush(Slot &s) {
        for (auto &p : slots) if (!p->queued.empty() && p->replayGroup()) ++batchReplays;
        for (auto &p : slots) if (!p->queued.empty()) {
            p->runWindows(p->queued);
            if (!p->remaining()) {
                p->savePrompt(p->queued);
                p->queued.clear();
            }
        }
        while (!s.queued.empty()) {
            if (batch.prefill(s, slots)) {
                ++batchReplays;
                continue;
            }
            bind(&s);
            s.finishTail(s.queued);
            s.queued.clear();
        }
        if (lastLaunch) replayedPrefillRows = lastLaunch->replayedPrefillRows;
    }
public:
    ReplaySlots(q4core::Qwen4ExpModel &m, int rows, int chunk, int count, bool prefix,
                int drafts, float threshold, PrefillPlan plan, uint64_t keepFree) {
        if (int64_t(m.max_positions) * count > m.tokensLimit)
            throw std::runtime_error("insufficient strict KV pool for batch times context");
        // Groups execute serially on one stream. Share only input staging
        // across groups, never between peers of the same captured graph.
        for (int i = 0; i < count; ++i) {
            auto *shared = i >= prefillGroupSize && drafts >= 0 && !slots.front()->mapped
                ? slots[i % prefillGroupSize].get() : nullptr;
            slots.emplace_back(new Slot(m, rows, chunk, count > 1, prefix, drafts, threshold, plan, shared, keepFree));
        }
        if (drafts >= 0 && count > 1) batch.prepare(*slots.front(), count);
        if (drafts >= 0 && count > 1 && !slots.front()->mapped) {
            // Discard unpinned warmup buffers before measuring the space
            // left for optional grouped graphs. All slot graphs are live.
            if (count > 16) Q4CudaReleaseIdleCachedBuffers(0);
            for (int base=0; base+1<count; base+=prefillGroupSize) {
                std::vector<Slot *> group;
                for (int i=base; i<std::min(base+prefillGroupSize,count); ++i) group.push_back(slots[i].get());
                slots[base]->prepareGroup(group, keepFree);
            }
        }
    }
    int launch(const std::vector<int> &ids, const Sample &cfg) override {
        Slot *s = nullptr, *source = nullptr;
        // Rejection at capacity must not flush a queued prefix.
        if (std::none_of(slots.begin(), slots.end(), [](const auto &p) { return p->handle < 0; })) return -1;
        // A pending prompt must be published before looking for a prefix
        // to fork. Flushing it may also complete other slots in the batch.
        for (auto &p : slots) {
            if (!p->prefixIds.empty() && !p->queued.empty() && ids.size() >= p->queued.size() &&
                std::equal(p->queued.begin(), p->queued.end(), ids.begin())) flush(*p);
        }
        int best = 0, local = -1;
        for (auto &p : slots) {
            const int matched = p->match(ids);
            if (matched > best) { source = p.get(); best = matched; }
            if (p->handle < 0 && (matched > local ||
                    (matched == local && s && p->prefixLength < s->prefixLength))) {
                s = p.get();
                local = matched;
            }
        }
        if (!s) return -1;
        bind(s);
        if (s->launch(ids, cfg, best > local ? source : nullptr) < 0) return -1;
        replayedPrefillRows = s->replayedPrefillRows;
        while (find(nextHandle)) nextHandle = nextHandle == INT_MAX ? 0 : nextHandle + 1;
        lastLaunch = s;
        s->handle = nextHandle;
        nextHandle = nextHandle == INT_MAX ? 0 : nextHandle + 1;
        return s->handle;
    }
    int fetch(int h, int *out, int capacity, int *stats) override {
        Slot *s = find(h);
        if (!s) return -1;
        if (!s->queued.empty()) flush(*s);
        if (s->needsStep()) {
            batch.advance(*s, slots);
            if (s->needsStep()) { bind(s); lastBatch = 1; }
            else { ++batchReplays; lastBatch = int(batch.active.size()); }
        }
        int n = s->fetch(out, capacity, stats);
        if (n < 0) cancel(h);
        return n;
    }
    // Serialized with launch/fetch/cancel by the strict inference channel.
    void metrics(fhv1::Sample &out) const noexcept override {
        out.batchReplays = batchReplays;
        out.prefillRows = rows;
        out.lastBatch = lastBatch;
        out.proposed = proposed;
        out.accepted = accepted;
        out.active = out.retained = 0;
        for (const auto &s : slots) {
            if (s->handle < 0) {
                out.retained += s->prefixLength;
                continue;
            }
            out.active += s->position;
            out.proposed += s->tried;
            out.accepted += s->accepted;
            out.prefillRows += s->replayedPrefillRows;
        }
    }
    void cancel(int h) override {
        if (Slot *s = find(h)) {
            s->queued.clear();
            s->left = 0;
            proposed += s->tried;
            accepted += s->accepted;
            rows += s->replayedPrefillRows;
            s->handle = -1;
        }
    }
};
std::unique_ptr<Replay> prepareReplay(q4core::Qwen4ExpModel &m, int rows, int chunk, int count, bool prefix,
                                      int drafts, float threshold, PrefillPlan plan, uint64_t keepFree) {
    return std::make_unique<ReplaySlots>(m, rows, chunk, count, prefix, drafts, threshold, plan, keepFree);
}
}
