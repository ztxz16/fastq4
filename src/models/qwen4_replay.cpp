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
    return prefixLength && ids.size() >= size_t(prefixLength) &&
        std::equal(prefixIds.begin(), prefixIds.begin() + prefixLength, ids.begin()) ? prefixLength : 0;
}

FastQ4Replay::~FastQ4Replay() {
    for (auto &p : parts) fastq4::io::closeRead(p.fd);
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

void FastQ4Replay::gather(int token, float *dst, int prev, int before, std::vector<uint8_t> &buf) {
    const int shifted[] = {token, prev, before};
    for (int h = 0; h < m.ngramHeads; ++h) {
        int64_t index = m.PLEHashRow(shifted, h);
        auto it = std::upper_bound(parts.begin(), parts.end(), index,
            [](int64_t i, const Part &p) { return i < p.end; });
        if (index < 0 || it == parts.end()) fail("PLE index");
        if (it != parts.begin()) index -= (it-1)->end;
        size_t done = 0;
        while (done < buf.size()) {
            auto n = fastq4::io::readAt(it->fd, buf.data()+done, buf.size()-done,
                              it->offset + index*buf.size()+done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("short PLE read");
            done += n;
        }
        if (gguf) gguf(buf.data(), dst, m.ngramHeadDim);
        else if (bf16) {
            for (int i = 0; i < m.ngramHeadDim; ++i) {
                uint16_t bits;
                std::memcpy(&bits, buf.data()+i*2, 2);
                dst[i] = BFloat16BitsToFloat32(bits);
            }
        } else for (int i = 0; i < m.ngramHeadDim; ++i) dst[i] = lookup[buf[i]];
        dst += m.ngramHeadDim;
    }
}

void FastQ4Replay::sampleDevice(const float *logits, int mask) {
    auto &a = host->sampling;
    a.k = std::clamp(config.top_k, 1, vocab);
    a.temperature = config.temperature > 0 ? config.temperature : 1.f;
    a.p = config.top_p;
    a.seed = (uint64_t(rand()) << 32) | unsigned(rand());
    a.offset = 0;
    int n = 0;
    if (config.repetition != 1.f) {
        for (int i = 0; i < std::min(64, generated); ++i) {
            int j = 0;
            while (j < n && a.ids[j] != last[i]) ++j;
            if (j == n) { a.ids[n] = last[i]; a.factors[n++] = 1.f; }
            a.factors[j] *= config.repetition;
        }
    }
    auto stream = cudaStreamPerThread;
    auto *params = static_cast<Sampling *>(samplingParams.cudaData);
    auto *row = static_cast<float *>(samplingRows.cudaData);
    check(cudaMemcpyAsync(params, &a, sizeof(a), cudaMemcpyHostToDevice, stream));
    check(fastq4Filter(logits, row, vocab, reinterpret_cast<const uint8_t *>(device+513), mask));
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
        check(fastq4Greedy(logits, vocab, device, device+512,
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
    generated = 0;
    pending = tried = accepted = rounds = committed = 0;
    meanAccepted = 0.f;
    threshold = cutoff < 0 ? 0.2f : cutoff;
    config = s;
    if (s.temperature == 0) config.top_k = 1;
    else if (s.top_k <= 0) config.top_k = vocab;
    if (flash) prepareFlashSampling(ids);
    left = s.limit;
    thinking = m.PromptThinkingMask(ids);
    if (cached && position == ids.size()) selectToken(logitSource);
    for (auto &w : windows) {
        if (w->start != position) continue;
        if (w->start + w->rows > ids.size()) continue;
        if (position && history != promptHistory) copy(promptHistory, history, historyBytes);
        if (drafts && !flash && w->start) runDraft(w->start-1, &ids[w->start], 1, target.cudaData);
        prefill(ids, *w);
    }
    while (verifyTail && ids.size() - position > 1) {
        const int n = std::min(int(ids.size()) - position, drafts + 1);
        auto &b = runVerification(n, ids.data() + position);
        commitVerification(b, n, n);
        if (position == ids.size())
            selectToken(b.logits + (n - 1) * vocab);
    }
    replayedPrefillRows = position - cached;
    for (size_t i = position; i < ids.size(); ++i) {
        if (drafts && !flash && i)
            runDraft(i - 1, &ids[i], 1, target.cudaData);
        step(ids[i], i+1 == ids.size());
    }
    if (!prefixIds.empty() && cached != position) {
        prefixLength = position;
        prefixP1 = p1;
        prefixP2 = p2;
        std::copy(ids.begin(), ids.end(), prefixIds.begin());
        checkpoint(true);
    }
    return 0;
}

int FastQ4Replay::fetch(int *ids, int capacity, int *stats) {
    stats[0] = cached;
    stats[1] = stats[2] = 0;
    if (!left) {
        if (adaptiveVerification())
            fprintf(stderr, "fastq4 DFlash2 rounds=%d proposed=%d accepted=%d window=adaptive\n", rounds, tried, accepted);
        else if (drafts)
            fprintf(stderr, "fastq4 %s rounds=%d proposed=%d accepted=%d threshold=%.3f\n", flash ? "DFlash2" : "MTP", rounds, tried, accepted, threshold);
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

void FastQ4Replay::prefill(const std::vector<int> &ids, const Window &w) {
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
        AdvancePLEHistory(id, m.eosToken, p1, p2);
    }
    check(cudaMemcpyAsync(inputIds.cudaData, hostIds, size_t(w.rows)*sizeof(float), cudaMemcpyHostToDevice, stream));
    if (hostPinnedIds) {
        check(cudaMemcpyAsync(pinnedIds.cudaData, hostPinnedIds, size_t(w.rows + 2)*sizeof(int),
                              cudaMemcpyHostToDevice, stream));
    } else {
        const int workers = std::min(int(readers.size()), (w.rows + 31) / 32);
        for (int i = 0; i < workers; ++i) {
            auto &task = readers[i];
            task.offset = w.start;
            task.start = w.start + w.rows * i / workers;
            task.end = w.start + w.rows * (i + 1) / workers;
            task.ids = ids.data();
            if (i + 1 == workers) task.Run();
            else pool->PushOp(i, &task);
        }
        for (int i = 0; i + 1 < workers; ++i) pool->Wait(i);
        check(cudaMemcpyAsync(ple.cudaData, hostPle, size_t(w.rows)*m.pleEmbedDim*sizeof(float),
                              cudaMemcpyHostToDevice, stream));
    }
    check(cudaGraphLaunch(w.exec, stream));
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
    Slot *bound = nullptr;
    int nextHandle = 0;
    Slot *find(int h) {
        if (h >= 0) for (auto &p : slots) if (p->handle == h) return p.get();
        return nullptr;
    }
    void bind(Slot *s) {
        if (bound != s) s->bind();
        bound = s;
    }
public:
    ReplaySlots(q4core::Qwen4ExpModel &m, int rows, int chunk, int count, bool prefix, int drafts, float threshold, fastq4::PrefillPlan plan) {
        if (int64_t(m.max_positions) * count > m.tokensLimit)
            throw std::runtime_error("insufficient strict KV pool for batch times context");
        for (int i = 0; i < count; ++i)
            slots.emplace_back(new Slot(m, rows, chunk, count > 1, prefix, drafts, threshold, plan));
    }
    int launch(const std::vector<int> &ids, const Sample &cfg) override {
        Slot *s = nullptr, *source = nullptr;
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
        s->handle = nextHandle;
        nextHandle = nextHandle == INT_MAX ? 0 : nextHandle + 1;
        return s->handle;
    }
    int fetch(int h, int *out, int capacity, int *stats) override {
        Slot *s = find(h);
        if (!s) return -1;
        bind(s);
        int n = s->fetch(out, capacity, stats);
        if (n < 0) cancel(h);
        return n;
    }
    void cancel(int h) override {
        if (Slot *s = find(h)) {
            s->left = 0;
            s->handle = -1;
        }
    }
};
std::unique_ptr<Replay> prepareReplay(q4core::Qwen4ExpModel &m, int rows, int chunk, int count, bool prefix, int drafts, float threshold, fastq4::PrefillPlan plan) {
    return std::make_unique<ReplaySlots>(m, rows, chunk, count, prefix, drafts, threshold, plan);
}
}
