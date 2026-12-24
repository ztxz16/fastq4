#include "qwen4_exp_batch_state.h"
#include "qwen4_replay_internal.h"

namespace q4core {

FastQ4Replay::Batch::~Batch() {
    if (entries) cudaFreeHost(entries);
    if (hostParams) cudaFreeHost(hostParams);
}

void FastQ4Replay::Batch::prepare(FastQ4Replay &first, int count) {
    auto &m = first.m;
    const int width = first.drafts + 1;
    auto &graphs = m.servingBatchState->graphs;
    int capacity = 0;
    // LRU lookup and shape validation both happen before the allocator seal.
    // Never admit a graph with direct references to a warmup request.
    auto compatible = [&](Graph &g, bool draft, int batch, int n) {
        const size_t rows = size_t(batch)*n;
        const size_t bytes = draft ? qwen4::BatchQsaPackBytes(batch) : g.indirectSpecTotalBytes;
        if (!g.CanReplay() || g.HasSplitPleGraph() || g.staged || !g.indirectVerify ||
            !g.indirectSpecUpload.host || g.indirectSpecUpload.hostBytes < bytes ||
            g.indirectSpecUpload.storage.GetBytes() < bytes || g.requests.size() != size_t(batch) ||
            g.tokenUpload.storage.GetBytes() != rows*sizeof(int) ||
            g.logits.dataType != FLOAT32 || g.inGraphTopKBounded) return false;
        for (const auto &req : g.requests)
            if (req->rows != n || !req->attention.positionIds.cudaData ||
                req->attention.decodeMeta.GetBytes() < 2*sizeof(int)) return false;
        if (draft) {
            const size_t vocab = m.mtpDraftSubsetIds.empty() ? first.vocab : m.mtpDraftSubsetIds.size();
            return g.QsaPackDevice(m.block_cnt) && g.hidden.GetBytes() == rows*first.hiddenBytes &&
                   g.finalHidden.GetBytes() == batch*first.hiddenBytes && g.logits.GetBytes() == batch*vocab*sizeof(float);
        }
        if (!g.residentExec || g.usePackedDiskPle || g.indirectSpecIsDecode != (n == 1) ||
            g.logits.GetBytes() != rows*first.vocab*sizeof(float) || g.usePinnedPle != first.graphs[0]->usePinnedPle ||
            (g.usePinnedPle && g.pleHistoryUpload.storage.GetBytes() < batch*2*sizeof(int))) return false;
        for (int l=0; l<m.block_cnt; ++l) {
            if (m.IsLinearAttentionLayer(l)) {
                if (!g.ConvSpecDevice(l) || !g.GdnSpecDevice(l)) return false;
            } else if (!g.QsaPackDevice(l)) return false;
        }
        for (auto &req : g.requests) {
            if (req->pleConvHistoryIn.GetBytes() != first.historyBytes) return false;
            if (n == 1) {
                if (!g.pleHistoryInPlace && req->pleConvHistoryOut.GetBytes() != first.historyBytes) return false;
                continue;
            }
            auto &v = req->attention.verification;
            if (v.pleNormalized.GetBytes() != n*first.hiddenBytes ||
                (!g.usePinnedPle && req->ple.GetBytes() != n*m.pleEmbedDim*sizeof(float))) return false;
            for (int l=0; l<m.block_cnt; ++l) if (m.IsLinearAttentionLayer(l)) {
                auto &upd = v.linearUpdates.at(l);
                if (!upd.cudaData && !Qwen4PrepareDecodeGraphWorkspace(upd, FLOAT32, {1,n,m.num_v_heads,257}, 0))
                    fail("batch GDN update");
            }
        }
        if (n == 1) return g.pleEmbeddings.GetBytes() == rows*m.pleEmbedDim*sizeof(float) &&
                           g.decodeUpload.storage.GetBytes() >= rows*sizeof(Input::packet);
        return g.LayerScratch(m.block_cnt-1).residual.GetBytes() == rows*first.hiddenBytes;
    };
    for (auto &[phase, shapes] : graphs) {
        const bool draft = phase == 0;
        if (phase != -1 && !(draft && first.drafts)) continue;
        for (auto &[key, entry] : shapes) {
            if (!Model::RequestBatchState::IsIndirect(key) || key[1] < 2 || key[1] > size_t(count) ||
                key[2] < (!draft && first.drafts ? 2u : 1u) || key[2] > size_t(width)) continue;
            const int batch = int(key[1]), n = int(key[2]);
            for (int indexed = 0; indexed <= 1; ++indexed) {
                for (auto &p : entry.graphs[!indexed]) {
                    if (!p || !compatible(*p, draft, batch, n)) continue;
                    capacity = std::max(capacity, batch);
                    if (int(plans.size()) <= batch) plans.resize(batch+1);
                    auto &plan = plans[batch];
                    (draft ? plan.draft : plan.verify)[n].graph[indexed] = p.get();
                    break;
                }
            }
        }
    }
    if (!capacity) return;
    active.reserve(capacity);
    if (first.drafts) {
        lanes.resize(capacity);
        for (auto &lane : lanes) lane.updates.reserve(m.block_cnt);
        const size_t bytes = size_t(capacity)*m.block_cnt*sizeof(*entries);
        reserveBytes(deviceEntries, bytes);
        check(cudaMallocHost(&entries, bytes));
    }
    const int rows = capacity*width;
    const size_t paramBytes = size_t(rows)*(2*sizeof(uint64_t) + (3+64)*(sizeof(float)+sizeof(int)));
    reserveBytes(params, paramBytes);
    check(cudaMallocHost(&hostParams, paramBytes));
    std::memset(hostParams, 0, paramBytes);
    scratchBytes = std::max({Q4CudaTopKFirstSamplingWorkspaceBytes(rows),
        Q4CudaSamplingSoftmaxWorkspaceSize(rows, first.vocab), size_t(rows)*2048});
    reserveBytes(scratch, scratchBytes);
}

static void upload(void *dst, const void *src, size_t bytes) {
    FastQ4Replay::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
}

void FastQ4Replay::Batch::stage(Graph &g, int i, int n) {
    auto &s = *active[i];
    auto &m = s.m;
    auto &b = lanes[i];
    const int start = i*n;
    auto &a = *g.requests[i];
    auto &v = a.attention.verification;
    auto *table = static_cast<unsigned char *>(g.indirectSpecUpload.host);
    auto *states = entries + i*m.block_cnt;
    b.bind(g, i);
    b.tokens = static_cast<int *>(b.tokens) + start;
    b.logits += size_t(start)*s.vocab;
    b.residual = static_cast<unsigned char *>(g.LayerScratch(m.block_cnt-1).residual.cudaData) + start*s.hiddenBytes;
    b.historyIn = a.pleConvHistoryIn.cudaData;
    b.historyIds = g.usePinnedPle ? static_cast<int *>(g.pleHistoryUpload.storage.cudaData) + 2*i : nullptr;
    b.ple = &a.ple;
    b.normalized = v.pleNormalized.cudaData;
    // The GDN commit plan is slot-specific except for the graph's row captures.
    const auto &single = s.verifyGraph[n][0].g ? s.verifyGraph[n][0] : s.verifyGraph[n][1];
    b.layout = single.layout;
    b.layout.positions = static_cast<const float *>(b.positions);
    b.layout.entries = static_cast<fastq4::VerifyState *>(deviceEntries.cudaData) + i*m.block_cnt;
    b.updates.clear();
    int tail = b.layout.conv;
    auto *backup = static_cast<unsigned char *>(s.tailBackup.cudaData);
    for (int l=0; l<m.block_cnt; ++l) {
        auto &kv = s.cache[l];
        if (!m.IsLinearAttentionLayer(l)) {
            auto r = s.qsaRow(g, i, l, kv.first, kv.second, *s.request);
            qwen4::WriteBatchQsaRow(table+g.qsaPackOffsets[l], i, r, start);
            states[tail++] = {r.tailKeys->cudaData, backup, r.tailPositions->cudaData, r.rawKeyCapture->cudaData};
            backup += m.indexerCompressRatio * (m.indexerHeadDim+1)*sizeof(float);
            continue;
        }
        auto &conv = v.linearConvInputs.at(l);
        auto &upd = v.linearUpdates.at(l);
        qwen4::WriteBatchGdnRow(table+g.convSpecOffsets[l], table+g.gdnSpecOffsets[l], i,
            {&kv.first,&conv,start,n}, {&kv.second,nullptr,&upd,&v.linearAlphas.at(l),&v.linearBetas.at(l),start,n});
        size_t k = b.updates.size();
        states[k] = {kv.first.cudaData, s.convBackup[l].cudaData};
        b.updates.push_back(single.updates[k]);
        b.updates.back().input = conv.cudaData;
        b.updates.back().updates = static_cast<const float *>(upd.cudaData);
    }
}

void FastQ4Replay::Batch::decode(Graph &g, bool prompt) {
    auto &m = active.front()->m;
    auto *table = static_cast<unsigned char *>(g.indirectSpecUpload.host);
    const int batch = int(active.size());
    for (int i=0; i<batch; ++i) {
        auto &s = *active[i];
        for (int l=0; l<m.block_cnt; ++l) {
            auto &kv = s.cache[l];
            if (m.IsLinearAttentionLayer(l)) {
                reinterpret_cast<void **>(table+g.convSpecOffsets[l])[i] = kv.first.cudaData;
                reinterpret_cast<void **>(table+g.gdnSpecOffsets[l])[i] = kv.second.cudaData;
            } else {
                auto r = s.qsaRow(g, i, l, kv.first, kv.second, *s.request);
                qwen4::WriteBatchQsaRow(table+g.qsaPackOffsets[l], i, r, i);
            }
        }
        s.stageToken(g, i, prompt ? s.queued[s.position] : s.previousToken);
    }
    upload(g.indirectSpecUpload.storage.cudaData, table, g.indirectSpecTotalBytes);
    if (!g.Replay()) fail("batch decode launch");
    for (int i=0; i<batch; ++i) {
        auto &s = *active[i];
        auto &a = *g.requests[i];
        s.history = s.privateHistory.cudaData;
        copy(s.history, g.pleHistoryInPlace ? a.pleConvHistoryIn.cudaData : a.pleConvHistoryOut.cudaData, s.historyBytes);
    }
    if (prompt) {
        for (int i=0; i<batch; ++i)
            active[i]->finishPrompt(static_cast<const float *>(g.logits.cudaData) + i*active[i]->vocab);
        check(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }
    const int *samples = sample(g, 1);
    for (int i=0; i<batch; ++i) {
        auto &s = *active[i];
        s.next = samples[i];
        if (s.next < 0 || s.next >= s.vocab) fail("invalid batch sample");
        s.beginReady = 0;
        s.endReady = s.emit(s.ready);
    }
}

void FastQ4Replay::Batch::stageDraft(Graph &g, int i, int n, int start, const int *tokens, int valid, bool loadHidden) {
    auto &s = *active[i];
    auto &mtp = *s.request->mtpState;
    auto &in = *s.specInput;
    auto &a = g.requests[i]->attention;
    for (int j=0; j<n; ++j) {
        in.tokens[j] = tokens[std::min(j,valid-1)];
        in.positions[j] = start + std::min(j,valid-1);
    }
    in.meta[0] = start;
    in.meta[1] = valid;
    if (loadHidden) {
        auto *dst = static_cast<unsigned char *>(g.hidden.cudaData) + i*n*s.hiddenBytes;
        copy(dst, s.target.cudaData, valid*s.hiddenBytes);
        for (int j=valid; j<n; ++j)
            copy(dst+j*s.hiddenBytes, dst+(valid-1)*s.hiddenBytes, s.hiddenBytes);
    }
    qwen4::WriteBatchQsaRow(g.indirectSpecUpload.host, i,
        s.qsaRow(g, i, s.m.block_cnt, mtp.key, mtp.value, mtp.attentionState), i*n);
    upload(static_cast<float *>(g.tokenUpload.storage.cudaData) + i*n, in.tokens, n*sizeof(float));
    upload(a.positionIds.cudaData, in.positions, n*sizeof(float));
    upload(a.decodeMeta.cudaData, in.meta, sizeof(in.meta));
}

void FastQ4Replay::Batch::runDraft(Graph &g) {
    upload(g.indirectSpecUpload.storage.cudaData, g.indirectSpecUpload.host, qwen4::BatchQsaPackBytes(active.size()));
    if (!g.Replay()) fail("batch draft launch");
}

// Keep the physical lanes stable across draft steps. A low-confidence lane
// stops contributing proposals immediately. Its extra draft rows are scratch
// and its QSA tail is restored before verification.
void FastQ4Replay::Batch::propose(const Plan &plan, int count) {
    auto &first = *active.front();
    auto &m = first.m;
    const auto &ids = m.mtpDraftSubsetIds;
    const int vocab = ids.empty() ? first.vocab : int(ids.size());
    const int batch = int(active.size());
    int maxPosition = 0;
    bool full = first.drafts == 1;
    for (auto *s : active) {
        if (!s->committed) { s->shifted[0] = s->previousToken; s->committed = 1; }
        s->pending = 0;
        ++s->rounds;
        ++s->batchedRounds;
        full |= s->committed > 1;
        maxPosition = std::max(maxPosition, s->position);
    }
    Graph *previous = nullptr;
    for (int step = 0; step < count; ++step) {
        const int n = !step && full ? first.drafts+1 : 1;
        const bool indexed = !qwen4::QsaFitsIndexBudget(maxPosition-1+step, n, m.indexerBudget);
        Graph &g = *plan.draft[n].get(indexed);
        if (previous) copy(g.hidden.cudaData, previous->finalHidden.cudaData, g.hidden.GetBytes());
        for (int i=0; i<batch; ++i) {
            auto &s = *active[i];
            const int valid = step ? 1 : s.committed;
            stageDraft(g, i, n, s.position + step - valid, step ? s.proposed+step-1 : s.shifted, valid, !previous);
        }
        runDraft(g);
        previous = &g;
        if (!step) for (auto *s : active) s->saveTail(true);
        Columns h(hostParams, batch), d(params.cudaData, batch);
        auto *logits = static_cast<const float *>(g.logits.cudaData);
        check(fastq4::greedyRows(logits, vocab, scratch.cudaData, d.answer, nullptr, 0, batch));
        const bool confidence = first.cutoff != 0.f;
        if (confidence)
            check(fastq4::confidenceRows(logits, vocab, d.answer, static_cast<float *>(scratch.cudaData), batch, d.peak));
        check(cudaMemcpyAsync(h.answer, d.answer, batch*(sizeof(int) + (confidence ? sizeof(float) : 0)),
                              cudaMemcpyDeviceToHost, cudaStreamPerThread));
        check(cudaStreamSynchronize(cudaStreamPerThread));
        bool more = false;
        for (int i=0; i<batch; ++i) {
            auto *s = active[i];
            s->proposed[step] = s->previousToken;
            if (s->pending != step || s->left <= step+1) continue;
            const int id = h.answer[i];
            if (id < 0 || id >= vocab) fail("invalid batch draft");
            if (s->threshold > 0.f && h.peak[i] < s->threshold) {
                if (!step && s->cutoff < 0) s->threshold = std::max(0.05f, s->threshold-0.025f);
                continue;
            }
            s->proposed[s->pending++] = ids.empty() ? id : ids[id];
            more |= s->left > step+2;
        }
        if (!more) break;
    }
    for (auto *s : active) {
        s->tried += s->pending;
        s->saveTail(false);
    }
}

// The output arrays follow the input columns so the two transfers can each
// cover a contiguous range. Strides are recomputed for the current row count.
FastQ4Replay::Batch::Columns::Columns(void *base, int rows) {
    seed = static_cast<uint64_t *>(base);
    offset = seed + rows;
    temperature = reinterpret_cast<float *>(offset + rows);
    p = temperature + rows;
    k = reinterpret_cast<int *>(p + rows);
    mask = k + rows;
    answer = mask + rows;
    peak = reinterpret_cast<float *>(answer + rows);
    penaltyIds = reinterpret_cast<int *>(peak + rows);
    factors = reinterpret_cast<float *>(penaltyIds + rows*64);
}

const int *FastQ4Replay::Batch::sample(Graph &g, int n) {
    auto &first = *active.front();
    const int rows = int(active.size()) * n;
    const int vocab = first.vocab;
    Columns h(hostParams, rows), d(params.cudaData, rows);
    bool greedy = true, penalties = false;
    for (auto *s : active) {
        penalties |= s->config.repetition != 1.f;
        greedy &= s->config.top_k == 1 && s->config.repetition == 1.f;
    }
    int row = 0;
    for (auto *s : active) {
        auto &cfg = s->config;
        auto *thinking = s->thinking;
        for (int j=0; j<n; ++j, ++row) {
            // Row j is reachable only if every earlier proposal matched.
            if (j && thinking && s->proposed[j-1] == thinking->close) thinking = nullptr;
            h.mask[row] = (cfg.force ? 1 : 0) | (thinking ? 2 : 0);
            if (greedy) continue;
            h.seed[row] = (uint64_t(rand()) << 32) | unsigned(rand());
            h.offset[row] = 0;
            h.temperature[row] = cfg.temperature > 0.f && cfg.top_k != 1 ? cfg.temperature : 1.f;
            if (penalties) {
                int *ids = h.penaltyIds + row*64;
                const int used = s->penaltyFactors(ids, h.factors + row*64, j);
                std::fill(ids+used, ids+64, -1);
            }
            h.p[row] = cfg.top_p;
            h.k[row] = std::clamp(cfg.top_k, 1, vocab);
        }
    }
    auto *blocked = reinterpret_cast<const uint8_t *>(first.device+513);
    auto *logits = static_cast<float *>(g.logits.cudaData);
    if (greedy) {
        upload(d.mask, h.mask, rows*sizeof(int));
        check(fastq4::greedyRows(logits, vocab, scratch.cudaData, d.answer, blocked, 0, rows, d.mask));
    } else {
        upload(params.cudaData, hostParams, reinterpret_cast<unsigned char *>(h.answer)-hostParams);
        if (penalties)
            upload(d.penaltyIds, h.penaltyIds, size_t(rows)*64*(sizeof(int)+sizeof(float)));
        // Verification owns these ephemeral logits. Filtering, top-k and
        // softmax all support in-place operation; never touch cached logits.
        check(fastq4::filterLogitsRows(logits, logits, vocab, blocked, 0, rows, d.mask));
        if (!Q4CudaTopKFirstSamplingToDeviceWithRng(logits, logits, d.temperature,
                d.k, d.p, d.penaltyIds, d.factors, penalties ? 64 : 0, d.answer, d.peak, rows, vocab,
                d.seed, d.offset, scratch.cudaData, scratchBytes)) fail("batch target sampling");
    }
    check(cudaMemcpyAsync(h.answer, d.answer, rows*sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    check(cudaStreamSynchronize(cudaStreamPerThread));
    return h.answer;
}

void FastQ4Replay::Batch::verify(Graph &g, int n, bool prompt) {
    for (int i=0; i<int(active.size()); ++i) stage(g, i, n);
    upload(g.indirectSpecUpload.storage.cudaData, g.indirectSpecUpload.host, g.indirectSpecTotalBytes);
    upload(deviceEntries.cudaData, entries, active.size()*active.front()->m.block_cnt*sizeof(*entries));
    for (int i=0; i<int(active.size()); ++i) {
        auto &s = *active[i];
        if (!prompt) std::fill(s.proposed+s.pending, s.proposed+n-1, s.previousToken);
        s.stageVerification(lanes[i], n, prompt ? s.queued.data()+s.position : nullptr);
    }
    if (!g.Replay()) fail("batch verification launch");
    if (!prompt) flrt::paths::verification(n * int(active.size()), true);
}

// Batch only real input rows. A short final lane must not append padding
// to the recurrent state, the compressed index or the draft KV.
bool FastQ4Replay::Batch::prefill(FastQ4Replay &first,
        const std::vector<std::unique_ptr<FastQ4Replay>> &slots) {
    const int minRows = first.drafts ? 2 : 1;
    if (plans.empty() || first.remaining() < minRows) return false;
    active.clear();
    active.push_back(&first);
    for (auto &p : slots) {
        if (active.size()+1 == plans.size()) break;
        if (p.get() != &first && p->remaining() >= minRows) active.push_back(p.get());
    }
    while (active.size() > 1) {
        auto &plan = plans[active.size()];
        int pos = 0, n = first.drafts + 1;
        for (auto *s : active) {
            pos = std::max(pos, s->position);
            n = std::min(n, s->remaining());
        }
        const bool indexed = !qwen4::QsaFitsIndexBudget(pos, n, first.m.indexerBudget);
        auto *g = plan.verify[n].get(indexed);
        const int width = first.drafts + 1;
        Graph *draft = first.drafts ? plan.draft[width].get(
            !qwen4::QsaFitsIndexBudget(pos, width, first.m.indexerBudget)) : nullptr;
        if (!g || (first.drafts && !draft)) {
            active.pop_back();
            continue;
        }
        if (n == 1) decode(*g, true);
        else {
            verify(*g, n, true);
            for (int i=0; i<int(active.size()); ++i) {
                auto &s = *active[i];
                auto &b = lanes[i];
                const int valid = s.promptFeatures(b, n);
                const int next = s.position+n-valid;
                stageDraft(*draft, i, width, next-1, s.queued.data()+next, valid, true);
            }
            runDraft(*draft);
            for (int i=0; i<int(active.size()); ++i) {
                auto &s = *active[i];
                auto &b = lanes[i];
                s.commitVerification(b, n, n, true);
                s.replayedPrefillRows += n;
                s.finishPrompt(b.logits + (n-1)*s.vocab);
            }
            check(cudaStreamSynchronize(cudaStreamPerThread));
        }
        return true;
    }
    return false;
}

void FastQ4Replay::Batch::advance(FastQ4Replay &first, const std::vector<std::unique_ptr<FastQ4Replay>> &slots) {
    const int width = first.drafts + 1;
    auto eligible = [width](const FastQ4Replay &s) {
        return s.handle >= 0 && s.needsStep() && (width == 1 || s.left > 1) &&
               s.m.max_positions - s.position >= width;
    };
    if (plans.empty() || !eligible(first)) return;
    active.clear();
    active.push_back(&first);
    for (auto &p : slots) {
        if (active.size()+1 == plans.size()) break;
        if (p.get() != &first && eligible(*p)) active.push_back(p.get());
    }
    while (active.size() > 1) {
        auto &plan = plans[active.size()];
        int pos = 0;
        for (auto *s : active) pos = std::max(pos, s->position);
        const bool indexed = !qwen4::QsaFitsIndexBudget(pos, width, first.m.indexerBudget);
        if (!plan.verify[width].get(indexed) || (width > 1 && !plan.draft[width].get(indexed)) ||
            (width > 2 && !plan.draft[1].get(indexed))) {
            active.pop_back();
            continue;
        }
        if (width == 1) return decode(*plan.verify[1].get(indexed));
        propose(plan, width-1);
        int n = 2;
        for (auto *s : active) n = std::max(n, s->pending+1);
        // A narrower graph can be absent at the LRU limit. Padded rows
        // are speculative, and only the accepted prefix is ever committed.
        while (n < width && !plan.verify[n].get(indexed)) ++n;
        auto &g = *plan.verify[n].get(indexed);
        verify(g, n, false);
        const int *samples = sample(g, n);
        for (int i=0; i<int(active.size()); ++i) {
            auto &s = *active[i];
            s.beginReady = 0;
            s.endReady = std::max(0, s.finishVerification(lanes[i], s.ready, s.pending+1, n, samples+i*n));
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }
}

} // namespace q4core
