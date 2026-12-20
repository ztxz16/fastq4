// BatchGraph and the serving cache are private to qwen4_exp.cpp.
#include "qwen4_replay_internal.h"

namespace fastllm {
static thread_local bool fixedCapture = false;
bool FastQ4FixedPrefillCapture() { return fixedCapture; }

// Only the eager probe and capture may decline a window. Once launched,
// a CUDA failure or a change in persistent state is always fatal.
struct FastQ4Replay::Capture {
    bool pool = false, active = false;
    void *raw = nullptr;
    ~Capture() {
        if (active) FastllmCudaGraphEndCapture(&raw);
        if (pool) FastllmCudaGraphMemoryPoolAbort();
        FastllmCudaGraphDestroy(raw);
    }
    void begin(const std::vector<size_t> &requests) {
        if (!FastllmCudaGraphPrepareCaptureDevice() || !FastllmCudaReserveGraphWorkspace(requests))
            throw std::runtime_error(FastllmCudaGraphLastError());
        pool = FastllmCudaGraphMemoryPoolBegin();
        if (!pool) throw std::runtime_error("graph pool busy");
        active = FastllmCudaGraphBeginCapture();
        if (!active) throw std::runtime_error(FastllmCudaGraphLastError());
    }
    void finish(Window &w, Model::ForwardState &f) {
        active = false;
        if (!FastllmCudaGraphEndCapture(&raw) || !raw)
            throw std::runtime_error(FastllmCudaGraphLastError());
        f.work.reset();
        if (!FastllmCudaGraphMemoryPoolEnd(w.pins))
            throw std::runtime_error("cannot retain prefill workspace");
        pool = false;
        checkGraph(static_cast<cudaGraph_t>(raw));
        void *exec = nullptr;
        if (!FastllmCudaGraphInstantiate(raw, &exec) || !exec)
            throw std::runtime_error(FastllmCudaGraphLastError());
        w.exec = static_cast<cudaGraphExec_t>(exec);
    }
};

void FastQ4Replay::bind() {
    for (int i = 0; i < 2; ++i) if (descriptors[i].cudaData)
        copy(graphs[i]->indirectSpecUpload.storage.cudaData, descriptors[i].cudaData, descriptors[i].GetBytes());
}

FastQ4Replay::FastQ4Replay(Model &model, int rows, int chunk, bool multi, bool prefix, int count, float threshold, fastq4::PrefillPlan plan) : m(model), drafts(count), cutoff(threshold) {
    static_assert(sizeof(host->packet) == Graph::packetWords * sizeof(int32_t));
    if (!m.servingCache) throw std::runtime_error("strict replay needs a serving cache");
    // Strict requests use only pinned graphs. The eager scheduler's
    // private arena cannot satisfy graph allocations. Live slices retain
    // their own shared lease, including any borrowed KV index storage.
    mapped = fastq4::MappedExperts::active();
    if (mapped) m.prefillReservation.reset();
    if (drafts < 0) {
        if (!m.dflash || m.dflash->Lookahead() < 1 || m.dflash->Lookahead() > 7)
            throw std::runtime_error("unsupported DFlash2 model or block");
        flash = m.dflash.get();
        drafts = flash->Lookahead();
    }
    struct TailScope {
        explicit TailScope(bool value) { strictFlashTail = value; }
        ~TailScope() { strictFlashTail = false; }
    } tailScope(flash != nullptr);
    cache.reserve(m.block_cnt);
    for (int i = 0; i < m.block_cnt; ++i) {
        DataType t = m.IsLinearAttentionLayer(i) ? FLOAT32 : m.dataType;
        cache.emplace_back(Data(t), Data(t));
    }
    GenerationConfig cfg;
    cfg.causalServingCache = true;
    cfg.input_token_length = 16;
    cfg.output_token_limit = 128;
    cfg.do_sample = false;
    cfg.top_k = 1;
    Data mask;
    std::vector<float> pos(16);
    std::iota(pos.begin(), pos.end(), 0);
    Data ids(FLOAT32, {1, 16}, std::vector<float>(16, 1.f));
    Data positions(FLOAT32, {1, 16}, pos);
    m.servingCache->preCapturingRows = 1;
    int token = m.Forward(ids, mask, positions, cache, cfg);
    // Capture the one-row path for non-speculative tails too.
    if (drafts) cfg.repeat_penalty = 1.05f;
    int previous = 16;
    const bool shortQsa = Model::RequestBatchState::ShortQsa(m, 1, 1);
    const bool indexed = m.max_positions > m.indexerBudget;
    for (int layout = !shortQsa; layout <= int(indexed || !shortQsa); ++layout) {
        m.servingCache->preCapturingIndexedQsa = layout == 1;
        for (int step = 0; step < 3; ++step) {
            Data next(FLOAT32, {1,1}, {float(token)});
            Data where(FLOAT32, {1,1}, {float(previous)});
            auto out = m.ForwardRequests(next, {&mask}, {&where}, {1}, {&cache}, {cfg},
                                         LastTokensManager(1, 0), nullptr);
            token = out.at(0);
            ++previous;
        }
        if (!m.servingBatchState) throw std::runtime_error("strict replay needs a full graph");
        auto &entry = m.servingBatchState->graphs.at(-1).at(Model::RequestBatchState::IndirectKey(1,1));
        for (auto &p : entry.graphs[!layout]) {
            if (!p || !p->residentExec || p->HasSplitPleGraph() || p->staged ||
                !p->indirectVerify || !p->indirectSpecValid) continue;
            if (graphs[layout]) throw std::runtime_error("ambiguous reduction mode");
            graphs[layout] = p.get();
        }
        if (!graphs[layout]) throw std::runtime_error("strict replay missing a resident graph");
    }
    if (!shortQsa) graphs[0] = graphs[1];
    if (!indexed) graphs[1] = graphs[0];
    m.servingCache->preCapturingRows = 0;
    m.servingCache->preCapturingIndexedQsa = false;
    auto &state = m.requestStates.at(&cache.front().first);
    Qwen4PagedAppendBatch pages;
    m.PlanServingPages(pages, cache, state, m.max_positions - previous);
    m.CommitServingPages(pages);
    if (flash) prepareFlash(state);
    else if (drafts) prepareSpeculation(state);
    for (int l = 0; l < m.block_cnt; ++l) {
        if (m.IsLinearAttentionLayer(l)) {
            zero(cache[l].first);
            zero(cache[l].second);
        } else if (!Qwen4IsPagedKV(cache[l].first) || !Qwen4IsPagedKV(cache[l].second)) {
            throw std::runtime_error("strict replay requires paged KV");
        } else if (multi && prefix) {
            pageTables.push_back(&cache[l].first);
            pageTables.push_back(&cache[l].second);
        }
    }
    if (multi && prefix && drafts && !flash) {
        pageTables.push_back(&state.mtpState->key);
        pageTables.push_back(&state.mtpState->value);
    }
    for (auto &kv : state.indexerTailKeyTensors) zero(*kv.second);
    for (auto &kv : state.indexerTailPositionTensors) zero(*kv.second);
    for (auto *g : graphs) {
        auto &a = *g->requests.at(0);
        if (g->requests.size() != 1 || g->logits.dims.empty() ||
            g->logits.Count(0) != g->logits.dims.back() ||
            (vocab && vocab != g->logits.dims.back()) ||
            (historyBytes && a.pleConvHistoryIn.GetBytes() != historyBytes) ||
            a.pleConvHistoryIn.GetBytes() != a.pleConvHistoryOut.GetBytes() ||
            !a.pleConvHistoryIn.GetBytes() ||
            g->pleEmbeddings.Count(0) != m.pleEmbedDim || g->pleEmbeddings.dataType != FLOAT32 ||
            g->usePinnedPle != graphs[0]->usePinnedPle ||
            (g->usePinnedPle && !g->pleHistoryUpload.storage.cudaData) ||
            g->decodeUpload.storage.GetBytes() < sizeof(Input::packet) ||
            !g->logits.cudaData || g->logits.dataType != FLOAT32 ||
            !g->tokenUpload.storage.cudaData || !g->decodeUpload.storage.cudaData ||
            !g->pleEmbeddings.cudaData || !a.pleConvHistoryIn.cudaData ||
            !a.pleConvHistoryOut.cudaData ||
            (a.attention.decodeMeta.Count(0) != FastllmQwen4PagedDecodeMeta::words && a.attention.decodeMeta.Count(0) != 2))
            throw std::runtime_error("unsupported strict replay I/O");
        vocab = g->logits.Count(0);
        historyBytes = a.pleConvHistoryIn.GetBytes();
    }
    auto reserve = [](Data &v, size_t bytes) {
        if (!bytes || bytes > INT_MAX || !Qwen4PrepareDecodeGraphWorkspace(v, INT8, {int(bytes)}, 0))
            throw std::runtime_error("strict slot storage");
    };
    if (drafts) prepareVerify(state);
    if (multi) {
        for (int i = 0; i < 2; ++i) {
            auto &g = *graphs[i];
            if (i && graphs[1] == graphs[0]) break;
            reserve(descriptors[i], g.indirectSpecTotalBytes);
            copy(descriptors[i].cudaData, g.indirectSpecUpload.storage.cudaData, g.indirectSpecTotalBytes);
        }
    }
    if (multi || prefix || drafts) reserve(privateHistory, historyBytes);
    if (prefix) {
        size_t bytes = historyBytes + vocab * sizeof(float) + (drafts && !flash ? hiddenBytes + tailBytes : 0);
        for (auto &v : zeros) bytes += v.second;
        reserve(snapshot, bytes);
        prefixIds.resize(m.max_positions);
    }
    if (!graphs[0]->usePinnedPle) openTable();
    // Prime the tokenizer and sampling paths before the first real prompt.
    m.PromptThinkingMask(std::vector<int>{1});
    const int sampleRows = flash ? drafts+1 : 1;
    samplingBytes = std::max(FastllmCudaTopKFirstSamplingWorkspaceBytes(sampleRows),
                             FastllmCudaSamplingSoftmaxWorkspaceSize(1, vocab));
    reserve(samplingScratch, samplingBytes);
    reserve(samplingRows, std::max(2, sampleRows) * sizeof(float) * vocab);
    reserve(samplingParams, sizeof(Sampling));
    blocked.resize(vocab);
    for (int id : m.eos_token_ids) block(id, 1);
    block(m.eos_token_id, 1);
    if (auto *thinking = m.PromptThinkingMask(std::vector<int>{openToken()})) {
        for (int id : thinking->blocked) block(id, 2);
    }
    check(cudaMallocHost(&host, sizeof(Input) + m.pleEmbedDim * sizeof(float)));
    new (host) Input{};
    check(cudaMalloc(&device, 2048 + sizeof(int) + blocked.size()));
    check(cudaMemcpy(device+513, blocked.data(), blocked.size(), cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    reset();
    step(1, true);
    if (drafts) {
        check(fastq4Confidence(logitSource, vocab, device+512, reinterpret_cast<float *>(device)));
        check(cudaStreamSynchronize(cudaStreamPerThread));
    }
    // Initialize the sampling kernels and the CUDA runtime before sealing.
    config.top_k = 20;
    config.repetition = 1.05f;
    generated = 1;
    selectToken(logitSource);
    if (flash) {
        fastq4::VerifyFilter init{{}, 1.f, 20};
        collectFlash(logitSource, init, 1);
    }
    generated = 0;
    config = {};
    if (flash && mapped && vocab > 65536) {
        reserveBytes(flashMask, ((size_t(vocab) + 511) / 512) * sizeof(unsigned));
        check(cudaMallocHost(&hostMask, flashMask.GetBytes()));
    }
    verifyTail = mapped && plan == fastq4::PrefillPlan::Serving && flash;
    preparePrefill(rows, chunk, plan);
}

FastQ4Replay::Graph &FastQ4Replay::selectGraph(int phase, int rows, int layout) {
    auto &entry = m.servingBatchState->graphs.at(phase).at(Model::RequestBatchState::IndirectKey(1, rows));
    for (auto &p : entry.graphs[!layout]) {
        if (p && p->CanReplay() && !p->HasSplitPleGraph() && !p->staged &&
            p->requests.size() == 1 && p->requests[0]->rows == rows) return *p;
    }
    throw std::runtime_error("missing speculative graph");
}

void FastQ4Replay::bindQsa(Graph &g, int l, void *table, Data &k, Data &v, Model::RequestState &st, bool indexed) {
    auto &a = g.requests[0]->attention;
    int cap, layouts, page;
    bool tc;
    std::vector<FastllmCudaQwen4QSARequest> r{{
        &k, &v, st.indexerTailKeyTensors.at(l).get(), st.indexerTailPositionTensors.at(l).get(),
        st.indexerBlockKeyTensors.at(l).get(), &a.positionIds, &a.decodeMeta,
        &a.qsaScoreWorkspaces.at(l), &a.qsaSelectedWorkspaces.at(l),
        &a.verification.qsaRawKeys.at(l), g.requests[0]->rows}};
    if (!qwen4::FillBatchQsaPack(table, r, m.num_key_value_heads, m.head_dim,
            m.indexerHeadDim, m.indexerCompressRatio, m.indexerBudget, 0,
            cap, layouts, page, tc, indexed))
        throw std::runtime_error("cannot bind strict QSA");
}

void FastQ4Replay::prepareSpeculation(Model::RequestState &state) {
    if (!state.mtpState || !m.UsesNativeMtpServingGraphs() || drafts > maxDraft)
        throw std::runtime_error("strict MTP requires native serving graphs and draft weights");
    auto &mtp = *state.mtpState;
    auto &st = mtp.attentionState;
    if (!Qwen4IsPagedKV(mtp.key) || mtp.key.pageIndex.size() * mtp.key.pageLen < size_t(m.max_positions))
        throw std::runtime_error("insufficient MTP KV");
    const int layer = m.block_cnt;
    hiddenBytes = m.hcCount * m.embed_dim * sizeof(float);
    for (auto *v : {st.indexerTailKeyTensors.at(layer).get(), st.indexerTailPositionTensors.at(layer).get()}) {
        if (!v->expansionBytes || !v->cudaData) fail("MTP tail");
        tailBytes += v->expansionBytes;
        draftTails.emplace_back(v->cudaData, v->expansionBytes);
    }
    auto reserve = [](Data &x, size_t n) {
        if (!n || n > INT_MAX || !Qwen4PrepareDecodeGraphWorkspace(x, INT8, {int(n)}, 0))
            fail("speculation workspace");
    };
    reserve(tailSnapshot, tailBytes);
    reserve(target, hiddenBytes * (drafts+1));
    check(cudaMallocHost(&specInput, sizeof(SpecInput)));
    for (int full = drafts == 1; full <= 1; ++full) {
        const int n = full ? drafts+1 : 1;
        const bool shortQsa = Model::RequestBatchState::ShortQsa(m, 1, n);
        const bool indexed = m.max_positions > m.indexerBudget;
        for (int layout = !shortQsa; layout <= int(indexed || !shortQsa); ++layout) {
            auto &b = draftGraph[full][layout];
            auto &g = selectGraph(0, n, layout);
            b.bind(g);
            b.hidden = g.hidden.cudaData;
            b.finalHidden = g.finalHidden.cudaData;
            auto bytes = qwen4::BatchQsaPackBytes(1);
            if (g.hidden.GetBytes() != n * hiddenBytes || g.finalHidden.GetBytes() != hiddenBytes ||
                g.logits.GetBytes() != graphs[0]->logits.GetBytes() ||
                g.tokenUpload.storage.GetBytes() != n*sizeof(float) ||
                g.indirectSpecUpload.storage.GetBytes() < bytes) fail("draft layout");
            std::vector<unsigned char> desc(bytes);
            bindQsa(g, layer, desc.data(), mtp.key, mtp.value, st, layout);
            reserve(b.table, bytes);
            check(cudaMemcpy(b.table.cudaData, desc.data(), bytes, cudaMemcpyHostToDevice));
        }
    }
}

void FastQ4Replay::Binding::bind(Graph &graph) {
    g = &graph;
    logits = static_cast<const float *>(g->logits.cudaData);
    descriptor = g->indirectSpecUpload.storage.cudaData;
    tokens = g->tokenUpload.storage.cudaData;
    auto &a = g->requests[0]->attention;
    positions = a.positionIds.cudaData;
    meta = a.decodeMeta.cudaData;
}

void FastQ4Replay::Binding::replay() const {
    if (!g->Replay()) fail("speculative graph launch");
}

void FastQ4Replay::reserveBytes(Data &v, size_t bytes) {
    if (!bytes || bytes > INT_MAX || !Qwen4PrepareDecodeGraphWorkspace(v, INT8, {int(bytes)}, 0))
        throw std::runtime_error("cannot reserve strict graph workspace");
}

void FastQ4Replay::prepareVerify(Model::RequestState &state) {
    if (!fastq4::prepareVerifyState()) fail("verification kernel warmup");
    check(cudaMallocHost(&verifyInput, sizeof(VerificationInput) +
            sizeof(float) * size_t(m.pleEmbedDim) * (drafts+1)));
    reserveBytes(historyBackup, historyBytes);
    convBackup.resize(m.block_cnt);
    std::vector<fastq4::VerifyState> convStates;
    int convFloats = 0;
    for (int l=0; l<m.block_cnt; ++l) {
        if (m.IsLinearAttentionLayer(l)) {
            if (!Qwen4PrepareDecodeGraphWorkspace(convBackup[l], FLOAT32, cache[l].first.dims, 0))
                fail("conv backup");
            const int count = convBackup[l].Count(0);
            if (convFloats && count != convFloats) fail("inconsistent convolution shape");
            convFloats = count;
            convStates.push_back({cache[l].first.cudaData,convBackup[l].cudaData});
        }
    }
    const int tails = m.block_cnt - int(convStates.size());
    const size_t oneTail = m.indexerCompressRatio * (m.indexerHeadDim + 1) * sizeof(float);
    reserveBytes(tailBackup, oneTail * tails);
    for (int n=2; n<=drafts+1; ++n) {
        bool shortQsa = Model::RequestBatchState::ShortQsa(m, 1, n);
        for (int layout = !shortQsa; layout <= int(m.max_positions > m.indexerBudget || !shortQsa); ++layout) {
            auto &b = verifyGraph[n][layout];
            auto &g = selectGraph(-1, n, layout);
            b.bind(g);
            auto &a = *g.requests[0];
            auto &v = a.attention.verification;
            auto &residual = g.LayerScratch(m.block_cnt - 1).residual;
            b.residual = residual.cudaData;
            b.historyIn = a.pleConvHistoryIn.cudaData;
            b.historyIds = g.usePinnedPle ? g.pleHistoryUpload.storage.cudaData : nullptr;
            if (g.usePinnedPle && !b.historyIds) fail("missing PLE history input");
            b.ple = &a.ple;
            b.normalized = v.pleNormalized.cudaData;
            b.flashProjection = &g.dflashPreAllKv;
            if (flash && !g.dflashPreValid) throw std::runtime_error("missing DFlash2 verification features");
            if (!g.indirectVerify || !g.residentExec || g.usePackedDiskPle ||
                g.tokenUpload.storage.GetBytes() != sizeof(int)*n ||
                g.logits.GetBytes() != sizeof(float)*n*vocab || !b.residual ||
                residual.GetBytes() != n*hiddenBytes || !a.pleConvHistoryIn.cudaData ||
                a.pleConvHistoryIn.GetBytes() != historyBytes || v.pleNormalized.GetBytes() != n*hiddenBytes ||
                (!g.usePinnedPle && a.ple.GetBytes() != sizeof(float)*n*m.pleEmbedDim))
                throw std::runtime_error("unsupported verification graph layout");
            const int channels = (m.num_k_heads * 2 + m.num_v_heads) * m.head_k_dim;
            qwen4::GdnHeads heads{m.num_k_heads,m.num_v_heads,m.head_k_dim,m.head_v_dim};
            std::vector<unsigned char> table(g.indirectSpecTotalBytes);
            std::vector<FastllmCudaQwen4LinearCommitItem> items;
            auto entries = convStates;
            auto *tail = static_cast<unsigned char *>(tailBackup.cudaData);
            for (int l=0; l<m.block_cnt; ++l) {
                auto &kv = cache[l];
                if (!m.IsLinearAttentionLayer(l)) {
                    bindQsa(g, l, table.data()+g.qsaPackOffsets.at(l), kv.first, kv.second, state, layout);
                    entries.push_back({state.indexerTailKeyTensors.at(l)->cudaData, tail,
                        state.indexerTailPositionTensors.at(l)->cudaData, v.qsaRawKeys.at(l).cudaData});
                    tail += oneTail;
                    continue;
                }
                auto &conv = v.linearConvInputs.at(l);
                auto &upd = v.linearUpdates.at(l);
                if (!upd.cudaData && !Qwen4PrepareDecodeGraphWorkspace(upd, FLOAT32, {1,n,m.num_v_heads,257}, 0))
                    fail("MTP update");
                if (!qwen4::FillBatchConv1DSpec(table.data()+g.convSpecOffsets.at(l),
                        {{&kv.first,&conv,0,n}}, n, channels, 0) ||
                    !qwen4::FillBatchGdnSeqSpec(table.data()+g.gdnSpecOffsets.at(l),
                        {{&kv.second,nullptr,&upd,&v.linearAlphas.at(l),&v.linearBetas.at(l),0,n}},
                        n,heads,m.dataType,0))
                    throw std::runtime_error("cannot bind GDN verification");
                items.push_back({&conv, &convBackup[l], &kv.second, &upd, &kv.first, &kv.second});
            }
            if (!FastllmCudaQwen4PrepareLinearUpdates(items, n, b.updates)) fail("GDN commit plan");
            reserveBytes(b.entries, entries.size() * sizeof(entries[0]));
            check(cudaMemcpy(b.entries.cudaData, entries.data(), b.entries.GetBytes(), cudaMemcpyHostToDevice));
            b.layout = {int(convStates.size()),tails,convFloats,m.indexerCompressRatio,m.indexerHeadDim,
                static_cast<const fastq4::VerifyState *>(b.entries.cudaData),
                static_cast<const float *>(a.attention.positionIds.cudaData)};
            reserveBytes(b.table, table.size());
            check(cudaMemcpy(b.table.cudaData, table.data(), table.size(), cudaMemcpyHostToDevice));
        }
    }
}

void FastQ4Replay::prepareFlash(Model::RequestState &state) {
    if (!state.mtpState || !state.mtpState->dflashSession || flash->dflashLayers != 5 ||
        flash->dflashHeadDim != 128 || flash->dflashKvHeads <= 0 ||
        flash->dflashSlidingWindow < 2 || flash->dflashCheckpointBlockSize > 16)
        throw std::runtime_error("unsupported DFlash2 KV layout");
    hiddenBytes = m.hcCount * m.embed_dim * sizeof(float);
    flashWindow = flash->dflashSlidingWindow;
    flashHeads = flash->dflashKvHeads;
    flashMaskToken = flash->dflashMaskTokenId;
    flashRope = &flash->dflashRopeInvFreq;
    flashEps = flash->dflashRmsNormEps;
    flashBlock = flash->dflashCheckpointBlockSize;
    flashTopK = flash->SelectorTopK();
    if (flashTopK < 1 || flashTopK > 32 || flashBlock <= drafts) fail("DFlash2 selection shape");
    auto &d = state.mtpState->dflashSession->proposal;
    Qwen4DraftCaptureScope captureScope;
    flashExec = flash->PrepareReplayProposal(d, flashPacket);
    flashNorm = &flash->weight.weight.at("dflash.all_k_norm.weight");
    if (!flashNorm->cudaData || !flash->dflashRopeInvFreq.cudaData || !flashPacket ||
        flashNorm->dataType != FLOAT32 || flash->dflashRopeInvFreq.dataType != FLOAT32)
        fail("missing DFlash2 rotary weights");
    for (auto *g : graphs) if (!g->dflashPreValid)
        throw std::runtime_error("missing DFlash2 one-row features");
    // Absolute writes keep prompt snapshots immutable. Attention views
    // expose at most the trained sliding window and room for a proposal.
    if (m.max_positions > INT_MAX/128 - flashBlock) fail("DFlash2 context overflow");
    flashStride = (m.max_positions+flashBlock)*128;
    const size_t perCache = size_t(flashStride)*flash->dflashKvHeads*2;
    for (int l=0; l<5; ++l) {
        // A single flat INT8 tensor would overflow at long contexts.
        for (auto &plane : flashCache[l]) reserveBytes(plane, perCache);
        caches[l] = {flashCache[l][0].cudaData, flashCache[l][1].cudaData, flashStride, flashStride, 0};
    }
    reserveBytes(flashRows, sizeof(FastllmDFlashAcceptedRow) * 8192);
    reserveBytes(flashViews, sizeof(caches));
    check(cudaMemcpy(flashViews.cudaData,caches,sizeof(caches),cudaMemcpyHostToDevice));
    packetBytes = sizeof(caches) + 2*flashBlock*sizeof(float) + sizeof(FastllmDFlashSelection);
    size_t outputBytes = sizeof(int)*drafts*(1+2*flashTopK);
    reserveBytes(flashOutput,outputBytes);
    reserveBytes(flashCandidates, sizeof(Candidates));
    const size_t offset = packetBytes + outputBytes;
    check(cudaMallocHost(&flashInput, std::max(offset+sizeof(Candidates), flashRows.GetBytes())));
    hostCandidates = new (flashInput+offset) Candidates{};
}

void FastQ4Replay::block(int id, int mask) {
    if (id >= 0 && id < vocab) blocked[id] |= mask;
}

int FastQ4Replay::openToken() {
    const auto &tok = m.weight.tokenizer;
    for (auto &item : tok.tokenizerConfig["added_tokens_decoder"].object_items())
        if (item.second["content"].string_value() == "<think>") return std::stoi(item.first);
    auto it = tok.stringToTokenDict.find("<think>");
    return it == tok.stringToTokenDict.end() ? -1 : it->second;
}

void FastQ4Replay::zero(Data &x) {
    if (!x.cudaData || (!x.GetBytes() && !x.expansionBytes)) throw std::runtime_error("missing replay state");
    zeros.emplace_back(x.cudaData, x.isFake && x.expansionBytes ? x.expansionBytes : x.GetBytes());
}

void FastQ4Replay::openTable() {
    auto &table = m.pleNgramDiskWeight;
    if (m.ngramHeadDim <= 0 || m.ngramHeads <= 0 || !m.pleDiskReader || !table.isDiskWeight || m.ngramSize > 3 ||
        m.ngramHeads * m.ngramHeadDim != m.pleEmbedDim)
        throw std::runtime_error("strict replay requires a supported disk or pinned PLE table");
    row.resize(m.pleDiskReader->RowBytes());
    if (table.dataType == DATA_GGUF_FORMAT) {
        gguf = ggml_type_to_float(ggml_type(table.ggmlType));
        if (!gguf || row.size() != ggml_row_size(ggml_type(table.ggmlType), m.ngramHeadDim))
            throw std::runtime_error("unsupported GGUF PLE layout");
    } else if (table.dataType == BFLOAT16 && row.size() == size_t(m.ngramHeadDim)*2) {
        bf16 = true;
    } else if (table.dataType == FP8_E4M3 && row.size() == size_t(m.ngramHeadDim)) {
        auto &scale = m.weight.weight.at(m.languagePrefix + "layers." + std::to_string(m.pleLayer) +
                                         ".ple.ple_embedding.ngram_embedding.weight_scale");
        scale.ToDevice(CPU);
        if (scale.dataType != FLOAT32) ToDataType(scale, FLOAT32);
        FP8E4M3ToFP32Manager decoder;
        for (int i = 0; i < 256; ++i)
            lookup[i] = decoder.dict[i] * *reinterpret_cast<float *>(scale.cpuData);
    } else throw std::runtime_error("unsupported disk PLE layout");
    int64_t end = 0;
    if (row.empty()) throw std::runtime_error("invalid PLE row size");
    for (auto &p : table.diskWeightParts) {
        int fd = open(p.fileName.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0 || p.bytes % row.size()) throw std::runtime_error("invalid disk PLE part");
        end += p.bytes / row.size();
        parts.push_back({fd, p.fileOffset, end});
    }
    if (!end || end != table.dims.at(0)) throw std::runtime_error("incomplete disk PLE table");
}

void FastQ4Replay::step(int token, bool sample) {
    if (token < 0 || token >= vocab || position >= m.max_positions) fail("token or position out of range");
    // The two QSA graphs share KV and GDN state, but have distinct
    // PLE convolution buffers. Carry the previous output across a switch.
    auto &g = *graphs[!qwen4::QsaFitsIndexBudget(position, 1, m.indexerBudget)];
    auto &a = *g.requests.front();
    auto stream = cudaStreamPerThread;
    void *in = a.pleConvHistoryIn.cudaData;
    if (!history) check(cudaMemsetAsync(in, 0, historyBytes, stream));
    else if (history != in) check(cudaMemcpyAsync(in, history, historyBytes, cudaMemcpyDeviceToDevice, stream));
    history = g.pleHistoryInPlace ? in : a.pleConvHistoryOut.cudaData;
    auto upload = [stream](void *dst, const void *src, size_t n) {
        check(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream));
    };
    host->token = token;
    float pos = position;
    std::memcpy(host->packet, &pos, sizeof(pos));
    Graph::FillDecodeMeta(host->packet+1, a.attention.decodeMeta.Count(0) == FastllmQwen4PagedDecodeMeta::words, position, 1, m.indexerBudget, m.indexerCompressRatio);
    upload(g.tokenUpload.storage.cudaData, &host->token, sizeof(host->token));
    upload(g.decodeUpload.storage.cudaData, host->packet, sizeof(host->packet));
    if (g.usePinnedPle) {
        host->history[0] = p1;
        host->history[1] = p2;
        upload(g.pleHistoryUpload.storage.cudaData, host->history, sizeof(host->history));
    } else {
        gather(token, reinterpret_cast<float *>(host + 1), p1, p2, row);
        upload(g.pleEmbeddings.cudaData, host+1, m.pleEmbedDim * sizeof(float));
    }
    AdvancePLEHistory(token, m.eosToken, p1, p2);
    ++position;
    check(cudaGraphLaunch(static_cast<cudaGraphExec_t>(g.residentExec), stream));
    if (flash) appendFlash(g.dflashPreAllKv, position-1, 1);
    else if (drafts) copy(target.cudaData, g.LayerScratch(m.block_cnt - 1).residual.cudaData, hiddenBytes);
    if (privateHistory.cudaData) {
        copy(privateHistory.cudaData, history, historyBytes);
        history = privateHistory.cudaData;
    }
    if (!sample) {
        check(cudaStreamSynchronize(stream));
        return;
    }
    selectToken(static_cast<const float *>(g.logits.cudaData));
}

void FastQ4Replay::checkGraph(cudaGraph_t graph) {
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
    if (!count) throw std::runtime_error("empty prefill graph");
    for (auto node : nodes) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeMemcpy) {
            cudaMemcpy3DParms op{};
            check(cudaGraphMemcpyNodeGetParams(node, &op));
            if (op.kind != cudaMemcpyDeviceToDevice) throw std::runtime_error("host transfer in prefill graph");
        } else if (type != cudaGraphNodeTypeKernel && type != cudaGraphNodeTypeMemset &&
                   type != cudaGraphNodeTypeEmpty) throw std::runtime_error("unsupported prefill graph node");
    }
}

void FastQ4Replay::preparePrefill(int rows, int chunk, fastq4::PrefillPlan plan) {
    if (rows < 0 || rows > m.max_positions || chunk < 1) fail("prefill shape");
    const int width = std::min({rows, chunk, mapped ? 8192 : 4096});
    if (width < 16) return;
    const bool pinned = graphs[0]->usePinnedPle;
    auto reserve = [](Data &data, DataType type, const std::vector<int> &shape) {
        if (!Qwen4PrepareDecodeGraphWorkspace(data, type, shape, 0)) fail("prefill workspace");
    };
    reserve(inputIds, FLOAT32, {1, width});
    reserve(ple, FLOAT32, {1, width, m.pleEmbedDim});
    reserve(promptLogits, FLOAT32, {1, 1, vocab});
    if (pinned) reserve(pinnedIds, INT32, {width + 2});
    check(cudaMallocHost(&hostIds, inputIds.GetBytes() + (pinned ? pinnedIds.GetBytes() : ple.GetBytes())));
    std::fill_n(hostIds, width, 1.f);
    check(cudaMemcpy(inputIds.cudaData, hostIds, inputIds.GetBytes(), cudaMemcpyHostToDevice));
    if (pinned) {
        hostPinnedIds = reinterpret_cast<int *>(hostIds + width);
        std::fill_n(hostPinnedIds, width + 2, m.eosToken);
        check(cudaMemcpy(pinnedIds.cudaData, hostPinnedIds, pinnedIds.GetBytes(), cudaMemcpyHostToDevice));
    } else {
        hostPle = hostIds + width;
        check(cudaMemset(ple.cudaData, 0, ple.GetBytes()));
        pool = GetAlivePool();
        readers.resize(std::max(1, std::min(int(pool->threads.size()), (width + 31) / 32)));
        for (auto &task : readers) {
            task.owner = this;
            task.buf.resize(row.size());
        }
    }
    auto &state = m.requestStates.at(&cache.front().first);
    auto &h = state.pleConvHistoryTensors[0];
    if (!h || !h->cudaData || h->GetBytes() != historyBytes) fail("missing prefill history");
    promptHistory = h->cudaData;
    // Windows execute serially, so only one peak set of graph scratch
    // addresses is needed, even when the tail has a different shape.
    fastq4::shareExpertWorkspace(&windows);
    FastllmCudaGraphScratchGroup group(&windows);
    FastllmCudaGraphPreparation preparation;
    struct Scope {
        Scope() { fixedCapture = true; }
        ~Scope() { fixedCapture = false; }
    } scope;
    auto addWindow = [&](int start, int n) {
        std::vector<float> pos(n);
        std::iota(pos.begin(), pos.end(), start);
        auto window = std::make_unique<Window>(start, n, pos);
        try {
            capture(*window, state);
        } catch (const std::runtime_error &error) {
            // Capture has ended and the original page tables are restored.
            // An incomplete graph cannot own live decode state. Keep only
            // the validated prefix and exercise the token path before seal.
            if (FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive())
                fail("unfinished prefill capture");
            cudaGetLastError();
            check(cudaStreamSynchronize(cudaStreamPerThread));
            checkDecodeState(state);
            window.reset();
            FastllmCudaClearGraphError();
            FastllmCudaClearThreadError();
            FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
            reset();
            step(1, true);
            fprintf(stderr, "fastq4 strict prefill fallback start=%d rows=%d reason=%s\n",
                    start, n, error.what());
            return false;
        }
        // Verify the actual device contents after a warm replay. Reuse
        // the sampling buffer before sealing (one read per window).
        if (n > vocab) fail("prefill position capacity");
        std::vector<float> actual(n);
        check(cudaMemcpy(actual.data(), window->positions.cudaData, n * sizeof(float), cudaMemcpyDeviceToHost));
        if (actual != pos) fail("invalid prefill positions");
        if (mapped) fastq4::recordExpertWindow(window->pins);
        windows.emplace_back(std::move(window));
        return true;
    };
    int start = 0;
    while (rows - start >= 16 && windows.size() < 32) {
        const int n = std::min(rows - start, width);
        if (!addWindow(start, n)) break;
        start += n;
    }
    // A fixed CLI prompt replays exactly the contiguous windows above.
    // Keep the existing alternate sizes for embedded and serving callers.
    if (mapped && plan != fastq4::PrefillPlan::Fixed && width >= 512 && start) {
        // Plan shorter requests from most to least significant bit.
        // A remainder n can only follow a multiple of 2*n within a
        // full window. All positions and KV tail lengths stay absolute.
        for (int n = 4096; n >= 128 && windows.size() < 32; n /= 2) {
            if (n >= width) continue;
            if (plan == fastq4::PrefillPlan::Bounded) {
                if (n >= 256 && !addWindow(0, n)) break;
                continue;
            }
            for (int base = 0; base < rows && windows.size() < 32; base += width) {
                for (int offset = 0; offset+n < width && base+offset+n < rows &&
                     windows.size() < 32; offset += 2*n) {
                    if (!addWindow(base+offset,n)) break;
                }
            }
        }
    }
    fprintf(stderr, "fastq4 strict prefill rows=%d graphs=%zu width=%d readers=%zu\n",
            start, windows.size(), width, readers.size());
}

void FastQ4Replay::capture(Window &w, Model::RequestState &state) {
    const int n = w.rows;
    const std::vector<int> tokens(n, 1);
    Data ids, mask;
    ids.FakeFrom(inputIds, 0);
    ids.Resize({1, n});
    GenerationConfig cfg;
    cfg.causalServingCache = true;
    cfg.input_token_length = w.start + n;
    cfg.output_token_limit = 1;
    cfg.do_sample = false;
    cfg.top_k = 1;
    LastTokensManager lastTokens(1, 0);
    auto stream = cudaStreamPerThread;
    std::vector<size_t> requests;
    // Expose only the logical prefix to the paged kernels. A resize of
    // the full table would return live decode pages to the allocator.
    struct PageViews {
        std::vector<std::pair<Data *, std::vector<int>>> saved;
        ~PageViews() {
            for (auto &v : saved) v.first->pageIndex.swap(v.second);
        }
    } views;
    for (int l = 0; l < m.block_cnt; ++l) if (!m.IsLinearAttentionLayer(l)) {
        for (auto *v : {&cache[l].first, &cache[l].second}) {
            views.saved.emplace_back(v, v->pageIndex);
            if (w.start + n > int64_t(v->pageIndex.size()) * v->pageLen) fail("prefill page capacity");
            v->pageIndex.resize((w.start + n - 1) / v->pageLen + 1);
        }
    }
    if (drafts && !flash) {
        for (auto *v : {&state.mtpState->key, &state.mtpState->value}) {
            views.saved.emplace_back(v, v->pageIndex);
            // AcquireServingCache includes the draft lookahead even
            // with zero appended target rows. Every window has >=16 rows.
            if (w.start + n - 1 > int64_t(v->pageIndex.size()) * v->pageLen)
                fail("MTP prefill page capacity");
            v->pageIndex.resize((w.start+n-2)/v->pageLen+1);
        }
    }
    // Reserve persistent outputs before probing transient graph allocations.
    const int tile = mapped ? std::min(n, 1024) : n;
    if (flash && mapped) {
        if (tile < n && !flashKv.cudaData &&
                !Qwen4PrepareDecodeGraphWorkspace(flashKv, BFLOAT16,
                    {1, n, 2*flash->dflashLayers*flash->dflashKvHeads*128}, 0))
            throw std::runtime_error("DFlash2 prefill output");
        if (!flash->PreparePrecomputeScratch(0,tile,flashComb,flashProj,flashBf16,
                flashCtx,flashHalf,flashKvHalf,flashKv))
            throw std::runtime_error("DFlash2 prefill workspace");
    }
    for (int pass = 0; pass < 2; ++pass) {
        // Rewind logical lengths only. Resizing the KV reservation would
        // release pages already referenced by the resident decode graphs.
        reset();
        for (int l = 0; l < m.block_cnt; ++l) if (!m.IsLinearAttentionLayer(l)) {
            for (auto *v : {&cache[l].first, &cache[l].second}) {
                v->Resize({v->dims[0], w.start, v->dims[2]});
                v->lastPageLen = w.start ? (w.start - 1) % v->pageLen + 1 : 0;
            }
        }
        const int tail = w.start % m.indexerCompressRatio;
        for (auto &kv : state.indexerTailKeyTensors) kv.second->Resize({tail, m.indexerHeadDim});
        for (auto &kv : state.indexerTailPositionTensors) kv.second->Resize({tail});
        if (drafts && !flash) {
            auto &d = *state.mtpState;
            for (auto *v : {&d.key, &d.value}) {
                v->Resize({v->dims[0],w.start,v->dims[2]});
                v->lastPageLen = w.start ? (w.start-1)%v->pageLen+1 : 0;
            }
            d.attentionState.indexerTailKeyTensors.at(m.block_cnt)->Resize({tail,m.indexerHeadDim});
            d.attentionState.indexerTailPositionTensors.at(m.block_cnt)->Resize({tail});
        }
        state.processedTokens.clear();
        state.previousToken1 = state.previousToken2 = m.eosToken;
        state.pleConvHistoryIndex = 0;
        check(cudaMemsetAsync(promptHistory, 0, historyBytes, stream));
        check(cudaStreamSynchronize(stream));
        Model::ForwardState f(m, ExecutionMode::Gpu, 1, ids, mask, w.positions, cache, cfg, lastTokens,
            nullptr, nullptr, nullptr, nullptr, nullptr, false, false, false, &tokens, false, nullptr, nullptr);
        Data targetHidden;
        f.work->fixedPrefill = true;
        if (drafts && !flash) f.work->targetMultiHidden = &targetHidden;
        f.work->pleGraphEmbedding.FakeFrom(ple, 0);
        f.work->pleGraphEmbedding.Resize({1, n, m.pleEmbedDim});
        FastllmCudaAllocationRecorder record(pass ? nullptr : &requests);
        // End capture before the ForwardState releases any temporaries.
        Capture session;
        FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
        if (pass) session.begin(requests);
        if (mapped) fastq4::resetExpertWorkspace(unsigned(windows.size()));
        if (hostPinnedIds && !FastllmCudaQwen4GatherPinnedPle(m.pinnedPleCtx,
                static_cast<int *>(pinnedIds.cudaData) + 2, pinnedIds.cudaData, ple.cudaData, n))
            throw std::runtime_error("pinned PLE gather");
        f.Prepare();
        const bool pipeline = mapped && pass && n >= 1024;
        for (int l = 0; l < m.block_cnt; ++l) {
            if (pipeline && m.weights[l].size() == 514 && m.weights[l][2])
                fastq4::beginExpertPipeline(m.weights[l][2]->cudaData,
                    l+1 < m.block_cnt && m.weights[l+1].size() == 514 && m.weights[l+1][2] ?
                    m.weights[l+1][2]->cudaData : nullptr);
            if (f.BeginLayer(l) != Model::ForwardState::Continue ||
                f.RunAttention(l) == Model::ForwardState::Complete) fail("unexpected prefill path");
            f.RunExperts(l);
            f.EndLayer(l);
            if (pipeline) fastq4::endExpertPipeline();
            if (FastllmCudaMergeMOEUsedGraphUnsafeFallback())
                throw std::runtime_error("host expert routing");
            if (FastllmCudaGetThreadError() || FastllmCudaGetGraphError())
                throw std::runtime_error(FastllmCudaGraphLastError());
        }
        f.Finish();
        if (flash) {
            if (!mapped && !pass && !flash->PreparePrecomputeScratch(0,n,flashComb,flashProj,
                    flashBf16,flashCtx,flashHalf,flashKvHalf,flashKv))
                throw std::runtime_error("DFlash2 prefill workspace");
            auto &features = state.mtpState->dflashSession->features;
            for (auto &feature : features) {
                if (feature.dataType != FLOAT16) ToDataType(feature,FLOAT16);
            }
            if (tile == n) {
                if (!flash->PrecomputeAllKv(0,n,features,flashComb,flashProj,flashBf16,
                        flashCtx,flashHalf,flashKvHalf,flashKv))
                    throw std::runtime_error("DFlash2 prefill projection");
            } else {
                // The FC and norm are row-local. Publish the complete KV
                // tensor while reusing the same projection intermediates.
                const int cols = 2*flash->dflashLayers*flash->dflashKvHeads*128;
                flashKv.Resize({1,n,cols});
                for (int first = 0; first < n;) {
                    // The draft projection writes at least eight rows.
                    // A tiny remainder must not overrun the output view.
                    int rows = std::min(tile, n - first);
                    if (n - first > tile && n - first < tile + 8) rows -= 8;
                    std::vector<Data> slice(features.size());
                    for (size_t i=0; i<features.size(); ++i)
                        Qwen4BatchView(slice[i], features[i], first, rows);
                    Data out;
                    Qwen4BatchView(out, flashKv, first, rows);
                    if (!flash->PrecomputeAllKv(0,rows,slice,flashComb,flashProj,flashBf16,
                            flashCtx,flashHalf,flashKvHalf,out))
                        throw std::runtime_error("DFlash2 tiled prefill projection");
                    first += rows;
                }
            }
            for (auto &v : features) v.FreeSpace();
        } else if (drafts) {
            if (!targetHidden.cudaData || targetHidden.GetBytes() != hiddenBytes * n)
                fail("missing MTP prefill features");
            // Pair target row t with prompt token t+1. Leave the last
            // row pending for the next window or the first sampled ID.
            copy(target.cudaData, static_cast<unsigned char *>(targetHidden.cudaData) +
                 hiddenBytes * (n-1), hiddenBytes);
            Data features, shiftedIds;
            features.FakeFrom(targetHidden, 0);
            features.Resize({1,n-1,m.hcCount*m.embed_dim});
            shiftedIds.FakeFrom(inputIds, sizeof(float));
            shiftedIds.Resize({1,n-1});
            std::vector<int> at(n-1);
            std::iota(at.begin(),at.end(),w.start);
            m.RunMtpDraft(*state.mtpState, features, std::vector<int>(n-1,1), at,
                          nullptr, false, &shiftedIds, nullptr, nullptr, 0, nullptr, nullptr, &w.positions);
        }
        auto &logits = f.work->logits;
        if (!logits.cudaData || logits.dataType != FLOAT32 || logits.Count(0) != vocab)
            fail("invalid prefill output");
        check(cudaMemcpyAsync(promptLogits.cudaData, logits.cudaData, promptLogits.GetBytes(),
                              cudaMemcpyDeviceToDevice, stream));
        // PLE can ping-pong once per tile. Always publish at one address
        // for the next window and for the switch to indexed decode.
        auto &out = state.pleConvHistoryTensors[state.pleConvHistoryIndex];
        if (!out || out->GetBytes() != historyBytes || state.pleConvHistoryTensors[0]->cudaData != promptHistory)
            fail("invalid prefill history");
        if (out->cudaData != promptHistory)
            check(cudaMemcpyAsync(promptHistory, out->cudaData, historyBytes, cudaMemcpyDeviceToDevice, stream));
        // Owned outside ForwardState. Drop this transient before closing
        // the shared scratch group, just like the model work tensors.
        targetHidden.FreeSpace();
        if (pass) {
            session.finish(w, f);
            check(cudaGraphLaunch(w.exec, stream));
        }
        check(cudaStreamSynchronize(stream));
        checkDecodeState(state);
    }
}

void FastQ4Replay::checkDecodeState(const Model::RequestState &state) const {
    if (!state.pleConvHistoryTensors[0] ||
        state.pleConvHistoryTensors[0]->cudaData != promptHistory) fail("prefill moved PLE history");
    size_t j = 0;
    auto same = [&](const Data &v) {
        if (j >= zeros.size() || v.cudaData != zeros[j++].first) fail("prefill moved decode state");
    };
    for (int l = 0; l < m.block_cnt; ++l) if (m.IsLinearAttentionLayer(l)) {
        same(cache[l].first);
        same(cache[l].second);
    }
    for (auto &kv : state.indexerTailKeyTensors) same(*kv.second);
    for (auto &kv : state.indexerTailPositionTensors) same(*kv.second);
    if (j != zeros.size()) fail("prefill lost decode state");
}

} // namespace fastllm
