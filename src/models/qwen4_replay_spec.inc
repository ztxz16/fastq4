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
    struct Binding {
        Graph *g = nullptr;
        Data table;
    };
    Binding draftGraph[2][2];
    Graph &selectGraph(int phase, int rows, int layout) {
        auto &entry = m.servingBatchState->graphs.at(phase).at(Model::RequestBatchState::IndirectKey(1, rows));
        for (auto &p : entry.graphs[!layout]) {
            if (p && p->CanReplay() && !p->HasSplitPleGraph() && !p->staged &&
                p->requests.size() == 1 && p->requests[0]->rows == rows) return *p;
        }
        throw std::runtime_error("missing speculative graph");
    }
    void bindQsa(Graph &g, int l, void *table, Data &k, Data &v, Model::RequestState &st, bool indexed) {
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
    void prepareSpeculation(Model::RequestState &state) {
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
                b.g = &g;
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
    Graph &runDraft(int start, const int *tokens, int n, const void *features) {
        bool full = n > 1 || drafts == 1;
        int rows = full ? drafts+1 : 1;
        auto *b = &draftGraph[full][!qwen4::QsaFitsIndexBudget(start, rows, m.indexerBudget)];
        if (!b->g) b = &draftGraph[full][b == &draftGraph[full][0]];
        auto &g = *b->g;
        auto &a = g.requests[0]->attention;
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
        copy(g.hidden.cudaData, features, hiddenBytes*n);
        for (int i=n; i<rows; ++i)
            copy(static_cast<unsigned char *>(g.hidden.cudaData)+i*hiddenBytes,
                 static_cast<const unsigned char *>(features)+(n-1)*hiddenBytes, hiddenBytes);
        copy(g.indirectSpecUpload.storage.cudaData, b->table.cudaData, b->table.GetBytes());
        upload(g.tokenUpload.storage.cudaData, in.tokens, rows*sizeof(float));
        upload(a.positionIds.cudaData, in.positions, rows*sizeof(float));
        upload(a.decodeMeta.cudaData, in.meta, sizeof(in.meta));
        if (!g.Replay()) fail("draft launch");
        return g;
    }
    void saveTail(bool save) {
        auto *at = static_cast<unsigned char *>(tailSnapshot.cudaData);
        for (auto &v : draftTails) {
            if (save) copy(at, v.first, v.second);
            else copy(v.first, at, v.second);
            at += v.second;
        }
    }
    void propose(int count) {
        pending = 0;
        ++rounds;
        auto *source = target.cudaData;
        for (int i = 0; i < count; ++i) {
            auto &g = i ? runDraft(position - 1 + i, proposed+i-1, 1, source)
                        : runDraft(position-committed, shifted, committed, source);
            if (!i) saveTail(true);
            auto *logits = static_cast<const float *>(g.logits.cudaData);
            check(fastq4Greedy(logits, vocab, device, device+512, reinterpret_cast<const uint8_t *>(device+513), 0));
            check(cudaMemcpyAsync(&host->answer, device+512, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            if (threshold > 0.f) {
                check(fastq4Confidence(logits, vocab, device+512, reinterpret_cast<float *>(device)));
                check(cudaMemcpyAsync(&verifyInput->peak, device, sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            }
            check(cudaStreamSynchronize(cudaStreamPerThread));
            if (host->answer < 0 || host->answer >= vocab) fail("invalid draft");
            if (threshold > 0.f && verifyInput->peak < threshold) {
                if (!i && cutoff < 0) threshold = std::max(0.05f, threshold-0.025f);
                break;
            }
            proposed[pending++] = host->answer;
            source = g.finalHidden.cudaData;
        }
        tried += pending;
        saveTail(false);
    }
    struct Verification : Binding {
        std::vector<FastllmCudaQwen4LinearUpdate> updates;
        Data entries;
        fastq4::VerifyLayout layout{};
        void *residual = nullptr;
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
    static void reserveBytes(Data &v, size_t bytes) {
        if (!bytes || bytes > INT_MAX || !Qwen4PrepareDecodeGraphWorkspace(v, INT8, {int(bytes)}, 0))
            throw std::runtime_error("cannot reserve strict graph workspace");
    }
    void prepareVerify(Model::RequestState &state) {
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
                b.g = &g;
                auto &a = *g.requests[0];
                auto &v = a.attention.verification;
                auto &residual = g.LayerScratch(m.block_cnt - 1).residual;
                b.residual = residual.cudaData;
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
    bool emit(int *dst) {
        if (!config.force && (blocked[next] & 1)) { left=0; return false; }
        if (thinking && next == thinking->close) thinking = nullptr;
        if (maskDraft) coverage.observe(hostMask[next / 512] & (1u << ((next / 16) % 32)));
        last[generated++ % 64] = previousToken = *dst = next;
        --left;
        return true;
    }
    // Prompt tails already supply every input ID. They can use the same
    // causal verification graph without proposing, sampling or rolling back.
    Verification &runVerification(int n, const int *prompt) {
        const bool indexed = !qwen4::QsaFitsIndexBudget(position, n, m.indexerBudget);
        auto &b = verifyGraph[n][indexed].g ? verifyGraph[n][indexed] : verifyGraph[n][!indexed];
        auto &g = *b.g;
        auto &a = *g.requests[0];
        auto &in = *verifyInput;
        auto stream = cudaStreamPerThread;
        auto upload = [stream](void *to, const void *from, size_t bytes) {
            check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream));
        };
        in.history[0] = p1;
        in.history[1] = p2;
        int prev = p1, before = p2;
        for (int i=0; i<n; ++i) {
            in.ids[i] = prompt ? prompt[i] : (i ? proposed[i-1] : previousToken);
            in.pos[i] = position+i;
            if (!g.usePinnedPle)
                gather(in.ids[i], reinterpret_cast<float *>(verifyInput+1)+size_t(i)*m.pleEmbedDim, prev, before, row);
            AdvancePLEHistory(in.ids[i], m.eosToken, prev, before);
        }
        in.meta[0]=position;
        in.meta[1]=n;
        copy(g.indirectSpecUpload.storage.cudaData,b.table.cudaData,b.table.GetBytes());
        if (!history) {
            if (!prompt) fail("missing verification history");
            history = privateHistory.cudaData;
            check(cudaMemsetAsync(history, 0, historyBytes, stream));
        }
        copy(historyBackup.cudaData, history, historyBytes);
        copy(a.pleConvHistoryIn.cudaData, history, historyBytes);
        if (!prompt && !fastq4::saveVerifyState(b.layout)) fail("verification checkpoint");
        upload(g.tokenUpload.storage.cudaData,in.ids,n*sizeof(int));
        upload(a.attention.positionIds.cudaData,in.pos,n*sizeof(float));
        upload(a.attention.decodeMeta.cudaData,in.meta,sizeof(in.meta));
        if (g.usePinnedPle) upload(g.pleHistoryUpload.storage.cudaData,in.history,sizeof(in.history));
        else upload(a.ple.cudaData, verifyInput+1, a.ple.GetBytes());
        if (!g.Replay()) fail("verification launch");
        return b;
    }
    void commitVerification(Verification &b, int rows, int evaluated) {
        auto &g = *b.g;
        auto &a = *g.requests[0];
        FastllmCudaQwen4LaunchLinearUpdates(b.updates, rows, nullptr, 0);
        // Complete QSA groups have already been published by verification.
        if (rows < evaluated && !fastq4::repairVerifyTail(b.layout, position, rows))
            fail("verification tail repair");
        auto *dst = static_cast<unsigned char *>(privateHistory.cudaData);
        const size_t added = std::min(historyBytes, hiddenBytes * rows);
        const size_t kept = historyBytes - added;
        if (kept) copy(dst, static_cast<unsigned char *>(historyBackup.cudaData) + added, kept);
        auto *norm = static_cast<unsigned char *>(a.attention.verification.pleNormalized.cudaData);
        copy(dst + kept, norm + hiddenBytes * rows - added, added);
        history = dst;
        if (flash) appendFlash(g.dflashPreAllKv, position, rows);
        else copy(target.cudaData, b.residual, rows * hiddenBytes);
        for (int i = 0; i < rows; ++i) AdvancePLEHistory(verifyInput->ids[i], m.eosToken, p1, p2);
        position += rows;
        check(cudaStreamSynchronize(cudaStreamPerThread));
    }
    int verify(int *out, int n) {
        auto &b = runVerification(n, nullptr);
        auto &g = *b.g;
        int matched = 0;
        committed = 0;
        const auto *logits = static_cast<const float *>(g.logits.cudaData);
        const int acceptedPrefix = flash && useFlashRejection() ? rejectFlash(logits,n,shifted) : -1;
        for (int i=0; i<n; ++i) {
            if (acceptedPrefix >= 0) next = shifted[i];
            else selectToken(logits+i*vocab);
            if (!emit(out+i)) break;
            shifted[committed++] = next;
            if (acceptedPrefix >= 0 ? i == acceptedPrefix : (i+1 == n || next != proposed[i])) break;
            ++matched;
        }
        accepted += matched;
        if (cutoff < 0 && !adaptiveVerification()) {
            if (acceptedPrefix >= 0)
                meanAccepted += (matched-meanAccepted) / std::min(rounds, 8);
            threshold = std::clamp(threshold +
                    (matched == n-1 ? -0.025f : matched == 0 ? 0.025f : 0.f), 0.05f, 0.7f);
        }
        if (left) commitVerification(b, committed, n);
        return committed ? committed : -1;
    }
