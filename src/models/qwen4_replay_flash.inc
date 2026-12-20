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
    void prepareFlashSampling(const std::vector<int> &prompt) {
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
    using Candidates = fastq4::VerifyCandidates;
    Candidates *hostCandidates = nullptr;
    FastllmDFlashKvView caches[5]{};
    void prepareFlash(Model::RequestState &state) {
        if (!state.mtpState || !state.mtpState->dflashSession || flash->dflashLayers != 5 ||
            flash->dflashHeadDim != 128 || flash->dflashKvHeads <= 0 ||
            flash->dflashSlidingWindow < 2 || flash->dflashCheckpointBlockSize > 16)
            throw std::runtime_error("unsupported DFlash2 KV layout");
        hiddenBytes = m.hcCount * m.embed_dim * sizeof(float);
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
    void appendFlash(Data &projected, int start, int n) {
        if (n < 1 || n > 8192 || !projected.cudaData || projected.dataType != BFLOAT16 ||
            std::max<size_t>(projected.GetBytes(), projected.expansionBytes) < size_t(n)*10*flash->dflashKvHeads*128*2) fail("invalid DFlash2 projection");
        auto *rows = reinterpret_cast<FastllmDFlashAcceptedRow *>(flashInput);
        for (int i=0; i<n; ++i) rows[i]={i,0,start+i,start+i};
        check(cudaMemcpyAsync(flashRows.cudaData,rows,n*sizeof(*rows),cudaMemcpyHostToDevice,cudaStreamPerThread));
        FastllmCudaDFlashWriteAcceptedKV(projected,*flashNorm,flash->dflashRopeInvFreq,
            static_cast<const FastllmDFlashAcceptedRow *>(flashRows.cudaData),
            static_cast<const FastllmDFlashKvView *>(flashViews.cudaData),
            5,n,flash->dflashKvHeads,128,flash->dflashRmsNormEps);
    }
    static float uniformDraw() {
        // Keep the largest representable draw below 1 even for RAND_MAX.
        return std::min(float(rand() / (RAND_MAX + 1.0)), 0x1.fffffep-1f);
    }
    void collectFlash(const float *logits, fastq4::VerifyFilter filter, int n) {
        if (!fastq4::collectCandidates(logits, reinterpret_cast<const uint8_t *>(device+513), filter,
                n, vocab, static_cast<float *>(samplingRows.cudaData), samplingScratch.cudaData,
                static_cast<Candidates *>(flashCandidates.cudaData), hostCandidates))
            fail("DFlash2 target candidates");
        check(cudaStreamSynchronize(cudaStreamPerThread));
    }
    int rejectFlash(const float *logits, int n, int *out) {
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
    void proposeFlash(int count) {
        const bool adaptive = adaptiveVerification();
        if (!mapped && cutoff < 0 && useFlashRejection() && rounds >= 6 && meanAccepted < 1.6f)
            count = std::min(count, 5);
        ++rounds;
        pending = 0;
        auto stream = cudaStreamPerThread;
        const int start = std::max(0, position - flash->dflashSlidingWindow + 1);
        auto *views = reinterpret_cast<FastllmDFlashKvView *>(flashInput);
        for (int l=0; l<5; ++l) {
            auto &v = views[l];
            v = caches[l];
            v.key = static_cast<unsigned char *>(v.key) + size_t(start)*128*2;
            v.value = static_cast<unsigned char *>(v.value) + size_t(start)*128*2;
            v.tokens = position-start;
        }
        auto *ids = reinterpret_cast<float *>(flashInput + sizeof(caches));
        for (int i=0; i<flashBlock; ++i) {
            ids[i] = i ? flash->dflashMaskTokenId : previousToken;
            ids[i+flashBlock] = position+i;
        }
        FastllmDFlashSelection selection{};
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
        dflash::VerificationBudget budget;
        for (int i=0; i<count; ++i) {
            if (result[i]<0 || result[i]>=vocab || result[drafts+i*flashTopK]<0) break;
            const float peak = *std::max_element(probs+i*flashTopK,probs+(i+1)*flashTopK);
            if (adaptive ? !budget.extend(i, peak) : peak < threshold) break;
            proposed[pending++] = result[i];
        }
        tried += pending;
        if (!adaptive && !pending && cutoff < 0) threshold = std::max(0.05f, threshold-0.025f);
    }
