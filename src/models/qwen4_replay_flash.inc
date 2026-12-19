    QwenDFlashRuntime *flash = nullptr;
    Data flashComb, flashProj, flashBf16, flashCtx, flashHalf, flashKvHalf, flashKv;
    Data flashCache[5][2], flashOutput, flashRows, flashViews;
    void *flashExec = nullptr, *flashPacket = nullptr;
    unsigned char *flashInput = nullptr;
    Data *flashNorm = nullptr;
    int flashStride = 0, flashBlock = 0, flashTopK = 0;
    size_t packetBytes = 0;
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
        reserveBytes(flashRows, sizeof(FastllmDFlashAcceptedRow) * 4096);
        reserveBytes(flashViews, sizeof(caches));
        check(cudaMemcpy(flashViews.cudaData,caches,sizeof(caches),cudaMemcpyHostToDevice));
        packetBytes = sizeof(caches) + 2*flashBlock*sizeof(float) + sizeof(FastllmDFlashSelection);
        size_t outputBytes = sizeof(int)*drafts*(1+2*flashTopK);
        reserveBytes(flashOutput,outputBytes);
        check(cudaMallocHost(&flashInput, std::max(packetBytes+outputBytes, flashRows.GetBytes())));
    }
    void appendFlash(Data &projected, int start, int n) {
        if (n < 1 || n > 4096 || !projected.cudaData || projected.dataType != BFLOAT16 ||
            std::max<size_t>(projected.GetBytes(), projected.expansionBytes) < size_t(n)*10*flash->dflashKvHeads*128*2) fail("invalid DFlash2 projection");
        auto *rows = reinterpret_cast<FastllmDFlashAcceptedRow *>(flashInput);
        for (int i=0; i<n; ++i) rows[i]={i,0,start+i,start+i};
        check(cudaMemcpyAsync(flashRows.cudaData,rows,n*sizeof(*rows),cudaMemcpyHostToDevice,cudaStreamPerThread));
        FastllmCudaDFlashWriteAcceptedKV(projected,*flashNorm,flash->dflashRopeInvFreq,
            static_cast<const FastllmDFlashAcceptedRow *>(flashRows.cudaData),
            static_cast<const FastllmDFlashKvView *>(flashViews.cudaData),
            5,n,flash->dflashKvHeads,128,flash->dflashRmsNormEps);
    }
    void proposeFlash(int count) {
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
        selection.temperature = threshold > 0.f ? 1.f : 0.f;
        // Each committed ID is drawn from the target. Choosing the most
        // likely proposal avoids adding an independent draft sampling error.
        selection.greedyConfidence = threshold > 0.f;
        std::memcpy(ids+2*flashBlock,&selection,sizeof(selection));
        check(cudaMemcpyAsync(flashPacket,flashInput,packetBytes,cudaMemcpyHostToDevice,stream));
        check(cudaGraphLaunch(static_cast<cudaGraphExec_t>(flashExec),stream));
        auto *result = reinterpret_cast<int *>(flashInput+packetBytes);
        check(cudaMemcpyAsync(result,flashOutput.cudaData,flashOutput.GetBytes(),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        auto *probs = reinterpret_cast<float *>(result+drafts*(flashTopK+1));
        for (int i=0; i<count; ++i) {
            if (result[i]<0 || result[i]>=vocab || result[drafts+i*flashTopK]<0) break;
            if (*std::max_element(probs+i*flashTopK,probs+(i+1)*flashTopK) < threshold) break;
            proposed[pending++] = result[i];
        }
        tried += pending;
        if (!pending && cutoff < 0) threshold = std::max(0.05f, threshold-0.025f);
    }
