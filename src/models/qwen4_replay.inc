// Included after BatchGraph and the serving cache definitions.
#include "../../app/replay.h"
#include "devices/cuda/mapped-experts.h"
#include "devices/cuda/fastllm-dflash-graph.h"
#include "devices/cuda/fastq4-verify.h"
#include "devices/cuda/fastq4-state.h"
#include "utils/dflash_sampling.h"
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>

cudaError_t fastq4Filter(const float *, float *, int, const uint8_t *, int);
cudaError_t fastq4Confidence(const float *, int, int *, float *);
cudaError_t fastq4Greedy(const float *, int, void *, int *, const uint8_t *, int);

namespace fastllm {
static thread_local bool fixedCapture = false;
bool FastQ4FixedPrefillCapture() { return fixedCapture; }
struct FastQ4Replay {
    using Model = Qwen4ExpModel;
    using Graph = Model::BatchGraph;
    Model &m;
    bool mapped = false, verifyTail = false;
    std::vector<std::pair<Data, Data>> cache;
    Graph *graphs[2]{};

    // Each slot has its own serving pages, recurrent state and PLE history.
    // Only the descriptor table of a resident graph is rebound on a switch.
    int handle = -1, replayedPrefillRows = 0, cached = 0;
    Data descriptors[2], privateHistory, snapshot;
    std::vector<int> prefixIds;
    int prefixLength = 0, prefixP1 = 0, prefixP2 = 0;
    const float *logitSource = nullptr;
    static void copy(void *dst, const void *src, size_t bytes) {
        if (dst != src) check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    void bind() {
        for (int i = 0; i < 2; ++i) if (descriptors[i].cudaData)
            copy(graphs[i]->indirectSpecUpload.storage.cudaData, descriptors[i].cudaData, descriptors[i].GetBytes());
    }
    // A prompt checkpoint is valid while all of its KV pages are left
    // untouched. Appended tokens may overwrite the tail and GDN buffers.
    void checkpoint(bool save) {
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
    // A live source may be decoding. Only read its immutable prompt
    // checkpoint and the pages covering the prompt. Destinations own all
    // their pages, including the partial tail, so no COW or allocator is needed.
    std::vector<const Data *> pageTables;
    void clonePrefix(const FastQ4Replay &source) {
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
            const int start = std::max(0, rows - flash->dflashSlidingWindow);
            for (int l=0; l<5; ++l) for (int k=0; k<2; ++k)
                for (int h=0; h<flash->dflashKvHeads; ++h) {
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
    int match(const std::vector<int> &ids) const {
        return prefixLength && ids.size() >= size_t(prefixLength) &&
            std::equal(prefixIds.begin(), prefixIds.begin() + prefixLength, ids.begin()) ? prefixLength : 0;
    }
    explicit FastQ4Replay(Model &model, int rows, int chunk, bool multi, bool prefix, int count, float threshold, bool variable) : m(model), drafts(count), cutoff(threshold) {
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
        verifyTail = mapped && variable && flash;
        preparePrefill(rows, chunk, variable);
    }
    #include "qwen4_replay_spec.inc"
    #include "qwen4_replay_flash.inc"
    ~FastQ4Replay() {
        for (auto &p : parts) close(p.fd);
        if (hostMask) cudaFreeHost(hostMask);
        if (flashInput) cudaFreeHost(flashInput);
        if (specInput) cudaFreeHost(specInput);
        if (verifyInput) cudaFreeHost(verifyInput);
        if (host) cudaFreeHost(host);
        if (hostIds) cudaFreeHost(hostIds);
        if (device) cudaFree(device);
    }
    struct Part { int fd; off_t offset; int64_t end; };
    struct Sampling {
        uint64_t seed, offset;
        int k, ids[64], answer;
        float temperature, p, factors[64], token;
    };
    struct Input {
        Sampling sampling;
        int32_t token, history[2], packet[Graph::packetWords], answer;
    };
    Input *host = nullptr;
    int *device = nullptr;
    size_t historyBytes = 0;
    int vocab = 0, position = 0, p1 = 0, p2 = 0, left = 0, next = 0;
    int previousToken = -1;
    const ThinkingTokens *thinking = nullptr;
    fastq4::Sample config;
    Data samplingRows, samplingScratch, samplingParams;
    size_t samplingBytes = 0;
    std::vector<uint8_t> blocked;
    int last[64]{};
    int generated = 0;
    void block(int id, int mask) {
        if (id >= 0 && id < vocab) blocked[id] |= mask;
    }
    int openToken() {
        const auto &tok = m.weight.tokenizer;
        for (auto &item : tok.tokenizerConfig["added_tokens_decoder"].object_items())
            if (item.second["content"].string_value() == "<think>") return std::stoi(item.first);
        auto it = tok.stringToTokenDict.find("<think>");
        return it == tok.stringToTokenDict.end() ? -1 : it->second;
    }
    ggml_to_float_t gguf = nullptr;
    bool bf16 = false;
    void *history = nullptr;
    float lookup[256];
    std::vector<uint8_t> row;
    std::vector<Part> parts;
    std::vector<std::pair<void *,size_t>> zeros;
    void zero(Data &x) {
        if (!x.cudaData || (!x.GetBytes() && !x.expansionBytes)) throw std::runtime_error("missing replay state");
        zeros.emplace_back(x.cudaData, x.isFake && x.expansionBytes ? x.expansionBytes : x.GetBytes());
    }
    void openTable() {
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
    [[noreturn]] static void fail(const char *why) {
        fprintf(stderr, "fastq4 strict replay failed: %s\n", why);
        _exit(1);
    }
    static void check(cudaError_t rc) {
        if (rc == cudaSuccess) return;
        if (fixedCapture && (rc == cudaErrorStreamCaptureUnsupported || rc == cudaErrorStreamCaptureInvalidated))
            throw std::runtime_error(cudaGetErrorString(rc));
        fail(cudaGetErrorString(rc));
    }
    void reset() {
        for (auto &v : zeros) check(cudaMemsetAsync(v.first, 0, v.second, cudaStreamPerThread));
        history = nullptr;
        position = 0;
        for (auto &v : draftTails) check(cudaMemsetAsync(v.first, 0, v.second, cudaStreamPerThread));
        p1 = p2 = m.eosToken;
    }
    void gather(int token, float *dst, int prev, int before, std::vector<uint8_t> &buf) {
        const int shifted[] = {token, prev, before};
        for (int h = 0; h < m.ngramHeads; ++h) {
            int64_t index = m.PLEHashRow(shifted, h);
            auto it = std::upper_bound(parts.begin(), parts.end(), index,
                [](int64_t i, const Part &p) { return i < p.end; });
            if (index < 0 || it == parts.end()) fail("PLE index");
            if (it != parts.begin()) index -= (it-1)->end;
            size_t done = 0;
            while (done < buf.size()) {
                ssize_t n = pread(it->fd, buf.data()+done, buf.size()-done,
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
    // Preserve prompt logits and speculative rows. Combine duplicate IDs
    // before applying the last-64-token repetition penalty in parallel.
    void sampleDevice(const float *logits, int mask) {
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
        if (!FastllmCudaTopKFirstSamplingToDeviceWithRng(row, row+vocab, &params->temperature,
                &params->k, &params->p, params->ids, params->factors, n, &params->answer,
                &params->token, 1, vocab, &params->seed, &params->offset,
                samplingScratch.cudaData, samplingBytes)) fail("target sampling");
        check(cudaMemcpyAsync(&host->answer, &params->answer, sizeof(int), cudaMemcpyDeviceToHost, stream));
    }
    void step(int token, bool sample) {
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
    void selectToken(const float *logits) {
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
    int launch(const std::vector<int> &ids, const fastq4::Sample &s, const FastQ4Replay *source) {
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
        if (flash && mapped) prepareDraftMask(ids);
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
                selectToken(static_cast<const float *>(b.g->logits.cudaData) + (n - 1) * vocab);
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
    int fetch(int *ids, int capacity, int *stats) {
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

    // The scheduler stays outside the sealed region. The only runtime inputs
    // of each contiguous window are IDs, PLE rows and the preceding KV state.
    // Use absolute offsets for RoPE, causal masks and compressed QSA tails.
    struct Window {
        int start, rows;
        Data positions;
        cudaGraphExec_t exec = nullptr;
        std::vector<void *> pins;
        Window(int start, int rows, const std::vector<float> &pos)
            : start(start), rows(rows), positions(FLOAT32, {1, rows}, pos) {
            // Two arguments with {0} select ToDevice(device, bool) and
            // skip the copy. Every captured RoPE kernel needs absolute IDs.
            positions.ToDevice(CUDA, std::vector<int>{0}, true);
        }
        ~Window() {
            if (exec) cudaGraphExecDestroy(exec);
            if (!pins.empty()) FastllmCudaGraphMemoryPoolRelease(pins);
        }
    };
    struct ReadTask final : MultiThreadBaseOp {
        FastQ4Replay *owner;
        int start, end, offset;
        const int *ids;
        std::vector<uint8_t> buf;
        void Run() override {
            const int eos = owner->m.eosToken;
            int prev = start ? ids[start - 1] : eos;
            int before = start > 1 && prev != eos ? ids[start - 2] : eos;
            for (int i = start; i < end; ++i) {
                owner->gather(ids[i], owner->hostPle + size_t(i - offset) * owner->m.pleEmbedDim,
                              prev, before, buf);
                AdvancePLEHistory(ids[i], eos, prev, before);
            }
        }
    };
    AliveThreadPool *pool = nullptr;
    std::vector<ReadTask> readers;
    float *hostIds = nullptr, *hostPle = nullptr;
    int *hostPinnedIds = nullptr;
    Data inputIds, pinnedIds, ple, promptLogits;
    void *promptHistory = nullptr;
    std::vector<std::unique_ptr<Window>> windows;

    // Only the eager probe and capture may decline a window. Once launched,
    // a CUDA failure or a change in persistent state is always fatal.
    struct Capture {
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
    // Reject graphs that would depend on temporary host storage, CPU work,
    // or graph-internal allocations. All I/O copies are submitted explicitly.
    static void checkGraph(cudaGraph_t graph) {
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
    void preparePrefill(int rows, int chunk, bool variable) {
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
        if (mapped && width >= 512 && start) {
            // Plan shorter requests from most to least significant bit.
            // A remainder n can only follow a multiple of 2*n within a
            // full window. All positions and KV tail lengths stay absolute.
            for (int n = 4096; n >= 128 && windows.size() < 32; n /= 2) {
                if (n >= width) continue;
                if (!variable) {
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
    void capture(Window &w, Model::RequestState &state) {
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
    void checkDecodeState(const Model::RequestState &state) const {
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
    void prefill(const std::vector<int> &ids, const Window &w) {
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
};
}
namespace fastq4 {
// One submission thread owns the per-thread CUDA stream. Handles can be
// interleaved, but a caller cannot fetch from a slot after it was recycled.
class ReplaySlots final : public Replay {
    using Slot = fastllm::FastQ4Replay;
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
    ReplaySlots(fastllm::Qwen4ExpModel &m, int rows, int chunk, int count, bool prefix, int drafts, float threshold, bool variable) {
        if (int64_t(m.max_positions) * count > m.tokensLimit)
            throw std::runtime_error("insufficient strict KV pool for batch times context");
        for (int i = 0; i < count; ++i)
            slots.emplace_back(new Slot(m, rows, chunk, count > 1, prefix, drafts, threshold, variable));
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
std::unique_ptr<Replay> prepareReplay(fastllm::Qwen4ExpModel &m, int rows, int chunk, int count, bool prefix, int drafts, float threshold, bool variable) {
    return std::make_unique<ReplaySlots>(m, rows, chunk, count, prefix, drafts, threshold, variable);
}
}
