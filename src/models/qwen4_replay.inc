// Included after BatchGraph and the serving cache definitions.
#include "../../app/replay.h"
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>

cudaError_t fastq4Greedy(const float *, int, void *, int *, const uint8_t *, int);

namespace fastllm {
static thread_local bool fixedCapture = false;
bool FastQ4FixedPrefillCapture() { return fixedCapture; }
struct FastQ4Replay final : fastq4::Replay {
    using Model = Qwen4ExpModel;
    using Graph = Model::BatchGraph;
    Model &m;
    std::vector<std::pair<Data, Data>> cache;
    Graph *graphs[2]{};

    // Drive the real forward path before sealing, binding both graph
    // variants to one persistent slot. No scheduler thread is needed.
    explicit FastQ4Replay(Model &model, int rows, int chunk) : m(model) {
        if (!m.servingCache) throw std::runtime_error("strict replay needs a serving cache");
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
        for (int l = 0; l < m.block_cnt; ++l) {
            if (m.IsLinearAttentionLayer(l)) {
                zero(cache[l].first);
                zero(cache[l].second);
            } else if (!Qwen4IsPagedKV(cache[l].first) || !Qwen4IsPagedKV(cache[l].second)) {
                throw std::runtime_error("strict replay requires paged KV");
            }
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
        if (!graphs[0]->usePinnedPle) openTable();
        // Force call_once, tokenizer dictionary lookups and sampling buffers
        // to be initialized even if warmup used plain greedy generation.
        // Prime the model's own once flag before the first real prompt.
        m.PromptThinkingMask(std::vector<int>{1});
        scores.resize(vocab);
        candidates.resize(vocab);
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
        preparePrefill(rows, chunk);
    }
    ~FastQ4Replay() {
        for (auto &p : parts) close(p.fd);
        if (host) cudaFreeHost(host);
        if (hostIds) cudaFreeHost(hostIds);
        if (device) cudaFree(device);
    }
    struct Part { int fd; off_t offset; int64_t end; };
    struct Input {
        int32_t token, history[2], packet[Graph::packetWords], answer;
    };
    Input *host = nullptr;
    int *device = nullptr;
    size_t historyBytes = 0;
    int vocab = 0, position = 0, p1 = 0, p2 = 0, left = 0, next = 0;
    int previousToken = -1;
    const ThinkingTokens *thinking = nullptr;
    fastq4::Sample config;
    std::vector<float> scores;
    std::vector<std::pair<float,int>> candidates;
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
        if (!x.cudaData || !x.GetBytes()) throw std::runtime_error("missing replay state");
        zeros.emplace_back(x.cudaData, x.GetBytes());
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
    // The non-greedy path uses the same top-k, top-p and repeat penalty
    // as LLMSampling, with a pre-sized candidate array and history ring.
    int sampleHost(int mask) {
        if (config.repetition != 1.f) {
            for (int i = 0; i < std::min(64, generated); ++i) {
                auto &score = scores[last[i]];
                score = score < 0 ? score * config.repetition : score / config.repetition;
            }
        }
        int k = std::clamp(config.top_k, 1, vocab);
        float inv = config.temperature > 0 ? 1.f/config.temperature : 1.f;
        int count = 0;
        for (int i = 0; i < vocab; ++i) {
            if (!(blocked[i] & mask) && std::isfinite(scores[i]))
                candidates[count++] = {-scores[i]*inv, i};
        }
        if (!count) fail("no valid candidate");
        k = std::min(k, count);
        std::partial_sort(candidates.begin(), candidates.begin()+k, candidates.begin()+count);
        if (k == 1) return candidates[0].second;
        float sum = 0;
        for (int i = 0; i < k; ++i) {
            scores[i] = expf(candidates[0].first - candidates[i].first);
            sum += scores[i];
        }
        float total = 0;
        for (int i = 0; i < k; ++i) {
            scores[i] /= sum;
            total += scores[i];
            if (total > config.top_p) { k = i+1; break; }
        }
        float pick = (rand() % 10001) * 0.0001f * total;
        for (int i = 0; i < k-1; ++i)
            if ((pick -= scores[i]) <= 0) return candidates[i].second;
        return candidates[k-1].second;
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
        if (!sample) {
            check(cudaStreamSynchronize(stream));
            return;
        }
        selectToken(static_cast<const float *>(g.logits.cudaData));
    }
    void selectToken(const float *logits) {
        auto stream = cudaStreamPerThread;
        const int mask = (config.force ? 1 : 0) | (thinking ? 2 : 0);
        if (config.top_k == 1 && config.repetition == 1.f) {
            check(fastq4Greedy(logits, vocab, device, device+512,
                           reinterpret_cast<const uint8_t *>(device+513), mask));
            check(cudaMemcpyAsync(&host->answer, device+512, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            next = host->answer;
        } else {
            check(cudaMemcpyAsync(scores.data(), logits, vocab * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            next = sampleHost(mask);
        }
        if (next < 0 || next >= vocab) fail("no valid candidate");
    }
    int launch(const std::vector<int> &ids, const fastq4::Sample &s) override {
        if (left || ids.empty() || s.limit <= 0 || ids.size()+s.limit > size_t(m.max_positions) ||
            !std::isfinite(s.temperature) || s.temperature < 0 || !(s.repetition > 0) ||
            !std::isfinite(s.repetition) || !(s.top_p > 0 && s.top_p <= 1))
            return -1;
        reset();
        generated = 0;
        config = s;
        if (s.temperature == 0) config.top_k = 1;
        else if (s.top_k <= 0) config.top_k = vocab;
        left = s.limit;
        thinking = m.PromptThinkingMask(ids);
        for (auto &w : windows) {
            if (w->start + w->rows > ids.size()) break;
            prefill(ids, *w);
        }
        replayedPrefillRows = position;
        for (size_t i = position; i < ids.size(); ++i) step(ids[i], i+1 == ids.size());
        return 0;
    }
    int fetch(int *ids, int *stats) override {
        stats[0] = stats[1] = stats[2] = 0;
        if (!left) return -1;
        if (generated) step(previousToken, true);
        if (!config.force && (blocked[next] & 1)) {
            left = 0;
            return -1;
        }
        if (thinking && next == thinking->close) thinking = nullptr;
        last[generated++ % 64] = previousToken = *ids = next;
        --left;
        return 1;
    }
    void cancel() override { left = 0; }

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
    void preparePrefill(int rows, int chunk) {
        if (rows < 0 || rows > m.max_positions || chunk < 1) fail("prefill shape");
        const int width = std::min({rows, chunk, 4096});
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
        FastllmCudaGraphScratchGroup group(&windows);
        FastllmCudaGraphPreparation preparation;
        struct Scope {
            Scope() { fixedCapture = true; }
            ~Scope() { fixedCapture = false; }
        } scope;
        int start = 0;
        while (rows - start >= 16 && windows.size() < 32) {
            const int n = std::min(rows - start, width);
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
                break;
            }
            // Verify the actual device contents after a warm replay. Reuse
            // the sampling buffer before sealing (one read per window).
            if (n > vocab) fail("prefill position capacity");
            check(cudaMemcpy(scores.data(), window->positions.cudaData, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (!std::equal(pos.begin(), pos.end(), scores.begin())) fail("invalid prefill positions");
            windows.emplace_back(std::move(window));
            start += n;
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
            state.processedTokens.clear();
            state.previousToken1 = state.previousToken2 = m.eosToken;
            state.pleConvHistoryIndex = 0;
            check(cudaMemsetAsync(promptHistory, 0, historyBytes, stream));
            check(cudaStreamSynchronize(stream));
            Model::ForwardState f(m, ExecutionMode::Gpu, 1, ids, mask, w.positions, cache, cfg, lastTokens,
                nullptr, nullptr, nullptr, nullptr, nullptr, false, false, false, &tokens, false, nullptr, nullptr);
            f.work->fixedPrefill = true;
            f.work->pleGraphEmbedding.FakeFrom(ple, 0);
            f.work->pleGraphEmbedding.Resize({1, n, m.pleEmbedDim});
            FastllmCudaAllocationRecorder record(pass ? nullptr : &requests);
            // End capture before the ForwardState releases any temporaries.
            Capture session;
            FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
            if (pass) session.begin(requests);
            if (hostPinnedIds && !FastllmCudaQwen4GatherPinnedPle(m.pinnedPleCtx,
                    static_cast<int *>(pinnedIds.cudaData) + 2, pinnedIds.cudaData, ple.cudaData, n))
                throw std::runtime_error("pinned PLE gather");
            f.Prepare();
            for (int l = 0; l < m.block_cnt; ++l) {
                if (f.BeginLayer(l) != Model::ForwardState::Continue ||
                    f.RunAttention(l) == Model::ForwardState::Complete) fail("unexpected prefill path");
                f.RunExperts(l);
                f.EndLayer(l);
                if (FastllmCudaMergeMOEUsedGraphUnsafeFallback())
                    throw std::runtime_error("host expert routing");
                if (FastllmCudaGetThreadError() || FastllmCudaGetGraphError())
                    throw std::runtime_error(FastllmCudaGraphLastError());
            }
            f.Finish();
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
        position += w.rows;
        history = promptHistory;
        if (position == ids.size()) selectToken(static_cast<const float *>(promptLogits.cudaData));
        else check(cudaStreamSynchronize(stream));
    }
};
}
std::unique_ptr<fastq4::Replay> fastq4::prepareReplay(fastllm::Qwen4ExpModel &model, int rows, int chunk) {
    return std::make_unique<fastllm::FastQ4Replay>(model, rows, chunk);
}
