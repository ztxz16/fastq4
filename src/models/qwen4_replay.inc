// Included after BatchGraph and the serving cache definitions.
#include "../../app/replay.h"
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>

cudaError_t q4Greedy(const float *, int, void *, int *, const uint8_t *, int);

namespace fastllm {
struct Q4Replay final : q4::Replay {
    using Model = Qwen4ExpModel;
    using Graph = Model::BatchGraph;
    Model &m;
    std::vector<std::pair<Data, Data>> cache;
    Graph *graphs[2]{};

    // Drive the real forward path before sealing, binding both graph
    // variants to one persistent slot. No scheduler thread is needed.
    explicit Q4Replay(Model &model) : m(model) {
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
    }
    ~Q4Replay() {
        for (auto &p : parts) close(p.fd);
        if (host) cudaFreeHost(host);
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
    q4::Sample config;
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
        fprintf(stderr, "q4 strict replay failed: %s\n", why);
        _exit(1);
    }
    static void check(cudaError_t rc) { if (rc != cudaSuccess) fail(cudaGetErrorString(rc)); }
    void reset() {
        for (auto &v : zeros) check(cudaMemsetAsync(v.first, 0, v.second, cudaStreamPerThread));
        history = nullptr;
        position = 0;
        p1 = p2 = m.eosToken;
    }
    void gather(int token) {
        const int shifted[] = {token, p1, p2};
        auto *dst = reinterpret_cast<float *>(host + 1);
        for (int h = 0; h < m.ngramHeads; ++h) {
            int64_t index = m.PLEHashRow(shifted, h);
            auto it = std::upper_bound(parts.begin(), parts.end(), index,
                [](int64_t i, const Part &p) { return i < p.end; });
            if (index < 0 || it == parts.end()) fail("PLE index");
            if (it != parts.begin()) index -= (it-1)->end;
            size_t done = 0;
            while (done < row.size()) {
                ssize_t n = pread(it->fd, row.data()+done, row.size()-done,
                                  it->offset + index*row.size()+done);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) fail("short PLE read");
                done += n;
            }
            if (gguf) gguf(row.data(), dst, m.ngramHeadDim);
            else if (bf16) {
                for (int i = 0; i < m.ngramHeadDim; ++i) {
                    uint16_t bits;
                    std::memcpy(&bits, row.data()+i*2, 2);
                    dst[i] = BFloat16BitsToFloat32(bits);
                }
            } else for (int i = 0; i < m.ngramHeadDim; ++i) dst[i] = lookup[row[i]];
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
            gather(token);
            upload(g.pleEmbeddings.cudaData, host+1, m.pleEmbedDim * sizeof(float));
        }
        AdvancePLEHistory(token, m.eosToken, p1, p2);
        ++position;
        check(cudaGraphLaunch(static_cast<cudaGraphExec_t>(g.residentExec), stream));
        if (!sample) {
            check(cudaStreamSynchronize(stream));
            return;
        }
        const int mask = (config.force ? 1 : 0) | (thinking ? 2 : 0);
        if (config.top_k == 1 && config.repetition == 1.f) {
            check(q4Greedy(static_cast<const float *>(g.logits.cudaData), vocab, device, device+512,
                           reinterpret_cast<const uint8_t *>(device+513), mask));
            check(cudaMemcpyAsync(&host->answer, device+512, sizeof(int), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            next = host->answer;
        } else {
            check(cudaMemcpyAsync(scores.data(), g.logits.cudaData, vocab * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            next = sampleHost(mask);
        }
        if (next < 0 || next >= vocab) fail("no valid candidate");
    }
    int launch(const std::vector<int> &ids, const q4::Sample &s) override {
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
        for (size_t i = 0; i < ids.size(); ++i) step(ids[i], i+1 == ids.size());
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
};
}
std::unique_ptr<q4::Replay> q4::prepareReplay(fastllm::Qwen4ExpModel &model) {
    return std::make_unique<fastllm::Q4Replay>(model);
}
