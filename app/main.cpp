#include "cli.h"
#include "memory.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace q4 {
namespace {
double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void help() {
    std::puts(R"(q4 MODEL [--prompt TEXT | --file PATH | --ids PATH | --serve PORT] [options]
    MODEL                  Qwen4 HF directory or GGUF file
    --tokenizer DIR        tiktoken.model and tokenizer_config.json (defaults to MODEL)
    --raw                  ordinary text, no chat template
    --system TEXT          system message
    --effort MODE          off | low | high (default) | xhigh
    --encode-only          print token IDs without loading weights
    --output-ids           print generated IDs instead of text
    --bench N              force N decoding tokens, report latency and throughput
    --runs N               repeat the same request(s) without reloading
    --parallel N           launch N simultaneous requests in benchmark
    --max-tokens N         stop after N tokens or EOS (default 128)
    --temperature F --top-k N --top-p F --repeat-penalty F
    --context N --chunk N --batch N --threads N --no-graph --prefix
    --mtp N                0..8 drafts (default 0)
    --draft-min-p P        0..1 | auto
    --dflash DIR --block N external draft and block size
    --tp N --dp N          tensor and attention parallelism
    --projection TYPE      auto | fp8 | fp4
    --precision TYPE       auto | w4a4 | w4a8 | fp8 | fp16 | bf16
    --activation TYPE      fp16 | bf16
    --kv TYPE              fp16 | bf16 | fp8
    --ngram DEVICE         disk | cpu | cuda:0
    --moe DEVICE           cuda:0 | cpu | numas | disk
    --layers N --expert-mib N --resident N
    --mtp-file PATH --vision PATH    GGUF companion files
    --serve PORT           OpenAI text HTTP on 127.0.0.1
    --bind ADDRESS         explicit IPv4 listen address)");
}

std::string fileContents(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), {}};
}
Options parse(int argc, char **argv) {
    Options o;
    Plan &p = o.plan;
    Sample &s = o.sample;
    p.model = argv[1];
    bool sampling = false, explicitK = false;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc) throw std::invalid_argument("missing value for " + k);
            return argv[i];
        };
        auto integer = [&](int min = 1, int max = 1 << 24) {
            auto v = value();
            size_t end;
            int n = std::stoi(v, &end);
            if (end != v.size() || n < min || n > max) throw std::invalid_argument("invalid " + k);
            return n;
        };
        auto real = [&]() {
            auto v = value();
            size_t end;
            auto x = std::stof(v, &end);
            if (!std::isfinite(x) || end != v.size()) throw std::invalid_argument("invalid " + k);
            return x;
        };
        if (k == "--prompt") o.prompt = value();
        else if (k == "--file") o.prompt = fileContents(value());
        else if (k == "--system") o.system = value();
        else if (k == "--ids") o.ids = value();
        else if (k == "--raw") o.raw = true;
        else if (k == "--encode-only") o.encodeOnly = true;
        else if (k == "--output-ids") o.outputIds = true;
        else if (k == "--effort") o.effort = value();
        else if (k == "--serve") o.port = integer(1, 65535);
        else if (k == "--bind") o.bind = value();
        else if (k == "--bench") { o.benchmark = s.force = true; s.limit = integer(); }
        else if (k == "--runs") o.runs = integer();
        else if (k == "--parallel") o.parallel = integer(1, 512);
        else if (k == "--max-tokens") s.limit = integer();
        else if (k == "--top-k") { s.top_k = integer(0); explicitK = sampling = true; }
        else if (k == "--temperature") { s.temperature = real(); sampling = true; }
        else if (k == "--top-p") { s.top_p = real(); sampling = true; }
        else if (k == "--repeat-penalty") s.repetition = real();
        else if (k == "--batch") p.batch = integer(1, 512);
        else if (k == "--threads") p.threads = integer(1, 1024);
        else if (k == "--context") p.context = integer(32);
        else if (k == "--chunk") p.chunk = integer(1, 131072);
        else if (k == "--no-graph") p.graph = false;
        else if (k == "--prefix") p.prefix = true;
        else if (k == "--tp") p.tp = integer(1, 64);
        else if (k == "--dp") p.dp = integer(1, 2);
        else if (k == "--projection") p.projection = value();
        else if (k == "--precision") p.precision = value();
        else if (k == "--activation") p.activation = value();
        else if (k == "--kv") p.kv = value();
        else if (k == "--mtp") p.mtp = integer(0, 8);
        else if (k == "--draft-min-p") p.min_p = value();
        else if (k == "--dflash") p.draft = value();
        else if (k == "--block") p.block = integer(1, 128);
        else if (k == "--mtp-file") p.mtp_file = value();
        else if (k == "--vision") p.vision = value();
        else if (k == "--tokenizer") p.tokenizer = value();
        else if (k == "--ngram") p.ngram = value();
        else if (k == "--moe") p.moe = value();
        else if (k == "--layers") p.layers = integer(0, 4096);
        else if (k == "--expert-mib") p.experts = uint64_t(integer(0)) << 20;
        else if (k == "--resident") p.resident = integer();
        else throw std::invalid_argument("unknown option " + k);
    }
    if (s.temperature < 0 || s.top_p <= 0 || s.top_p > 1 || s.repetition <= 0)
        throw std::invalid_argument("invalid sampling parameters");
    if (!explicitK && (sampling || (o.port && !o.benchmark))) s.top_k = 20;
    if (!s.top_k) s.top_k = 248320;
    if (s.temperature == 0) s.top_k = 1;
    if (!p.draft.empty() && p.mtp) throw std::invalid_argument("choose MTP or DFlash2");
    if (p.dp > p.tp || p.resident > p.context) throw std::invalid_argument("invalid parallel or KV layout");
    if (p.min_p != "auto") {
        size_t end;
        float f = std::stof(p.min_p, &end);
        if (end != p.min_p.size() || !(f >= 0 && f <= 1)) throw std::invalid_argument("bad draft threshold");
    }
    if (p.tokenizer.empty() && std::filesystem::is_directory(p.model)) p.tokenizer = p.model;
    if (p.tokenizer.empty() && (o.ids.empty() || (!o.outputIds && !o.benchmark)))
        throw std::invalid_argument("specify --tokenizer for GGUF text");
    if (o.parallel > 1 && !o.benchmark) throw std::invalid_argument("--parallel requires --bench");
    p.batch = std::max(p.batch, o.parallel);
    p.chunk = std::min(p.chunk, p.context - 8);
    if (!o.port && o.prompt.empty() && o.ids.empty()) throw std::invalid_argument("supply a prompt or --serve");
    return o;
}
std::vector<int> encode(const Options &o, const Tokenizer *tokenizer) {
    if (!o.ids.empty()) {
        std::ifstream in(o.ids, std::ios::binary | std::ios::ate);
        auto length = in.tellg();
        if (length <= 0 || length % 4 || length / 4 > o.plan.context)
            throw std::invalid_argument("expected a nonempty little-endian int32 prompt");
        std::vector<int> ids(length / 4);
        if (!in.seekg(0).read(reinterpret_cast<char *>(ids.data()), length))
            throw std::runtime_error("short --ids file");
        for (int id : ids)
            if (id < 0 || id >= 248320 || (tokenizer && !tokenizer->valid(id)))
                throw std::invalid_argument("invalid prompt token");
        return ids;
    }
    if (o.raw) return tokenizer->encode(o.prompt);
    std::vector<Message> messages;
    if (!o.system.empty()) messages.push_back({"system", o.system, ""});
    messages.push_back({"user", o.prompt, ""});
    return tokenizer->chat(messages, o.effort);
}
struct Run {
    int handle, ids[64], stats[3], output = 0, steps = 0;
    double first = 0, end = 0;
    bool done = false;
};
void run(const Options &o, Engine &engine, const Tokenizer *tok, const std::vector<int> &ids, int iteration) {
    std::vector<Run> active(o.parallel);
    int pending = o.parallel;
    double t = seconds(), first = 0, end = 0;
    for (auto &s : active) {
        s.handle = engine.launch(ids, o.sample);
        if (s.handle < 0) throw std::runtime_error("request rejected");
    }
    int total = 0;
    while (pending) {
        for (auto &s : active) {
            if (s.done) continue;
            int got = engine.fetch(s.handle, s.ids, 64, s.stats);
            if (got == -1) {
                s.done = true;
                --pending;
                if (o.benchmark && s.output != o.sample.limit) throw std::runtime_error("short generation");
                continue;
            }
            if (got < 0) throw std::runtime_error("generation failed " + std::to_string(got));
            if (!got) continue;
            s.end = end = seconds();
            if (!s.output) s.first = end;
            if (!total) first = end;
            s.output += got;
            total += got;
            ++s.steps;
            if (o.outputIds || !o.benchmark) {
                for (int i = 0; i < got; ++i) {
                    if (o.outputIds) std::printf("%d ", s.ids[i]);
                    else {
                        auto piece = tok->decode(s.ids[i]);
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                    }
                }
                std::fflush(stdout);
            }
        }
    }
    if (o.outputIds || !o.benchmark) { std::puts(""); std::fflush(stdout); }
    const auto &s = active.front();
    const double elapsed = seconds() - t;
    std::fprintf(stderr, "q4 run=%d batch=%d input=%zu cached=%d output=%d ttft_ms=%.3f "
                 "pp=%.1f tg=%.2f e2e=%.2f fetches=%d\n", iteration, o.parallel, ids.size(),
                 s.stats[0], total, first ? (first - t) * 1000 : 0, first > t ? (ids.size() - size_t(std::max(0,s.stats[0]))) / (first - t) : 0,
                 end > first ? (total - 1) / (end - first) : 0, total / elapsed, s.steps);
}
}
void reportMemory() {
    auto s = memory::stats();
    std::fprintf(stderr, "q4 sealed=%d arena_peak=%zu arena_cursor=%zu pool_requests=%zu denied=%zu\n",
                 int(memory::sealed()), s.peak, s.committed, s.borrows, s.denied);
}
int start(int argc, char **argv) {
    if (argc < 2 || std::string_view(argv[1]) == "--help") { help(); return argc < 2; }
    const auto o = parse(argc, argv);
    double start = seconds();
    std::unique_ptr<Tokenizer> tokenizer;
    if (o.ids.empty() || o.port || (!o.benchmark && !o.outputIds))
        tokenizer.reset(new Tokenizer(o.plan.tokenizer));
    auto input = o.port ? std::vector<int>() : encode(o, tokenizer.get());
    if (o.encodeOnly) {
        for (int id : input) std::printf("%d ", id);
        std::puts("");
        return 0;
    }
    if (!o.port && (input.empty() || input.size() + o.sample.limit > size_t(o.plan.context)))
        throw std::invalid_argument("empty prompt or context limit exceeded");
    double parsed = seconds();
    // Engine, executor and graph cache have process lifetime. Shut down through
    // _exit after flushing output, without racing CUDA and worker TLS destructors.
    auto *engine = new Engine(o.plan);
    double loaded = seconds();
    engine->warm();
    double ready = seconds();
    std::fprintf(stderr, "q4 tokenizer=%.3f load=%.3f warm=%.3f ready=%.3f\n",
                 parsed - start, loaded - parsed, ready - loaded, ready - start);
    if (o.port) serve(o, *engine, *tokenizer);
    else for (int i = 1; i <= o.runs; ++i) run(o, *engine, tokenizer.get(), input, i);
    reportMemory();
    return 0;
}
}
int main(int argc, char **argv) {
    int rc = 1;
    try { rc = q4::start(argc, argv); }
    catch (const std::exception &e) { std::fprintf(stderr, "q4: %s\n", e.what()); }
    std::fflush(nullptr);
    _exit(rc);
}
