#include "cli.h"
#include <fastllm_runtime/paths.h>
#include "launch_policy.h"
#include "memory.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
size_t fastq4ExternalBorrows();
#endif
namespace fastq4 {
namespace {
FILE *output = nullptr;

double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void help() {
#ifdef _WIN32
    std::puts("Windows uses pooled memory. Experimental --pp 2..8 or --tp 2..8 (TP disables graphs).\nHTTP, strict memory, EP/DP and --expert-peer require Linux.");
#endif
    std::puts(R"(fastq4 MODEL [--prompt TEXT | --file PATH | --ids PATH | --serve PORT] [options]
    MODEL                  Qwen4 HF directory or GGUF file
    --tokenizer DIR        Qwen4 tokenizer directory (defaults to MODEL for HF)
    --image FILE           JPEG, PNG or PPM, repeat for multiple images
    --video FILE           local video with FFmpeg support, sampled at 2 fps
    --image-patches N      preallocate vision workspace (required for HTTP images)
    --path-stats           emit CLI execution counters after generation
    --raw                  ordinary text, no chat template
    --system TEXT          system message
    --effort MODE          auto (model default) | off | low | medium | high | xhigh
    --no-strict-thinking   allow EOS and tools while reasoning
    --kernel-tune MODE     off | quick | cache
    --kernel-policy FILE   kernel selection options (JSON)
    --kernel-profile FILE  read measured results, refresh after quick tuning
    --encode-only          print token IDs without loading weights
    --output-ids           print generated IDs instead of text
    --bench N              force N decoding tokens, report latency and throughput)");
#ifdef _WIN32
    std::puts("    --pooled-memory        default, supports CPU MoE, KV offload and model parallelism");
#else
    std::puts(R"(    --strict-memory        default, no allocation or pool borrowing after warmup
                           one compute GPU, text, fixed request slots and optional drafts
    --pooled-memory        compatibility scheduler for continuous batching, CPU MoE,
                           multimodal inputs, KV offload and model parallelism)");
#endif
    std::puts(R"(    --runs N               repeat the same request(s) without reloading
    --parallel N           launch N simultaneous requests in benchmark
    --max-tokens N         stop after N tokens or EOS (default 128)
    --temperature F --top-k N --top-p F --repeat-penalty F
    --context N --chunk N --batch N --threads N --no-graph --prefix
    --prefix-aligned       enable prefix reuse at cold prefill chunk boundaries
                           (pooled memory, single GPU, text, device KV)
    --turn-prefill         split at chat turns, add --prefix to reuse those boundaries
                           (pooled memory, single GPU, text, device KV)
    --mtp N                0..8 drafts (default 0)
    --draft-min-p P        0..1 | auto (adaptive verification)
    --dflash DIR --block N external DFlash2 or DSpine2 draft and block size
    --dspine2 DIR          DSpine2 b8 with pooled memory (batch 1, TP1/2)
    --tp N --ep N --dp N   tensor, expert and attention parallelism
    --pp N                 even split across N GPUs (separate from TP)
    --projection TYPE      auto | fp8 | fp4
    --precision TYPE       auto | fp4 (ordered) | w4a4 | w4a8 | fp8 (checkpoint) | fp16 | bf16
    --activation TYPE      fp16 | bf16
    --kv TYPE              fp16 | bf16 | fp8
    --ngram DEVICE         disk | cpu | cuda:0
    --moe DEVICE           auto | cuda:0 | cpu | disk (single GPU defaults to auto)
                           cpu automatically shards across usable NUMA nodes
    --auto                 estimate expert placement from available GPU memory
    --gpu-mib N            estimated GPU 0 budget, strict mode maps overflow to host
    --expert-peer N        back overflow with CUDA peer N instead of host (strict)
    --layers N             last N expert layers on --moe device, rest on GPU
    --expert-mib N         GPU expert cache size
    --resident N           token capacity of resident KV
    --kv-mib N --gpu-ratio F   KV budget and fraction of total GPU memory
    --mtp-file PATH --vision PATH    GGUF companion files)");
#ifndef _WIN32
    std::puts(R"(    --serve PORT           Chat, Completions, Responses and Messages on 127.0.0.1
    --model-name ID        served model ID (default qwen4)
    --bind ADDRESS         explicit IPv4 listen address)");
#endif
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
    std::vector<std::pair<std::string, bool>> pictures;
    bool explicitStrict = false, pooled = false;
    bool sampling = false, explicitK = false, explicitMoe = false;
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
        else if (k == "--image" || k == "--video") pictures.emplace_back(value(), k == "--video");
        else if (k == "--image-patches") p.patches = integer(256,65536);
        else if (k == "--path-stats") o.pathStats = true;
        else if (k == "--raw") o.raw = true;
        else if (k == "--encode-only") o.encodeOnly = true;
        else if (k == "--output-ids") o.outputIds = true;
        else if (k == "--effort") o.effort = value();
        else if (k == "--serve") o.port = integer(1, 65535);
        else if (k == "--model-name") o.modelName = value();
        else if (k == "--bind") o.bind = value();
        else if (k == "--bench") { o.benchmark = s.force = true; s.limit = integer(); }
        else if (k == "--runs") o.runs = integer();
        else if (k == "--strict-memory") explicitStrict = true;
        else if (k == "--pooled-memory") pooled = true;
        else if (k == "--parallel") o.parallel = integer(1, 512);
        else if (k == "--max-tokens") s.limit = integer();
        else if (k == "--top-k") { s.top_k = integer(0,248320); explicitK = sampling = true; }
        else if (k == "--temperature") { s.temperature = real(); sampling = true; }
        else if (k == "--top-p") { s.top_p = real(); sampling = true; }
        else if (k == "--repeat-penalty") s.repetition = real();
        else if (k == "--batch") p.batch = integer(1, 512);
        else if (k == "--threads") p.threads = integer(1, 1024);
        else if (k == "--context") p.context = integer(32);
        else if (k == "--chunk") p.chunk = integer(1, 131072);
        else if (k == "--no-graph") p.graph = false;
        else if (k == "--prefix") p.prefix = true;
        else if (k == "--prefix-aligned") p.alignedPrefix = p.prefix = true;
        else if (k == "--turn-prefill") p.turnPrefill = true;
        else if (k == "--tp") p.tp = integer(1, 64);
        else if (k == "--pp") p.pp = integer(1, 8);
        else if (k == "--ep") p.ep = integer(1, 2);
        else if (k == "--dp") p.dp = integer(1, 2);
        else if (k == "--projection") p.projection = value();
        else if (k == "--precision") p.precision = value();
        else if (k == "--activation") p.activation = value();
        else if (k == "--kv") p.kv = value();
        else if (k == "--kernel-tune") p.tune = value();
        else if (k == "--kernel-policy") p.policy = value();
        else if (k == "--kernel-profile") p.profile = value();
        else if (k == "--kv-mib") p.kvBytes = uint64_t(integer()) << 20;
        else if (k == "--gpu-ratio") p.gpuRatio = real();
        else if (k == "--no-strict-thinking") p.strictThinking = false;
        else if (k == "--enable-strict-thinking") p.strictThinking = true;
        else if (k == "--mtp") p.mtp = integer(0, 8);
        else if (k == "--draft-min-p") p.min_p = value();
        else if (k == "--dflash" || k == "--dspine2") {
            if (!p.draft.empty()) throw std::invalid_argument("choose one external draft checkpoint");
            p.draft = value();
            p.requireDSpine2 = k == "--dspine2";
            if (p.requireDSpine2) pooled = true;
        }
        else if (k == "--block") p.block = integer(2, 128);
        else if (k == "--mtp-file") p.mtp_file = value();
        else if (k == "--vision") p.vision = value();
        else if (k == "--tokenizer") p.tokenizer = value();
        else if (k == "--ngram") p.ngram = value();
        else if (k == "--moe") { p.moe = value(); explicitMoe = true; }
        else if (k == "--auto") p.automatic = true;
        else if (k == "--expert-peer") p.peer = integer(1, 63);
        else if (k == "--gpu-mib") p.target = uint64_t(integer()) << 20;
        else if (k == "--layers") p.layers = integer(0, 4096);
        else if (k == "--expert-mib") p.experts = uint64_t(integer(0)) << 20;
        else if (k == "--resident") p.resident = integer();
        else throw std::invalid_argument("unknown option " + k);
    }
    if (explicitStrict && pooled) throw std::invalid_argument("conflicting memory modes");
#ifdef _WIN32
    if (explicitStrict || o.port || p.tp > 8 || p.dp != 1 || p.ep != 1 || p.peer >= 0)
        throw std::invalid_argument("Windows supports pooled CLI with --pp or --tp up to 8 GPUs. "
                                    "HTTP, strict memory, EP/DP and --expert-peer require Linux.");
    if (p.tp > 1 && p.graph) {
        if (!o.encodeOnly) std::fprintf(stderr, "fastq4 Windows TP uses eager communication, disabling CUDA graphs.\n");
        p.graph = false;
    }
    pooled = true;
#endif
    p.strictMemory = !pooled;
    auto choice = [](const char *key, const std::string &value, std::initializer_list<const char *> allowed) {
        if (std::find(allowed.begin(), allowed.end(), value) == allowed.end())
            throw std::invalid_argument(std::string("invalid ") + key + " " + value);
    };
    choice("--precision", p.precision, {"auto","fp4","w4a4","w4a8","fp8","fp16","bf16"});
    choice("--kv", p.kv, {"fp16","bf16","fp8"});
    choice("--projection", p.projection, {"auto","fp8","fp4"});
    choice("--activation", p.activation, {"fp16","bf16"});
    choice("--effort", o.effort, {"auto","off","low","medium","high","xhigh"});
    choice("--kernel-tune", p.tune, {"","quick","off","cache"});
    if (!(p.gpuRatio > 0 && p.gpuRatio <= 1)) throw std::invalid_argument("invalid GPU memory fraction");
    if (p.kvBytes && p.resident) throw std::invalid_argument("--kv-mib and --resident are separate KV strategies");
    if ((o.port && (o.encodeOnly || o.benchmark || !o.ids.empty() || !o.prompt.empty())) ||
        (!o.ids.empty() && (!o.prompt.empty() || o.raw || !o.system.empty())))
        throw std::invalid_argument("choose one input mode");
    if (p.block && p.draft.empty()) throw std::invalid_argument("--block requires --dflash or --dspine2");
    if (s.temperature < 0 || s.top_p <= 0 || s.top_p > 1 || s.repetition <= 0)
        throw std::invalid_argument("invalid sampling parameters");
    if (!explicitK && (sampling || (o.port && !o.benchmark))) s.top_k = 20;
    if (!s.top_k) s.top_k = 248320;
    if (s.temperature == 0) s.top_k = 1;
    if (!p.draft.empty() && p.mtp) throw std::invalid_argument("choose MTP or DFlash2/DSpine2");
    if (p.strictMemory && !o.encodeOnly && p.block > 8)
        throw std::invalid_argument("strict DFlash2 supports blocks up to 8");
    if (p.ngram == "cuda:0") p.ngram = "cuda";
    if (p.ngram != "cuda" && p.ngram != "cpu" && p.ngram != "disk")
        throw std::invalid_argument("invalid --ngram device");
    if (p.moe == "auto") { p.moe = "cuda:0"; p.automatic = true; }
    if (p.moe != "cuda:0" && p.moe != "cpu" && p.moe != "disk")
        throw std::invalid_argument("invalid --moe device");
    if (p.moe == "cuda:0" && (p.experts || p.layers >= 0))
        throw std::invalid_argument("--layers and --expert-mib require host or disk experts");
    if ((!explicitMoe && p.tp == 1 && p.pp == 1) || p.target) p.automatic = true;
    if (p.peer >= 0 && (!p.strictMemory || !p.automatic))
        throw std::invalid_argument("--expert-peer requires strict automatic placement");
    if (p.automatic && (p.tp > 1 || p.pp > 1 || p.moe != "cuda:0"))
        throw std::invalid_argument("automatic placement requires a single GPU without manual expert placement");
    if (p.dp == 2) p.ep = 2;
    if ((p.ep == 2 && p.tp != 2) || (p.tp > 1 && p.pp > 1))
        throw std::invalid_argument("EP2 and DP2 require TP2, PP and TP cannot be combined");
    if (p.dp > 1 && (!pictures.empty() || p.mtp || p.resident || p.prefix || p.patches || p.moe != "cuda:0"))
        throw std::invalid_argument("DP2 needs GPU experts, local KV and text-only ordinary or DFlash decoding");
    if (p.dp > p.tp || p.resident > p.context) throw std::invalid_argument("invalid parallel or KV layout");
    if (o.encodeOnly) p.draftThreshold();
    if (p.tokenizer.empty() && std::filesystem::is_directory(p.model)) p.tokenizer = p.model;
    if (p.tokenizer.empty() && (o.ids.empty() || (!o.outputIds && !o.benchmark)))
        throw std::invalid_argument("specify --tokenizer for GGUF text");
    if (o.parallel > 1 && !o.benchmark) throw std::invalid_argument("--parallel requires --bench");
    p.batch = std::max(p.batch, o.parallel);
    p.chunk = std::min(p.chunk, p.context - 8);
    if (!pictures.empty()) {
        if (o.port || !o.ids.empty() || o.raw) throw std::invalid_argument("media files require chat CLI");
        const int budget = p.patches ? p.patches : 65536;
        for (auto &[path, video] : pictures) {
            if (!std::filesystem::is_regular_file(path)) throw std::invalid_argument("expected a local media file");
            o.images.emplace_back(video ? decodeVideo(path,budget) : decodeImage(fileContents(path),budget));
            if (!fitsMediaBudget(o.images)) throw std::invalid_argument("visual input exceeds 48 MiB");
            p.patches = std::max({256, p.patches, o.images.back().patches()});
        }
    }
    if (!o.port && pictures.empty() && o.prompt.empty() && o.ids.empty()) throw std::invalid_argument("supply a prompt or --serve");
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
    for (auto &image : o.images) messages.back().pictures.push_back({0, image.gridW*image.gridH/4, image.times});
    return tokenizer->chat(messages, o.effort);
}
struct Run {
    int handle, ids[64], stats[3], output = 0, steps = 0;
    double first = 0, end = 0;
    bool done = false;
};
void run(const Options &o, Engine &engine, const Tokenizer *tok, const std::vector<int> &ids, int iteration, std::vector<Run> &active) {
    for (auto &s : active) s = Run{};
    int pending = o.parallel;
    double t = seconds(), first = 0, end = 0;
    for (auto &s : active) {
        s.handle = engine.launch(ids, o.sample, o.images);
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
                    if (o.outputIds) std::fprintf(output, "%d ", s.ids[i]);
                    else {
                        auto piece = tok->decode(s.ids[i]);
                        std::fwrite(piece.data(), 1, piece.size(), output);
                    }
                }
                std::fflush(output);
            }
        }
    }
    if (o.outputIds || !o.benchmark) { std::fputc(10, output); std::fflush(output); }
    const auto &s = active.front();
    const double elapsed = seconds() - t;
    std::fprintf(stderr, "fastq4 run=%d batch=%d input=%zu cached=%d output=%d ttft_ms=%.3f "
                 "pp=%.1f tg=%.2f e2e=%.2f fetches=%d\n", iteration, o.parallel, ids.size(),
                 s.stats[0], total, first ? (first - t) * 1000 : 0, first > t ? (ids.size() - size_t(std::max(0,s.stats[0]))) / (first - t) : 0,
                 end > first ? (total - 1) / (end - first) : 0, total / elapsed, s.steps);
}
}
void reportMemory() {
#ifndef _WIN32
    auto s = memory::stats();
    std::fprintf(stderr, "fastq4 sealed=%d arena_peak=%zu arena_cursor=%zu pool_requests=%zu external=%zu denied=%zu strict=%d driver=%zu\n",
                 int(memory::sealed()), s.peak, s.committed, s.borrows, fastq4ExternalBorrows(), s.denied, int(memory::strict()), memory::driverRequests());
#endif
}
int start(int argc, char **argv) {
    if (argc < 2 || std::string_view(argv[1]) == "--help") { help(); return argc < 2; }
    // Keep the result stream separate from inherited backend diagnostics.
    std::fflush(stdout);
#ifdef _WIN32
    int fd = _dup(_fileno(stdout));
    if (fd < 0 || !(output = _fdopen(fd, "w")) || _dup2(_fileno(stderr), _fileno(stdout)) < 0)
#else
    int fd = dup(STDOUT_FILENO);
    if (fd < 0 || !(output = fdopen(fd, "w")) || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
#endif
        throw std::runtime_error("cannot create output stream");
    std::setvbuf(output, nullptr, _IONBF, 0);
    auto o = parse(argc, argv);
    if (o.pathStats && o.port) throw std::invalid_argument("--path-stats requires CLI inference");
    if (o.pathStats) flrt_paths_configure(flrt::paths::Verification | flrt::paths::Gdn | flrt::paths::Experts | flrt::paths::Loan);
#ifndef _WIN32
    if (o.port && o.plan.strictMemory) return strictService(o);
#endif
    double start = seconds();
    std::unique_ptr<Tokenizer> tokenizer;
    if (o.ids.empty() || o.port || (!o.benchmark && !o.outputIds))
        tokenizer.reset(new Tokenizer(o.plan.tokenizer));
    auto input = o.port ? std::vector<int>() : encode(o, tokenizer.get());
    if (o.encodeOnly) {
        for (int id : input) std::fprintf(output, "%d ", id);
        std::fputc(10, output);
        return 0;
    }
    if (!o.port && (input.empty() || input.size() + o.sample.limit > size_t(o.plan.context)))
        throw std::invalid_argument("empty prompt or context limit exceeded");
    double parsed = seconds();
    // Engine, executor and graph cache have process lifetime. Shut down through
    // _exit after flushing output, without racing CUDA and worker TLS destructors.
    o.plan.prefillRows = int(input.size());
    o.plan.fixedPrompt = !o.port;
    auto *engine = new Engine(o.plan);
    double loaded = seconds();
    auto warm = [&] {
        engine->warm();
        double ready = seconds();
        std::fprintf(stderr, "fastq4 tokenizer=%.3f load=%.3f warm=%.3f ready=%.3f\n",
                     parsed - start, loaded - parsed, ready - loaded, ready - start);
    };
#ifndef _WIN32
    if (o.port) {
        serve(o, *engine, *tokenizer, warm);
        return 0;
    }
#endif
    std::vector<Run> active(o.parallel);
    warm();
    if (o.pathStats) flrt_paths_begin();
    for (int i = 1; i <= o.runs; ++i) run(o, *engine, tokenizer.get(), input, i, active);
    if (o.pathStats) flrt_paths_end();
    reportMemory();
    return 0;
}
}
int main(int argc, char **argv) {
    int rc = 1;
    try {
        fhlaunch::Args launch;
        if (launch.prepare<fhlaunch::Qwen>(argc,argv)) return 0;
        rc = fastq4::start(argc, argv);
    }
    catch (const std::exception &e) { std::fprintf(stderr, "fastq4: %s\n", e.what()); }
    std::fflush(nullptr);
    _exit(rc);
}
