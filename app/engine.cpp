#include "core/runtime.h"
#include "memory.h"
#include <cuda_runtime.h>
#include "engine.h"
#include "replay.h"
#include "replay_policy.h"
#include "mapped-experts.h"
#include "../src/weights/placement.h"
#include "model.h"
#include "cuda_common.cuh"
#include "cudaworkspace.h"
#include "qwen4_exp.h"
#include <stdexcept>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#include <dlfcn.h>
#endif
#include "kernel_registry.h"
#include "json11.hpp"
#include <array>
#include <cstring>

// Defined beside the paged attention workspace so no FlashInfer headers
// enter the frontend build.
void FastQ4PreparePagedWorkspace(bool ggufGraphs);
void FastQ4PrepareHyperMix();

namespace fastq4 {
using namespace q4core;
struct Engine::State {
    int chunk, devices, prefillRows, slots;
    std::string profileOut;
    size_t reserve = 0, optionalDeviceBytes = 0;
    size_t hostBytes = 512ull << 20;
    bool diskExperts = false;
    std::vector<std::unique_ptr<CudaMemoryReservation>> budgets;
    Placement layout; // Owns external weight storage until model teardown.
    std::unique_ptr<MappedExperts> experts;
    std::unique_ptr<ModelRuntime> model;
    PrefillPlan prefill = PrefillPlan::Bounded;
    std::unique_ptr<Replay> replay;
};
static DataType type(const std::string &s) {
    if (s == "auto") return DATA_AUTO_NONE;
    if (s == "fp16") return FLOAT16;
    if (s == "bf16") return BFLOAT16;
    if (s == "fp32") return FLOAT32;
    if (s == "fp4") return FP4_E2M1;
    if (s == "fp8") return FP8_E4M3;
    throw std::invalid_argument("unsupported data type: " + s);
}

float Plan::draftThreshold() const {
    if (min_p == "auto") return -1.f;
    size_t end;
    const float value = std::stof(min_p, &end);
    if (end != min_p.size() || !(value >= 0 && value <= 1))
        throw std::invalid_argument("bad draft threshold");
    return value;
}

namespace {
json11::Json readObject(const std::string &file) {
    std::ifstream in(file);
    if (!in) throw std::invalid_argument("cannot open " + file);
    std::string data((std::istreambuf_iterator<char>(in)), {}), err;
    auto root = json11::Json::parse(data, err);
    if (!err.empty() || !root.is_object()) throw std::invalid_argument("expected JSON object in " + file);
    return root;
}
std::string configureKernels(const Plan &p) {
    if (p.tune.empty() && p.policy.empty() && p.profile.empty()) return {};
    auto options = p.policy.empty() ? json11::Json::object{} : readObject(p.policy).object_items();
    if (!p.tune.empty()) options["mode"] = p.tune;
    if (!options.count("mode")) options["mode"] = "quick";
    if (!p.profile.empty() && std::filesystem::exists(p.profile)) {
        auto previous = readObject(p.profile);
        if (!previous["records"].is_array()) throw std::invalid_argument("not a fastq4 kernel profile");
        options["profile"] = previous;
    }
    std::string error;
    if (!kernels::Configure(json11::Json(options).dump(), error)) throw std::invalid_argument(error);
    return options["mode"] == "quick" ? p.profile : "";
}
}

void configureExpertPlacement(const Plan &p, const std::map<std::string, int> &pipeline, const std::string &tp) {
    SetDeviceMap(pipeline);
    const bool gpu = p.moe == "cuda:0";
    // A layer count describes the tail on the requested expert device.
    // The leading layers stay with the GPU backbone (including TP / PP).
    if (!gpu && p.layers < 0) SetMoeDeviceMap({{p.moe, 1}});
    else if (tp.empty()) SetMoeDeviceMap(pipeline);
    else SetMoeDeviceMap({{tp, 1}});
    if (p.layers >= 0) {
        SetLayeredMoeDeviceMap({{p.moe, 1}});
    } else SetLayeredMoeDeviceMap({});
    SetMoeDeviceLayers(p.layers);
}

Engine::Engine(const Plan &p) : Engine(p, false) {}
Engine::Engine(const Plan &p, bool serving) : state(new State) {
    if (p.alignedPrefix && (!p.prefix || p.turnPrefill))
        throw std::invalid_argument("--prefix-aligned requires prefix caching without --turn-prefill");
    if ((p.alignedPrefix || p.turnPrefill) && (p.strictMemory || p.tp != 1 || p.pp != 1 || p.ep != 1 ||
            p.dp != 1 || p.resident || p.patches || p.chunk < 2))
        throw std::invalid_argument("aligned or turn prefill requires --pooled-memory, one compute GPU, "
                                    "text, device KV and --chunk >= 2");
    // FP8 selects checkpoint weights. MoE activations still follow the model.
    const bool fp8Weights = p.precision == "fp8";
    if (fp8Weights) {
        const auto config = std::filesystem::path(p.model) / "config.json";
        if (!std::filesystem::is_regular_file(config) ||
            readObject(config.string())["quantization_config"]["quant_method"].string_value() != "fp8")
            throw std::invalid_argument("--precision fp8 requires an FP8 checkpoint");
    }
    auto &layout = state->layout;
    if (p.mtp < 0 || p.mtp > 8 || (!p.draft.empty() && p.mtp))
        throw std::invalid_argument("choose MTP (0..8 drafts) or an external draft");
    if (p.block && (p.draft.empty() || p.block < 2 || p.block > (p.strictMemory ? 8 : 128)))
        throw std::invalid_argument("invalid draft block size");
    if (p.tp < 1 || (p.ep != 1 && !(p.ep == 2 && p.tp == 2)))
        throw std::invalid_argument("invalid TP or EP degree");
    layout.options = {p.tp, p.ep, p.patches, p.mtp, p.block, p.draftThreshold(), p.strictMemory, p.prefix};
    layout.draftPath = p.draft;
    if (!layout.draftPath.empty() && layout.draftPath.back() != '/' && layout.draftPath.back() != '\\')
        layout.draftPath += '/';
    if (!layout.draftPath.empty()) {
        layout.draftConfig = readObject(layout.draftPath + "config.json");
        const auto &arch = layout.draftConfig["architectures"].array_items();
        auto has = [&](const char *name) {
            return std::any_of(arch.begin(), arch.end(), [&](const auto &v) { return v.string_value() == name; });
        };
        layout.options.dspine2 = has("Qwen4DSpine2DraftModel");
        if (layout.options.dspine2 == has("DFlash2DraftModel"))
            throw std::invalid_argument("expected one DFlash2 or Qwen4 DSpine2 draft architecture");
        if (p.requireDSpine2 && !layout.options.dspine2)
            throw std::invalid_argument("--dspine2 requires a Qwen4 DSpine2 checkpoint");
        if (layout.options.dspine2) {
            if (!p.mtp_file.empty()) throw std::invalid_argument("choose MTP or DSpine2");
            if (p.block > 8) throw std::invalid_argument("DSpine2 b8 supports blocks up to 8");
            if (p.strictMemory || p.resident || p.tp > 2 || p.pp != 1 || p.dp != 1 ||
                p.ep != 1 || p.batch != 1 || p.patches)
                throw std::invalid_argument("DSpine2 b8 requires --pooled-memory, batch 1, TP1/2, text and device KV");
            layout.options.block = p.block ? p.block : 8;
            std::fprintf(stderr, "fastq4 DSpine2 b8: %d drafts, shared target states\n",
                         layout.options.block - 1);
        }
    }
    if (p.strictMemory && (p.batch < 1 || p.tp != 1 || p.pp != 1 || p.dp != 1 || p.ep != 1 ||
            !p.graph || p.moe != "cuda:0" || p.resident ||
            p.patches || p.activation != "fp16"))
        throw std::invalid_argument("strict memory requires one compute GPU, FP16 activations, GPU expert computation, "
            "text requests, full graphs and resident KV. "
            "Use --pooled-memory explicitly for the compatibility scheduler.");
    if (!p.strictMemory) std::fprintf(stderr, "fastq4 compatibility scheduler: bounded pool requests enabled\n");
    state->profileOut = configureKernels(p);
    SetGpuMemRatio(p.gpuRatio);
    // Include the largest planned serving window in the placement budget.
    state->chunk = serving ? servingChunk(p.context, p.chunk, p.strictMemory, p.batch, p.ngram == "cpu") : p.chunk;
    state->prefillRows = serving ? std::min(p.context, state->chunk * 8) : p.prefillRows;
    state->slots = p.batch;
    if (!serving && p.fixedPrompt) state->prefill = PrefillPlan::Fixed;
    // Only strict replay and tiered KV have a fixed token budget. A negative
    // limit lets the paged scheduler size the shared pool after warmup.
    const int64_t budget = p.strictMemory ? int64_t(p.context) * p.batch :
                           p.resident ? p.context : -1;
    if (budget > INT_MAX - 65536) throw std::invalid_argument("KV token budget overflow");
    if (p.patches) state->hostBytes += (1ull << 30) * std::min(p.batch, 8);
    state->devices = std::max(p.tp,p.pp);
    // Graph metadata lives on the host for each rank and verification shape.
    // Reserve address space before sealing. Physical pages are faulted on use.
    if (!p.strictMemory && p.graph && p.mtp)
        state->hostBytes += size_t(p.batch) * state->devices * (p.mtp + 1) * (24ull << 20);
    state->diskExperts = p.moe == "disk";
    // Larger verification batches may need a half-precision output head.
    // KVMem indices grow as a request crosses compressed-page boundaries.
    if (p.batch >= 8) state->reserve += (p.batch > 16 ? 2560ull : 1280ull) << 20;
    if (p.mtp || !p.draft.empty()) {
        // Per-shape sampling state and the two dense FP32 vocabulary planes.
        const int block = layout.options.block ? layout.options.block : 16;
        const size_t rows = size_t(p.batch) * (p.mtp ? p.mtp + 1 : block);
        state->reserve += (32ull << 20) + rows * 248320 * 2 * sizeof(float);
    }
    if (p.pp > 1 || p.dp > 1) state->reserve += 512ull << 20;
    if (p.resident) {
        // The logical context is backed by host memory. Device indices can
        // grow into spare space or fall back to mapped host storage. Reserve
        // the mandatory hot KV, maps and scratch separately from that growth.
        constexpr size_t scratch = 128ull << 20;
        state->reserve += scratch;
        state->optionalDeviceBytes = std::max(scratch, size_t(p.context) * 1024) - scratch;
    }

    size_t pinned = std::max<size_t>(64ull << 20, (size_t(p.chunk) * 8192 + 4096) * (p.tp + 1));
    std::string tp;
    if (p.tp > 1) {
        tp = "cuda:0";
        for (int i = 1; i < p.tp; ++i) tp += "," + std::to_string(i);
    }
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess || state->devices > visible)
        throw std::runtime_error("insufficient visible CUDA devices");
    SetThreads(p.threads);
    std::map<std::string,int> pipeline;
    for (int device=0; device<p.pp; ++device)
        pipeline.emplace("cuda:" + std::to_string(device),1);
    const bool gpu = p.moe == "cuda:0";
    configureExpertPlacement(p, pipeline, tp);
    SetMoeCudaCacheBytes(p.experts);
    SetNgramDevice(p.ngram);
    SetCudaSharedExpert(true);
    SetMaxTokens(int(budget));
    SetCudaSlabMB(gpu || p.layers >= 0 ? 225 : 64);
    layout.direct = std::filesystem::is_directory(p.model);
    // TP and CPU experts can gather GGUF rows without replicating the embedding.
    // Defer the single-GPU decision until the checkpoint sizes are known.
    // Strict GGUF MTP can pin the same host table before capture. Keep
    // automatic placement's rejection of unsupported expert overflow.
    const bool canMap = p.graph && p.pp == 1 && !layout.direct &&
        (!p.strictMemory || (p.mtp && !p.automatic));
    const bool hostTable = canMap && p.mtp && (p.tp > 1 || p.moe == "cpu");
    layout.allowMappedEmbedding = canMap && p.tp == 1 && gpu && p.draft.empty();
    SetCudaEmbedding(!hostTable && !(layout.options.dspine2 && p.tp > 1));
    SetCudaGraph(p.graph);
    ContextOptions context;
    context.maxLength = p.context;
    layout.packedPrefill = p.precision == "auto" || p.precision == "w4a4";
    layout.peer = p.peer;
    layout.automatic = p.automatic;
    layout.onDeviceTable = p.ngram == "cuda";
    // Place weights with room for one full request before growing the pool.
    layout.tokens = p.resident ? p.resident : p.strictMemory ? int(budget) : p.context;
    layout.batch = p.batch;
    layout.chunk = state->chunk;
    layout.gpuRatio = p.gpuRatio;
    layout.ceiling = p.target;
    auto &m = state->model;
    if (layout.direct) {
        auto proj = p.projection == "fp4" ? NVFP4_BLOCK_16 : type(p.projection);
        m = LoadSafeTensors(p.model, context, proj, &layout);
    } else {
        m = CreateLLMModelFromGGUFFile(p.model, p.tokenizer, p.mtp_file, p.vision, context, &layout);
    }
    if (!m || m->model_struct != "qwen4_exp") throw std::runtime_error("only Qwen4 is supported");
    // The planner includes the MTP layer in its expert allowance. The
    // complete base stack can still fit when the draft is placed separately.
    if (p.strictMemory && layout.hybrid && !layout.mapped && !layout.packedExperts)
        throw std::runtime_error("no eligible direct expert matrices for strict placement");
    // Use the companion tokenizer for both turn boundaries and reasoning masks.
    auto cfg = std::filesystem::path(p.tokenizer) / "tokenizer_config.json";
    const bool gguf = std::filesystem::path(p.model).extension() == ".gguf";
    if ((gguf || p.strictThinking || p.turnPrefill) && !p.tokenizer.empty() && std::filesystem::is_regular_file(cfg)) {
        auto config = readObject(cfg.string());
        // GGUF snapshots can omit generation_config.json. The tokenizer's
        // end-of-turn token is distinct from the base model's document EOS.
        if (gguf && config["eos_token"].is_string()) {
            for (const auto &item : config["added_tokens_decoder"].object_items()) {
                if (item.second["content"].string_value() == config["eos_token"].string_value())
                    m->eos_token_ids.insert(std::stoi(item.first));
            }
        }
        m->weight.tokenizer.tokenizerConfig = json11::Json::object{
            {"added_tokens_decoder", config["added_tokens_decoder"]}};
        if (config["added_tokens_decoder"].object_items().empty())
            throw std::runtime_error("missing Qwen4 special tokens");
    }
    m->strictThinking = p.strictThinking;
    if (p.kvBytes) m->kvCacheLimit = p.kvBytes;
    if (!gpu || layout.hybrid)
        state->reserve += std::max<size_t>(256ull << 20, size_t(p.chunk) * 131072);
    // A hybrid verifier retains GDN records for each captured length.
    // Variable lookahead needs both the live and retained sets even with
    // one request. Keep the next prefill's scratch outside this budget.
    const bool hybridGraph = !p.strictMemory && p.graph && p.tp == 1 && p.pp == 1 &&
        (!gpu || layout.hybrid);
    if (p.mtp && !p.resident && (p.batch > 1 || hybridGraph)) {
        const size_t lanes = hybridGraph && layout.options.minP != 0 ? std::max(2, p.batch) : p.batch;
        const size_t rows = lanes * (p.mtp + 1);
        state->reserve += 8 * rows * 248320 * sizeof(float) + (lanes << 25);
    }
    m->SetDataType(type(p.activation));
    if (p.precision == "w4a4" || p.precision == "w4a8")
        static_cast<Qwen4ExpModel *>(m.get())->SetNvfp4PrefillMode(
            p.precision == "w4a4" ? Nvfp4PrefillMode::Fast : Nvfp4PrefillMode::W4A8);
    else if (p.precision == "auto" && layout.nvfp4 && Q4CudaRuntimeArch() == 120)
        static_cast<Qwen4ExpModel *>(m.get())->SetNvfp4PrefillMode(Nvfp4PrefillMode::Ordered);
    else m->SetMoeAtype(fp8Weights ? DATA_AUTO_NONE : type(p.precision));
    m->SetKVCacheDataType(type(p.kv));
    if (p.dp > 1) static_cast<Qwen4ExpModel *>(m.get())->ConfigureAttentionParallel(p.dp);
    m->maxBatch = p.batch;
    m->recoverWorkspaceCapacity = !p.strictMemory && state->devices == 1 && p.dp == 1 && p.ep == 1;
    m->max_positions = p.context;
    m->tokensLimit = int(budget);
    if (serving && p.strictMemory && (!layout.mapped || layout.packedExperts)) {
        state->prefill = PrefillPlan::Serving;
        state->prefillRows = servingPrefillRows(p.context, state->chunk);
        if (layout.mapped) state->prefillRows = stackedPrefillRows(state->prefillRows);
    }
    if (serving && layout.mapped && !layout.routeCache && !layout.packedExperts) {
        state->chunk = std::min(p.chunk, 256);
        state->prefillRows = std::min(p.context, state->chunk * 8);
    }
    if (serving && layout.routeCache) {
        state->prefill = PrefillPlan::Serving;
        state->chunk = std::min({8192, p.context, p.chunk});
        state->prefillRows = std::min(p.context, std::max(8192, state->chunk * 2));
    }
    m->SetChunkedPrefillSize(state->chunk);
    static_cast<Qwen4ExpModel *>(m.get())->SetAlignedPrefix(p.alignedPrefix || p.turnPrefill);
    if (p.turnPrefill) m->EnableTurnPrefill();
    m->SetSaveHistoryChat(p.prefix && !p.strictMemory);
    if (p.resident) {
        KvMemConfig kv;
        kv.enabled = true;
        kv.hostBytes = UINT64_MAX; // The explicit logical context sets the backing budget.
        kv.maxTokens = p.context;
        kv.residentTokens = p.resident;
        kv.prefillTokens = p.chunk;
        m->ConfigureKvMem(kv);
        const auto bytes = static_cast<Qwen4ExpModel &>(*m).KvMemServingBytes();
        pinned += bytes.pinned;
        state->reserve += bytes.device;
        state->hostBytes += bytes.snapshots;
        // KVMem already uses mapped host storage. On TP, map the immutable
        // input table once rather than replicating it next to the hot KV.
        if (p.tp > 1 && p.graph) SetCudaEmbedding(false);
    }
    memory::pin((pinned + 255) & ~size_t(255));
}
Engine::~Engine() = default;
fhv1::Sample Engine::metrics() const noexcept {
    fhv1::Sample s;
    if (state->model->tokensLimit > 0) s.capacity = state->model->tokensLimit;
    if (state->replay) state->replay->metrics(s);
    else if (state->devices == 1 && (state->layout.options.mtp || !state->layout.draftPath.empty())) {
        const auto &totals = static_cast<Qwen4ExpModel *>(state->model.get())->draftTotals;
        s.accepted = totals.accepted.load(std::memory_order_acquire);
        s.proposed = totals.proposed.load(std::memory_order_relaxed);
    }
    return s;
}
int Engine::replayedPrefillRows() const noexcept {
    return state->replay ? state->replay->replayedPrefillRows : 0;
}
uint64_t Engine::batchReplays() const noexcept {
    return state->replay ? state->replay->batchReplays : 0;
}
void Engine::warm() {
    const auto &layout = state->layout;
    const auto &cfg = layout.options;
    const bool ggufGraphs = !layout.direct && !cfg.strict && GetBackendOptions().cudaGraph &&
        (cfg.mtp || !layout.draftPath.empty()) && state->slots > 1;
    // Short hybrid requests may select paged attention even if the long
    // warmup prompt used a sparse kernel. Prime its per-device host page.
    for (int device = 0; device < state->devices; ++device) {
        Q4CudaSetDevice(device);
        FastQ4PreparePagedWorkspace(ggufGraphs);
        // A full warmup chunk can take a fused path. A shorter tail may
        // still use the FP16 sigmoid lookup in the projected HyperMix.
        if (!cfg.strict) FastQ4PrepareHyperMix();
    }
    Q4CudaSetDevice(0);
    if (state->layout.routeCache)
        state->experts = std::make_unique<MappedExperts>(state->layout.keepFree);
    state->model->AutoWarmup();
    // Drop idle buffers before budgeting prefill graphs and again before
    // sealing. Captured graph storage remains pinned.
    const bool trim = cfg.strict && (state->slots > 16 || (!layout.direct && cfg.mtp));
    if (cfg.strict) {
        if (trim) Q4CudaReleaseIdleCachedBuffers(0);
        state->replay = prepareReplay(*static_cast<Qwen4ExpModel *>(state->model.get()),
            state->prefillRows, state->chunk, state->slots, cfg.prefix,
            state->layout.draftPath.empty() ? cfg.mtp : -1, cfg.minP, state->prefill, state->layout.keepFree);
    } else {
        Sample s;
        s.force = true;
        s.limit = 4;
        std::vector<int> prompt(state->chunk, 1);
        int handle = launch(prompt, s);
        if (handle < 0) throw std::runtime_error("worker warmup launch failed");
        int ids[32], info[3], rc = 0;
        while ((rc = fetch(handle, ids, 32, info)) >= 0) {}
        if (rc != -1) throw std::runtime_error("worker warmup failed");
        // Later dense windows can split over more KV pages than the first
        // chunk. Reserve FlashInfer's peak partial output and LSE before
        // sealing. Strict graphs have already pinned their exact storage.
        const auto &model = *static_cast<Qwen4ExpModel *>(state->model.get());
        if (state->diskExperts) state->hostBytes += model.DiskExpertPoolBytes();
        if (cfg.patches) {
            // Prepare() already reserved the encoder workspace on each vision rank.
            // Media features are merged on the host, one language chunk at a time.
            // Allow for the FP32 embedding, a copy and their converted inputs.
            const size_t embedding = size_t(state->chunk) * model.embed_dim * sizeof(float);
            state->reserve += 4 * embedding;
        }
        // Single-lane DFlash appends a whole prefill chunk before trimming
        // its sliding KV. The sampling reserve alone cannot hold these rows.
        if (state->slots == 1 && state->devices == 1 && !state->layout.draftPath.empty())
            state->reserve += model.DraftCacheBytes(state->chunk);
        if (state->chunk > 1 && state->chunk < std::min(model.DensePrefillLimit(), model.max_positions) &&
            Q4CudaFlashInferSupported()) {
            int maxSm = 0;
            for (int device = 0; device < state->devices; ++device) {
                int sm = 0;
                if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
                    throw std::runtime_error("cannot size paged attention workspace");
                maxSm = std::max(maxSm, sm);
            }
            // FlashInfer PrefillPlanImpl permits two CTAs per SM. The
            // largest query tile for head dimension 256 is 64 rows.
            const int tile = model.head_dim >= 256 ? 64 : 128;
            const size_t groups = model.num_attention_heads / std::max(1, model.num_key_value_heads);
            state->reserve += size_t(2) * maxSm * groups * tile * (model.head_dim + 1) * sizeof(float);
        }
        if (const size_t scratch = model.KvMemGraphScratchBytes()) {
            // Reclaim idle capture buffers before sizing the optional part of the arena.
            Q4CudaReleaseIdleCachedBuffers();
            state->optionalDeviceBytes += scratch;
        }
        for (int device = 0; state->reserve && device < state->devices; ++device) {
            if (HasCudaReservation(device)) continue;
            size_t bytes = state->reserve;
            if (state->optionalDeviceBytes) {
                uint64_t free = 0, total = 0;
                if (Q4CudaGetMemoryInfo(device, free, total)) {
                    const size_t leave = size_t(total * (1.0 - std::clamp(GetGpuMemRatio(), 0.f, 1.f)));
                    if (free > leave + bytes)
                        bytes += std::min<size_t>(state->optionalDeviceBytes, free - leave - bytes);
                }
            }
            state->budgets.emplace_back(std::make_unique<CudaMemoryReservation>(device, bytes));
        }
    }
    if (state->experts || trim) {
        Q4CudaReleaseIdleCachedBuffers(0);
        if (state->experts) state->experts->finish();
    }
    kernels::Freeze();
    if (!state->profileOut.empty()) {
        const auto temp = state->profileOut + ".tmp." + std::to_string(getpid());
        std::ofstream out(temp);
        out << kernels::Report() << std::endl;
        out.close();
        if (!out) throw std::runtime_error("cannot write kernel profile");
        std::filesystem::rename(temp, state->profileOut);
    }
    if (state->layout.options.strict) memory::sealStrict();
    else {
        auto &totals = static_cast<Qwen4ExpModel *>(state->model.get())->draftTotals;
        totals.proposed = totals.accepted = 0;
        memory::seal(state->hostBytes);
    }
}

// Media is optional. Keep text serving independent of OpenSSL, and fail
// closed (no media cache keys) when its one-shot SHA-256 is unavailable.
static bool mediaKey(const Image &image, std::vector<int> &keys) {
#ifdef _WIN32
    // No libcrypto.so loader. Keep media requests out of the prefix cache.
    return false;
#else
    using Digest = unsigned char *(*)(const unsigned char *, size_t, unsigned char *);
    static const auto sha256 = []() -> Digest {
        for (auto name : {"libcrypto.so.3", "libcrypto.so.1.1", "libcrypto.so"}) {
            void *lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (!lib) continue;
            if (auto fn = dlsym(lib, "SHA256")) return reinterpret_cast<Digest>(fn);
            dlclose(lib);
        }
        return nullptr;
    }();
    // The engine owns a single processor/model. The sampled RGB buffer
    // determines the exact FP32 input. Video timestamps are also tokenized.
    static_assert(sizeof(int) == 4);
    std::array<int, 13> record{image.frames, image.height, image.width, image.gridH, image.gridW};
    if (!sha256 || !sha256(image.rgb.data(), image.rgb.size(),
                           reinterpret_cast<unsigned char *>(record.data() + 5))) return false;
    std::array<int, 8> key;
    if (!sha256(reinterpret_cast<const unsigned char *>(record.data()), sizeof(record),
                reinterpret_cast<unsigned char *>(key.data()))) return false;
    keys.insert(keys.end(), key.begin(), key.end());
    return true;
#endif
}

int Engine::launch(const std::vector<int> &tokens, const Sample &s, const Images &images) {
    if (state->replay) return images.empty() ? state->replay->launch(tokens, s) : -1;
    GenerationConfig cfg;
    cfg.input_token_length = int(tokens.size());
    cfg.output_token_limit = s.limit;
    cfg.output_token_least = s.force ? s.limit : 0;
    cfg.top_k = s.top_k;
    cfg.top_p = s.top_p;
    cfg.temperature = s.temperature;
    cfg.repeat_penalty = s.repetition;
    cfg.do_sample = s.top_k != 1 && s.temperature > 0;
    if (images.empty()) return state->model->LaunchResponseTokens(tokens, cfg);
    std::map<std::string, std::vector<Data *>> inputs;
    std::vector<std::unique_ptr<Data>> holders;
    std::vector<int> imageGrid, videoGrid, imageKeys, videoKeys;
    bool keyed = state->layout.options.prefix;
    for (auto &image : images) {
        std::vector<int> shape{image.height, image.width, 3};
        if (image.frames) shape.insert(shape.begin(),image.frames);
        if (image.frames < 0 || image.frames > 768 || image.height <= 0 || image.width <= 0 ||
            image.gridH <= 0 || image.gridW <= 0 || image.times.size() != size_t((image.frames+1)/2) ||
            image.rgb.size() != size_t(image.height)*image.width*3*std::max(1,image.frames))
            throw std::invalid_argument("inconsistent visual tensor");
        auto rgb = std::make_unique<Data>(FLOAT32, shape);
        rgb->Allocate();
        std::copy(image.rgb.begin(), image.rgb.end(), reinterpret_cast<float *>(rgb->cpuData));
        inputs[image.frames ? "video_frames" : "image_frames"].push_back(rgb.get());
        holders.push_back(std::move(rgb));
        auto &grid = image.frames ? videoGrid : imageGrid;
        grid.insert(grid.end(), {image.frames ? (image.frames+1)/2 : 1, image.gridH, image.gridW});
        if (keyed) keyed = mediaKey(image, image.frames ? videoKeys : imageKeys);
    }
    auto addMatrix = [&](const char *name, const std::vector<int> &values, int cols) {
        if (values.empty()) return;
        holders.emplace_back(new Data(q4core::INT32, {int(values.size()/cols), cols}));
        holders.back()->Allocate();
        std::memcpy(holders.back()->cpuData, values.data(), values.size() * sizeof(int));
        inputs[name] = {holders.back().get()};
    };
    addMatrix("image_grid_thw", imageGrid, 3);
    addMatrix("video_grid_thw", videoGrid, 3);
    if (keyed) {
        addMatrix("image_cache_keys", imageKeys, 8);
        addMatrix("video_cache_keys", videoKeys, 8);
    }
    int id = state->model->LaunchResponseTokens(tokens, cfg, inputs);
    if (id >= 0) for (auto &ptr : holders) ptr.release(); // owned by ResponseContext
    return id;
}
int Engine::fetch(int h, int *ids, int size, int *stats) {
    if (state->replay) return ids && stats && size > 0 ? state->replay->fetch(h, ids, size, stats) : -2;
    return state->model->FetchResponseTokensBatch(h, ids, size, stats);
}
void Engine::cancel(int h) {
    if (state->replay) {
        state->replay->cancel(h);
    } else state->model->AbortResponse(h);
}
}

