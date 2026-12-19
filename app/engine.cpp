#include "memory.h"
#include "engine.h"
#include "model.h"
#include "qwen4_exp.h"
#include <cstdlib>
#include <stdexcept>
#include <filesystem>

namespace q4 {
using namespace fastllm;
struct Engine::State {
    int chunk;
    std::unique_ptr<basellm> model;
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
static void env(const char *name, const std::string &value) {
    if (value.empty()) unsetenv(name);
    else if (setenv(name, value.c_str(), 1)) throw std::runtime_error(name);
}

Engine::Engine(const Plan &p) : state(new State) {
    state->chunk = p.chunk;
    memory::pin(std::max<size_t>(64ull << 20, (size_t(p.chunk) * 8192 + 4096) * (p.tp + 1)));
    std::string tp;
    if (p.tp > 1) {
        tp = "cuda:0";
        for (int i = 1; i < p.tp; ++i) tp += "," + std::to_string(i);
    }
    env("FASTLLM_TP", tp);
    env("FASTLLM_QWEN4_ENABLE_MTP", std::to_string(p.mtp));
    env("FASTLLM_QWEN4_MTP_MIN_P", p.min_p);
    env("FASTLLM_DFLASH_MODEL_PATH", p.draft);
    env("FASTLLM_DFLASH_BLOCK_SIZE", p.block ? std::to_string(p.block) : "");
    env("FASTLLM_PREFIX_CACHE", p.prefix ? "1" : "0");
    env("FASTLLM_CUDA_SERVING_WARMUP", "1");
    env("FASTLLM_CUDA_GRAPH", p.graph ? "1" : "0");
    SetThreads(p.threads);
    SetDeviceMap({{"cuda:0", 1}});
    const bool gpu = p.moe == "cuda:0";
    SetMoeDeviceMap({{gpu && !tp.empty() ? tp : p.moe, 1}});
    if (p.layers >= 0) {
        SetLayeredMoeDeviceMap({{tp.empty() ? "cuda:0" : tp, 1}});
        SetMoeDeviceLayers(p.layers);
    }
    SetMoeCudaCacheBytes(p.experts);
    SetNgramDevice(p.ngram);
    SetCudaSharedExpert(true);
    SetMaxTokens(p.context);
    SetCudaSlabMB(gpu || p.layers >= 0 ? 225 : 64);
    SetCudaEmbedding(true);
    SetCudaGraph(p.graph);
    ContextOptions context;
    context.maxLength = p.context;
    auto &m = state->model;
    if (std::filesystem::is_directory(p.model)) {
        auto proj = p.projection == "fp4" ? NVFP4_BLOCK_16 : type(p.projection);
        m = CreateLLMModelFromHF(p.model, DATA_AUTO_SOURCE, 128, true, "", "", false,
                                  false, FLOAT32, 128, "", context, false, proj);
    } else {
        m = CreateLLMModelFromGGUFFile(p.model, p.tokenizer, p.mtp_file, p.vision, context);
    }
    if (!m || m->model_struct != "qwen4_exp") throw std::runtime_error("only Qwen4 is supported");
    m->SetDataType(type(p.activation));
    if (p.precision == "w4a4" || p.precision == "w4a8")
        static_cast<Qwen4ExpModel *>(m.get())->SetNvfp4PrefillMode(
            p.precision == "w4a4" ? Nvfp4PrefillMode::Fast : Nvfp4PrefillMode::W4A8);
    else m->SetMoeAtype(type(p.precision));
    m->SetKVCacheDataType(type(p.kv));
    if (p.dp > 1) static_cast<Qwen4ExpModel *>(m.get())->ConfigureAttentionParallel(p.dp);
    m->maxBatch = p.batch;
    m->max_positions = p.context;
    m->tokensLimit = p.context;
    m->SetChunkedPrefillSize(p.chunk);
    m->SetSaveHistoryChat(p.prefix);
    if (p.resident) {
        KvMemConfig kv;
        kv.enabled = true;
        kv.maxTokens = p.context;
        kv.residentTokens = p.resident;
        kv.prefillTokens = p.chunk;
        m->ConfigureKvMem(kv);
    }
}
Engine::~Engine() = default;
void Engine::warm() {
    state->model->AutoWarmup();
    Sample s;
    s.force = true;
    s.limit = 4;
    std::vector<int> prompt(state->chunk, 1);
    int handle = launch(prompt, s);
    if (handle < 0) throw std::runtime_error("worker warmup launch failed");
    int ids[32], info[3], rc = 0;
    while ((rc = fetch(handle, ids, 32, info)) >= 0) {}
    if (rc != -1) throw std::runtime_error("worker warmup failed");
    memory::seal(512ull << 20);
}
int Engine::launch(const std::vector<int> &tokens, const Sample &s) {
    GenerationConfig cfg;
    cfg.input_token_length = int(tokens.size());
    cfg.output_token_limit = s.limit;
    cfg.output_token_least = s.force ? s.limit : 0;
    cfg.top_k = s.top_k;
    cfg.top_p = s.top_p;
    cfg.temperature = s.temperature;
    cfg.repeat_penalty = s.repetition;
    cfg.do_sample = s.top_k != 1 && s.temperature > 0;
    return state->model->LaunchResponseTokens(tokens, cfg);
}
int Engine::fetch(int h, int *ids, int size, int *stats) {
    return state->model->FetchResponseTokensBatch(h, ids, size, stats);
}
void Engine::cancel(int h) { state->model->AbortResponse(h); }
}

