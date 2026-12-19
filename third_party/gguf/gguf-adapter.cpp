#include "gguf.h"
#include "executor.h"
#include <climits>

namespace fastllm {
    void RestoreQwenGGUFVisionPatch(basellm &model, const std::string &prefix) {
        const std::string name = prefix + "patch_embed.proj.weight";
        auto &weights = model.weight.weight;
        auto a = weights.find(name + ".gguf_part0"), b = weights.find(name + ".gguf_part1");
        if (a == weights.end() && b == weights.end()) return;
        AssertInFastLLM(a != weights.end() && b != weights.end() &&
                        a->second.dataType == b->second.dataType && a->second.dims == b->second.dims &&
                        a->second.dims.size() == 4, "Incompatible Qwen GGUF temporal patch slices.");
        Data &first = a->second, &second = b->second;
        auto dims = first.dims;
        dims.insert(dims.begin() + 2, 1);
        first.Reshape(dims);
        second.Reshape(dims);
        // Reassemble [output, channel, time, height, width] before flattening each patch.
        auto &out = weights[name];
        Cat(first, second, 2, out);
        out.Reshape({dims[0], -1});
        out.name = name;
        out.isModelWeight = true;
        weights.erase(name + ".gguf_part0");
        weights.erase(name + ".gguf_part1");
        model.MoveSpecialWeightToCudaIfNeeded(name, out);
    }

    void ConfigureQwen4GGUFVision(basellm &model, const std::string &path, int hiddenSize) {
        json11::Json metadata;
        ReadGGUFMetaData(path, metadata);
        const auto &params = metadata["params"];
        AssertInFastLLM(params["general.architecture"].string_value() == "clip" &&
                        params["clip.projector_type"].string_value() == "qwen3vl_merger" &&
                        params["clip.vision.projection_dim"].int_value() == hiddenSize,
                        "Expected a Qwen vision merger matching the target hidden size.");
        for (const auto &enabled : params["clip.vision.is_deepstack_layers"].array_items())
            AssertInFastLLM(!enabled.bool_value() && enabled.int_value() == 0, "Qwen4 deepstack vision is unsupported.");
        for (const auto &field : {std::pair<const char *, const char *>{"depth", "block_count"},
                                  {"hidden_size", "embedding_length"}, {"intermediate_size", "feed_forward_length"},
                                  {"num_heads", "attention.head_count"}, {"out_hidden_size", "projection_dim"},
                                  {"patch_size", "patch_size"}, {"spatial_merge_size", "spatial_merge_size"}}) {
            const int value = params[std::string("clip.vision.") + field.second].int_value();
            AssertInFastLLM(value > 0, std::string("Invalid projector field: ") + field.second);
            model.weight.AddDict(std::string("vision_config.") + field.first, std::to_string(value));
        }
        const int patch = params["clip.vision.patch_size"].int_value();
        const int pixels = params["clip.vision.image_size"].int_value();
        AssertInFastLLM(pixels >= patch && pixels % patch == 0, "Invalid Qwen4 vision position grid.");
        const int64_t grid = pixels / patch;
        model.weight.AddDict("vision_config.num_position_embeddings", std::to_string(grid * grid));
        for (const auto &entry : {std::pair<const char *, const char *>{"<|image_pad|>", "image_token_id"},
                                  {"<|video_pad|>", "video_token_id"}}) {
            const auto &tokens = model.weight.tokenizer.stringToTokenDict;
            auto it = tokens.find(entry.first);
            if (it != tokens.end()) model.weight.AddDict(entry.second, std::to_string(it->second));
        }
    }

    // llama.cpp exports projections sharing an input as concatenated rows. Each
    // view is a whole number of quantized rows and can use the usual importer.
    void PrepareQwen4GGUFTasks(const json11::Json &params, std::vector<ReadGGUFTask> &tasks) {
        const int64_t hidden = params["qwen4exp.embedding_length"].int_value();
        const int64_t hc = params["qwen4exp.hyper_connection.count"].int_value();
        const int64_t lowRank = params["qwen4exp.hyper_connection.low_rank"].int_value();
        const int64_t heads = params["qwen4exp.ssm.time_step_rank"].int_value();
        const int64_t keys = int64_t(params["qwen4exp.ssm.group_count"].int_value()) *
                             params["qwen4exp.ssm.state_size"].int_value();
        const int64_t values = params["qwen4exp.ssm.inner_size"].int_value();
        const size_t original = tasks.size();
        for (size_t i = 0; i < original; ++i) {
            auto &task = tasks[i];
            const auto dot = task.tensor.name.find('.', 4); // blk.<layer>.<projection>
            if (dot == std::string::npos) continue;
            const auto suffix = task.tensor.name.substr(dot + 1);
            const char *first, *second;
            int64_t rows, tail, columns;
            if (suffix == "attn_qkv_gate.weight") {
                first = "in_proj_qkv.weight"; second = "in_proj_z.weight";
                rows = 2 * keys + values; tail = values; columns = hidden;
            } else if (suffix == "ssm_beta_alpha.weight") {
                first = "in_proj_b.weight"; second = "in_proj_a.weight";
                rows = tail = heads; columns = hidden;
            } else if (suffix == "hc_attn_down_inject.weight" || suffix == "hc_ffn_down_inject.weight") {
                first = "input_mix_weight_down.weight"; second = "block_inject_weight.weight";
                rows = lowRank; tail = hc; columns = hidden * hc;
            } else {
                continue;
            }
            AssertInFastLLM(rows > 0 && tail > 0 && columns > 0 && task.tensor.dims.size() == 2 &&
                            task.tensor.ne[0] == columns && task.tensor.ne[1] == rows + tail,
                            "Invalid fused Qwen4 GGUF projection: " + task.tensor.name);
            auto setRows = [](ggml_tensor &t, int64_t n) {
                t.dims[0] = t.ne[1] = n;
                t.nb[2] = t.nb[3] = n * t.nb[1];
            };
            auto next = task;
            const auto ext = task.name.rfind('.');
            const auto base = task.name.substr(0, task.name.rfind('.', ext - 1) + 1);
            task.name = base + first;
            next.name = base + second;
            setRows(task.tensor, rows);
            setRows(next.tensor, tail);
            next.offset += rows * task.tensor.nb[1];
            tasks.push_back(std::move(next));
        }
    }

    static std::vector<GGUFWeightReplaceRule> Qwen4GGUFWeightRules() {
        using Rule = GGUFWeightReplaceRule;
        const std::string base = "model.language_model.";
        const std::string layer = base + "layers.$1.";
        std::vector<Rule> rules;
        auto add = [&](const std::string &pattern, const std::string &name,
                       Rule::GGUFWeightReplaceType type = Rule::GGUFWeightReplaceForceFP16) {
            rules.emplace_back(std::regex("^" + pattern + "$"), name, type);
        };
        // Keep large attention/output projections packed. Shared gate/up and
        // auxiliary merges retain FP16. GDN reorders activations at projection.
        add(R"(token_embd\.weight)", base + "embed_tokens.weight", Rule::GGUFWeightReplaceForceFP32);
        add(R"(output\.weight)", "lm_head.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(per_layer_token_embd\.weight)", base + "ple_embedding.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(output_hc_norm\.weight)", base + "hyper_connection_mixer.hc_norm.weight", Rule::GGUFWeightReplaceForceFP32);
        for (const auto &kind : {"down", "up"}) {
            add("output_hc_" + std::string(kind) + R"(\.weight)",
                base + "hyper_connection_mixer.input_mix_weight_" + kind + ".weight");
        }
        for (const auto &connection : {std::pair<std::string, std::string>{"attn", "attn_hyper_connection"},
                                      {"ffn", "mlp_hyper_connection"}}) {
            const std::string source = R"(blk\.(\d+)\.hc_)" + connection.first;
            const std::string target = layer + connection.second + ".";
            add(source + R"(_norm\.weight)", target + "hc_norm.weight", Rule::GGUFWeightReplaceForceFP32);
            add(source + R"(_(down|up)\.weight)", target + "input_mix_weight_$2.weight");
            add(source + R"(_down_inject\.weight)", target + "down_inject.weight");
            add(source + R"(_inject\.weight)", target + "block_inject_weight.weight");
        }
        add(R"(blk\.(\d+)\.attn_(q|k|v)\.weight)", layer + "self_attn.$2_proj.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(blk\.(\d+)\.attn_output\.weight)", layer + "self_attn.o_proj.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(blk\.(\d+)\.attn_(q|k)_norm\.weight)", layer + "self_attn.$2_norm.weight", Rule::GGUFWeightReplaceForceFP32);
        add(R"(blk\.(\d+)\.indexer\.(q|k)_proj\.weight)", layer + "self_attn.indexer.index_$2_proj.weight");
        add(R"(blk\.(\d+)\.indexer\.(q|k)_norm\.weight)", layer + "self_attn.indexer.$2_layernorm.weight", Rule::GGUFWeightReplaceForceFP32);
        add(R"(blk\.(\d+)\.attn_qkv_gate\.weight)", layer + "linear_attn.in_proj_qkvz.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(blk\.(\d+)\.ssm_beta_alpha\.weight)", layer + "linear_attn.in_proj_ba.weight");
        add(R"(blk\.(\d+)\.attn_qkv\.weight)", layer + "linear_attn.in_proj_qkv.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(blk\.(\d+)\.attn_gate\.weight)", layer + "linear_attn.in_proj_z.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(blk\.(\d+)\.ssm_beta\.weight)", layer + "linear_attn.in_proj_b.weight");
        add(R"(blk\.(\d+)\.ssm_alpha\.weight)", layer + "linear_attn.in_proj_a.weight");
        add(R"(blk\.(\d+)\.ssm_out\.weight)", layer + "linear_attn.out_proj.weight", Rule::GGUFWeightReplaceDirect);
        add(R"(blk\.(\d+)\.ssm_conv1d\.weight)", layer + "linear_attn.conv1d.weight", Rule::GGUFWeightReplaceForceFP32);
        add(R"(blk\.(\d+)\.ssm_a)", layer + "linear_attn.A_log", Rule::GGUFWeightReplaceForceFP32);
        add(R"(blk\.(\d+)\.ssm_dt\.bias)", layer + "linear_attn.dt_bias", Rule::GGUFWeightReplaceForceFP32);
        add(R"(blk\.(\d+)\.ssm_norm\.weight)", layer + "linear_attn.norm.weight", Rule::GGUFWeightReplaceForceFP32);
        add(R"(blk\.(\d+)\.ffn_gate_inp\.weight)", layer + "mlp.gate.weight");
        add(R"(blk\.(\d+)\.ffn_gate_inp_shexp\.weight)", layer + "mlp.shared_expert_gate.weight");
        add(R"(blk\.(\d+)\.ffn_(gate|up|down)_shexp\.weight)", layer + "mlp.shared_expert.$2_proj.weight");
        rules.emplace_back(std::regex(R"(^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$)"),
            std::vector<std::string>{layer + "mlp.experts.", ".$2_proj.weight"}, Rule::GGUFWeightReplacePacked);
        add(R"(blk\.(\d+)\.ple_(key|value)\.weight)", layer + "ple.$2_proj.weight");
        add(R"(blk\.(\d+)\.ple_norm_(key|query|conv)\.weight)", layer + "ple.norm_$2.weight", Rule::GGUFWeightReplaceForceFP32);
        add(R"(blk\.(\d+)\.ple_conv1d\.weight)", layer + "ple.conv1d.weight", Rule::GGUFWeightReplaceForceFP32);
        // Stage next-token weights under their source layer until the sidecar is validated.
        const std::string next = R"(blk\.(\d+)\.nextn\.)";
        add(next + R"(eh_proj\.weight)", layer + "nextn.eh_proj.weight");
        add(next + R"(enorm\.weight)", layer + "nextn.pre_fc_norm_embedding.weight", Rule::GGUFWeightReplaceForceFP32);
        add(next + R"(hnorm\.weight)", layer + "nextn.pre_fc_norm_hidden.weight", Rule::GGUFWeightReplaceForceFP32);
        add(next + R"(hc_head_norm\.weight)", layer + "nextn.hyper_connection_mixer.hc_norm.weight", Rule::GGUFWeightReplaceForceFP32);
        add(next + R"(hc_head_(up|down)\.weight)", layer + "nextn.hyper_connection_mixer.input_mix_weight_$2.weight");
        // Legacy MTP sidecars retain HF tensor names and pack the gate/up experts together.
        rules.emplace_back(std::regex(R"(^mtp\.layers\.0\.mlp\.experts\.gate_up_proj$)"),
            std::vector<std::string>{"mtp.layers.0.mlp.experts.", ".gateup_proj.weight"}, Rule::GGUFWeightReplacePacked);
        rules.emplace_back(std::regex(R"(^mtp\.layers\.0\.mlp\.experts\.down_proj$)"),
            std::vector<std::string>{"mtp.layers.0.mlp.experts.", ".down_proj.weight"}, Rule::GGUFWeightReplacePacked);
        add(R"((mtp\..*norm.*\.weight))", "$1", Rule::GGUFWeightReplaceForceFP32);
        add(R"((mtp\.(?!.*norm).*\.weight))", "$1");
        return rules;
    }

    std::vector <GGUFWeightReplaceRule> GetGGUFWeightReplaceRules(const std::string &arch) {
        if (arch == "qwen4_exp" || arch == "qwen4_moe" || arch == "qwen4exp")
            return Qwen4GGUFWeightRules();
        if (arch != "qwen4_mmproj") throw std::invalid_argument("unsupported GGUF type: " + arch);
        return
                {
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.blk\.(\d+)\.attn_qkv\.(weight|bias)$)"),
                        "model.visual.blocks.$1.attn.qkv.$2"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.blk\.(\d+)\.attn_out\.(weight|bias)$)"),
                        "model.visual.blocks.$1.attn.proj.$2"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.blk\.(\d+)\.ffn_up\.(weight|bias)$)"),
                        "model.visual.blocks.$1.mlp.linear_fc1.$2"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.blk\.(\d+)\.ffn_down\.(weight|bias)$)"),
                        "model.visual.blocks.$1.mlp.linear_fc2.$2"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.blk\.(\d+)\.ln1\.(weight|bias)$)"),
                        "model.visual.blocks.$1.norm1.$2"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.blk\.(\d+)\.ln2\.(weight|bias)$)"),
                        "model.visual.blocks.$1.norm2.$2"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.post_ln\.(weight|bias)$)"),
                        "model.visual.merger.norm.$1"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^mm\.0\.(weight|bias)$)"),
                        "model.visual.merger.linear_fc1.$1"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^mm\.2\.(weight|bias)$)"),
                        "model.visual.merger.linear_fc2.$1"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.position_embd\.weight$)"),
                        "model.visual.pos_embed.weight"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.patch_embd\.bias$)"),
                        "model.visual.patch_embed.proj.bias"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.patch_embd\.weight\.1$)"),
                        "model.visual.patch_embed.proj.weight.gguf_part1"
                    ),
                    GGUFWeightReplaceRule(
                        std::regex(R"(^v\.patch_embd\.weight$)"),
                        "model.visual.patch_embed.proj.weight.gguf_part0"
                    )
                }
        ;
    }
}
