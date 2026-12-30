#pragma once
#include <fastllm_runtime/hub/launch_v1.h>
#include "replay_policy.h"
#include <cstdlib>
namespace fastq4 {
int inspectGGUF(const std::string &, uint64_t &, uint64_t &, uint64_t &);
}
namespace fhlaunch {
struct Qwen : LaunchDefaults {
    static constexpr const char *name="fastq4", *method="mtp", *port="--serve";
    static constexpr bool modelId=true;
    static constexpr int sm=architecture(FH_SM);
    static constexpr int depth=3;
    static inline const string description =
        string(R"({"schema":1,"engine":"fastq4","family":"qwen4","sm":)" FH_SM
               R"(,"kv":["fp16","bf16","fp8"],"memory":["strict","pooled"],"speculative":["mtp","dflash2"],)") +
        (sm == 120 ? R"("precision":["w4a4","w4a8","fp8"])" : R"("precision":["fp8"])") +
        R"(,"engram":["cpu","mmap"],"formats":["gguf","safetensors","bf16-stacked"],"parallel":["tp","pp"],"protocols":["chat/completions","messages","responses","completions"]})";
    static int draftLimit(const Request &r, const Weights &w) {
        return r.spec=="dflash2" ? 7 : w.draftLimit;
    }
    static Weights inspect(const Path &model) {
        const bool gguf = model.extension()==".gguf" && std::filesystem::is_regular_file(model);
        Path dir = gguf ? std::filesystem::absolute(model).parent_path() : model;
        if (gguf && !std::filesystem::is_regular_file(dir/"config.json")) dir=dir.parent_path();
        auto config=metadata(dir/"config.json");
        require(text(config["model_type"])=="qwen4_moe","expected Qwen4 MoE");
        auto &t=config["text_config"];
        require(t["num_hidden_layers"]==40 && t["num_experts"]==256,"unsupported Qwen4 dimensions");
        Weights w;
        w.quantMethod=text(config["quantization_config"]["quant_method"]);
        w.maxContext=integer(t,"max_position_embeddings",2048,1048576,32768);
        w.draftLimit=number(t["mtp_num_hidden_layers"])>0 ? 8 : 0;
        if (gguf) {
            require(std::filesystem::is_regular_file(dir/"tiktoken.model") &&
                    std::filesystem::is_regular_file(dir/"tokenizer_config.json"), "missing Qwen4 tokenizer");
            uint64_t fixed=0, experts=0, table=0;
            w.draftLimit=fastq4::inspectGGUF(model.string(),fixed,experts,table) ? 8 : 0;
            require(fixed && experts && table, "incomplete Qwen4 GGUF weights or Ngram table");
            w.fixed=mib(fixed);
            w.experts=mib(experts);
            w.table=mib(table);
            w.quantMethod="gguf";
            w.draftDir=dir.string();
        } else {
            if (w.quantMethod.empty() && text(t["dtype"])=="bfloat16") {
                require(t["hidden_size"]==2048 && t["moe_intermediate_size"]==512,
                        "unsupported Qwen4 BF16 dimensions");
                w.quantMethod="bf16";
            }
            w.scan(dir,"model.safetensors.index.json");
        }
        return w;
    }
    static void check(const Request &r,const Weights &w) {
        require(r.kv!="fp4" && r.spec!="dspark","unsupported Qwen4 option");
        if (w.quantMethod=="bf16")
            require(r.cards==1 && !r.resident && r.memory!="pooled" && r.spec!="dflash2" &&
                    r.batch<=1 && r.profile!="api",
                    "stacked BF16 requires single-request strict mode with MTP or speculation off");
        require(r.engram!="cpu" || (w.table>0 && w.quantMethod!="gguf" && r.cards==1),
                "resident N-gram requires single GPU safetensors weights");
        require(r.memory!="strict" || (r.cards==1 && !r.resident),"strict mode needs one GPU and resident KV");
        require(!r.resident || r.cards==1,"tiered KV requires single GPU in this profile");
        require(r.precision=="auto" || (r.precision=="fp8" ? w.quantMethod=="fp8" :
                w.quantMethod=="modelopt" && r.sm==120),"incompatible compute precision");
        if(r.spec=="dflash2"){
            const char *path=std::getenv("FASTLLM_HUB_FASTQ4_DFLASH_DIR");
            require(path && Path(path).is_absolute() && std::filesystem::is_regular_file(Path(path)/"model.safetensors"),"DFlash2 checkpoint missing");
            auto d=metadata(Path(path)/"config.json");
            require(number(d["block_size"])>=(r.width?r.width+1:8),"DFlash2 block too large");
        }
    }
    static void fit(Plan &p,const Request &r,const Weights &w) {
        bool strict=r.memory!="pooled" && r.cards==1 && !r.resident;
        // On older SMs direct NVFP4 mappings are unavailable. Auto may use
        // the CPU expert scheduler, explicit strict requests cannot.
        if (r.memory=="auto" && w.quantMethod=="modelopt" && r.sm!=120 && r.offload!="deny") strict=false;
        if (w.quantMethod=="gguf") {
            p.arg("--tokenizer",w.draftDir);
            if (r.memory=="auto") strict=false;
        }
        p.memory=strict?"strict":"pooled";
        p.dtype=r.kv=="auto"?"fp16":r.kv;
        p.precision=r.precision;
        p.resident=r.resident;
        Size tokens=Size(r.resident?r.resident:p.context)*(strict?p.batch:1);
        // Keep this in sync with Placement::apply and Engine's serving window.
        p.fixed=w.fixed+w.vision+w.draft;
        p.kv=mib(tokens*24*1024)+p.batch*72;
        const int chunk=fastq4::servingChunk(p.context,std::min(p.chunk,p.context-8),strict,
                                             p.batch,r.engram=="cpu");
        p.workspace=1700+mib(Size(chunk)*270*1024)+fastq4::batchWorkspaceMiB(p.batch);
        if (w.quantMethod=="bf16") p.workspace+=fastq4::stackedWorkspaceMiB(chunk);
        p.graphs=(p.prefix?66*p.batch:0)+256+(r.cards==2?512:0);
        if(strict) p.graphs+=fastq4::extraGraphMiB(p.context,w.quantMethod=="bf16"?4096:chunk,p.batch);
        p.draft=fastq4::draftWorkspaceMiB(p.batch,p.context,p.width,strict && p.method=="mtp");
        if(p.method=="dflash2") p.draft+=1024+mib(tokens*5120);
        p.extra=512;
        Size full=(w.experts*17/16+r.cards-1)/r.cards;
        Size room=std::max<Size>(0,r.budget-p.peak());
        bool canMap=r.offload!="deny" && r.cards==1 && (!strict ||
            (w.quantMethod!="gguf" && (w.quantMethod!="modelopt" || r.sm==120)));
        p.experts=canMap?std::min(full,room):full;
        p.hybrid=p.experts<full;
        p.host=3072+(p.hybrid?w.experts:0)+mib(Size(p.context-p.resident)*(p.resident?24*1024:0));
        if(r.engram=="cpu") {
            p.host+=w.table;
            p.arg("--ngram","cpu");
        }
        p.arg("--effort","off");
        p.arg("--kv",p.dtype);
        p.arg("--chunk",p.chunk);
        if(r.threads) p.arg("--threads",r.threads);
        if(p.precision!="auto") p.arg("--precision",p.precision);
        p.args.push_back(strict?"--strict-memory":"--pooled-memory");
        if(r.cards==2) p.arg("--"+p.parallel,2);
        else if(r.offload=="deny") p.arg("--moe","cuda:0");
        else p.arg("--gpu-mib",std::max(1,r.budget-512));
        if(p.resident) p.arg("--resident",p.resident);
        else if(!strict) p.arg("--kv-mib",p.kv);
        if(p.prefix) p.args.push_back("--prefix");
        if(p.method=="dflash2") {
            p.arg("--dflash",std::getenv("FASTLLM_HUB_FASTQ4_DFLASH_DIR"));
            p.arg("--block",p.width+1);
        } else if(p.width) p.arg("--mtp",p.width);
        if(p.width) p.arg("--draft-min-p",r.threshold);
    }
};
}
