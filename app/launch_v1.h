// FastLLM Hub Launch v1. Vendored from spec/launch_v1.h. No CUDA context, weight
// reads or allocator changes during planning. Each engine supplies its own policy.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef FASTLLM_HUB_RAPIDJSON
#include <rapidjson/document.h>
#else
#include "json11.hpp"
#endif

namespace fhlaunch {
using std::string;
using std::vector;
using Path = std::filesystem::path;
using Size = int64_t;
constexpr int architecture(const char *s) {
    int sm=0;
    for (;*s>='0' && *s<='9';++s) sm=sm*10+(*s-'0');
    return sm;
}
inline void require(bool b, const string &why) {
    if (!b) throw std::invalid_argument(why);
}
#ifdef FASTLLM_HUB_RAPIDJSON
using Json = rapidjson::Value;
using Document = rapidjson::Document;
inline Document parse(const string &s) {
    Document d;
    d.Parse(s.data(), s.size());
    require(!d.HasParseError() && d.IsObject(), "expected a JSON object");
    return d;
}
inline const Json &get(const Json &j, const char *key) {
    static const Json missing;
    return j.IsObject() && j.HasMember(key) ? j[key] : missing;
}
inline string text(const Json &j, string fallback = {}) {
    if (j.IsNull()) return fallback;
    require(j.IsString(), "expected string");
    return string(j.GetString(), j.GetStringLength());
}
inline Size number(const Json &j, Size fallback = 0) {
    if (j.IsNull()) return fallback;
    require(j.IsInt64(), "expected integer");
    return j.GetInt64();
}
template<class F> void each(const Json &j, F f) {
    require(j.IsObject(), "missing object");
    for (auto it = j.MemberBegin(); it != j.MemberEnd(); ++it) f(text(it->name), it->value);
}
inline Size bytes(const Json &v, Size limit) {
    const auto &a = get(v, "data_offsets");
    require(a.IsArray() && a.Size() == 2, "missing tensor offsets");
    auto lo = number(a[0], -1), hi = number(a[1], -1);
    require(lo >= 0 && hi >= lo && hi <= limit, "tensor offsets outside file");
    return hi - lo;
}
#else
using Json = json11::Json;
inline Json parse(const string &s) {
    string err;
    auto j = Json::parse(s, err);
    require(err.empty() && j.is_object(), "expected a JSON object");
    return j;
}
inline const Json &get(const Json &j, const char *key) { return j[key]; }
inline string text(const Json &j, string fallback = {}) {
    if (j.is_null()) return fallback;
    require(j.is_string(), "expected string");
    return j.string_value();
}
inline Size number(const Json &j, Size fallback = 0) {
    if (j.is_null()) return fallback;
    double d = j.number_value();
    require(j.is_number() && std::abs(d) <= 9007199254740991. && std::floor(d) == d, "expected integer");
    return Size(d);
}
template<class F> void each(const Json &j, F f) {
    require(j.is_object(), "missing object");
    for (const auto &kv : j.object_items()) f(kv.first, kv.second);
}
inline Size bytes(const Json &v, Size limit) {
    const auto &a = v["data_offsets"];
    require(a.array_items().size() == 2, "missing tensor offsets");
    auto lo = number(a[0], -1), hi = number(a[1], -1);
    require(lo >= 0 && hi >= lo && hi <= limit, "tensor offsets outside file");
    return hi - lo;
}
#endif
inline string read(std::istream &in, size_t n) {
    require(n && n <= (64u << 20), "invalid metadata size");
    string result(n, 0);
    require(bool(in.read(result.data(), n)), "incomplete metadata");
    return result;
}
inline auto metadata(const Path &path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "model metadata missing");
    return parse(read(in, std::filesystem::file_size(path)));
}
inline Size mib(Size n) { return (n + 1048575) / 1048576; }
struct Weights {
    Size fixed = 0, experts = 0, table = 0, vision = 0, draft = 0;
    int maxContext = 0, draftLimit = 0;
    string quantMethod;
    void scan(const Path &dir, const string &index) {
        // The index provides the file list. Tensor shapes and offsets come
        // exclusively from the bounded, length-prefixed safetensors headers.
        vector<string> files;
        auto manifest = metadata(dir / index);
        each(get(manifest, "weight_map"), [&](const string &, const Json &value) {
            auto file = text(value);
            require(file.size() > 12 && file.substr(file.size()-12) == ".safetensors" &&
                    file.find_first_of("/\\:") == string::npos && file.find('\0') == string::npos, "invalid shard name");
            if (std::find(files.begin(),files.end(),file)==files.end()) files.push_back(file);
            require(files.size() <= 4096, "too many shards");
        });
        Size total = 0;
        for (auto &file : files) {
            auto path = dir / file;
            std::ifstream in(path, std::ios::binary);
            uint64_t n = 0;
            require(bool(in.read(reinterpret_cast<char*>(&n),8)), "missing shard");
            auto header = parse(read(in,n));
            Size available = Size(std::filesystem::file_size(path)) - 8 - Size(n);
            require(available >= 0 && available <= (1LL<<42), "invalid shard size");
            Size accounted = 0;
            each(header,[&](const string &name,const Json &v) {
                if (name=="__metadata__") return;
                auto size = bytes(v,available);
                require(size <= available-accounted, "invalid tensor size");
                accounted += size;
                auto has = [&](const char *s){return name.find(s)!=string::npos;};
                if (has("ngram_embedding.") || has("ple_embedding.") || has("engram.")) table += size;
                else if (has(".experts.")) experts += size;
                else if (has("vision") || has("visual.")) vision += size;
                else if (has("mtp")) draft += size;
                else fixed += size;
            });
            total += accounted;
        }
        require(total && experts && fixed && total==number(get(get(manifest,"metadata"),"total_size"),total),
                "incomplete or unsupported expert checkpoint");
        for (auto p : {&fixed,&experts,&table,&vision,&draft}) *p=mib(*p);
        if (!draft) draftLimit=0;
    }
    void print() const {
        std::cout << R"(,"max_context":)" << maxContext << R"(,"draft_limit":)" << draftLimit
                  << R"(,"weights_mib":{"fixed":)" << fixed << R"(,"experts":)" << experts
                  << R"(,"table":)" << table << R"(,"vision":)" << vision << R"(,"draft":)" << draft << "}";
    }
};
inline int integer(const Json &j,const char *k,int min,int max,int fallback=0) {
    Size x=number(get(j,k),fallback);
    require(x>=min && x<=max,string("invalid ")+k);
    return int(x);
}
inline string choice(const Json &j,const char *k,std::initializer_list<string> options) {
    string x=text(get(j,k),*options.begin());
    require(std::find(options.begin(),options.end(),x)!=options.end(),string("unsupported ")+k);
    return x;
}
struct Request {
    string profile, offload, prefix, spec, memory, kv, engram, threshold, parallel, precision;
    int context, batch, budget, host, cards, sm, chunk, resident, width, threads;
    bool budgetLocked;
    explicit Request(const Json &j) {
        integer(j,"schema",1,1);
        profile=choice(j,"profile",{"auto","chat","agent","api","long"});
        offload=choice(j,"offload",{"auto","allow","deny"});
        prefix=choice(j,"prefix_cache",{"auto","on","off"});
        spec=choice(j,"speculative",{"auto","off","mtp","dspark","dflash2"});
        memory=choice(j,"memory",{"auto","strict","pooled"});
        kv=choice(j,"kv",{"auto","fp16","fp8","bf16","fp4"});
        precision=choice(j,"precision",{"auto","w4a4","w4a8","fp8"});
        engram=choice(j,"engram",{"auto","mmap","cpu"});
        parallel=choice(j,"parallel",{"auto","tp","pp"});
        threshold=choice(j,"threshold",{"auto","0","0.1","0.2","0.3","0.5"});
        context=integer(j,"context",0,1048576);
        batch=integer(j,"concurrency",0,128);
        budget=integer(j,"gpu_mib",1,1048576);
        budgetLocked=integer(j,"budget_locked",0,1,1)!=0;
        host=integer(j,"host_mib",1,16777216);
        cards=integer(j,"cards",1,2,1);
        sm=integer(j,"sm",1,999);
        chunk=integer(j,"chunk",0,131072);
        width=integer(j,"draft_tokens",0,8);
        resident=integer(j,"resident",0,1048576);
        threads=integer(j,"threads",0,256);
        require(!context || context>=2048,"minimum context is 2048");
        require(!chunk || chunk>=64,"minimum chunk is 64");
        require(parallel=="auto" || cards==2,"parallel strategy requires two GPUs");
        require(spec!="off" || (!width && threshold=="auto"),"draft options require speculation");
    }
};
struct Plan {
    int context=0, batch=0, width=0, chunk=0, resident=0;
    bool prefix=false, hybrid=false;
    Size fixed=0, experts=0, kv=0, workspace=0, graphs=0, draft=0, host=0, extra=0;
    string threshold="auto", method="off", memory="strict", dtype, parallel="single", precision="auto";
    vector<string> args;
    Size steady() const {return fixed+experts+kv+workspace+graphs+draft;}
    Size peak() const {return steady()+extra;}
    void arg(string key,string value) {args.push_back(key);args.push_back(value);}
    void arg(string key,Size value) {arg(key,std::to_string(value));}
    void print() const {
        std::cout << R"({"context":)" << context << R"(,"concurrency":)" << batch
            << R"(,"prefix_cache":)" << (prefix?"true":"false") << R"(,"speculative":")" << method
            << R"(","threshold":")" << threshold << R"(","draft_tokens":)" << width << R"(,"mode":")" << (hybrid?"hybrid":"gpu")
            << R"(","memory":")" << memory << R"(","kv":")" << dtype << R"(","precision":")" << precision
            << R"(","parallel":")" << parallel << R"(","chunk":)" << chunk << R"(,"resident":)" << resident
            << R"(,"estimate_mib":{"fixed":)" << fixed << R"(,"expert_cache":)" << experts
            << R"(,"kv":)" << kv << R"(,"workspace":)" << workspace << R"(,"graphs":)" << graphs
            << R"(,"draft":)" << draft << R"(,"steady":)" << steady() << R"(,"peak":)" << peak()
            << R"(,"host":)" << host << "}}";
    }
};
// A locked field has exactly one candidate. No implicit precision change.
inline vector<int> candidates(int locked, int start, int floor) {
    if (locked) return {locked};
    vector<int> out;
    for (int n=start; n>=floor; n/=2) out.push_back(n);
    return out;
}
inline int autoContext(const string &profile) {
    return profile=="long" ? 262144 : profile=="agent" ? 65536 : profile=="api" ? 16384 : 32768;
}
template<class Engine>
inline vector<Plan> search(const Request &r,const Weights &w,Size &gpuShort, Size &hostShort) {
    Engine::check(r,w);
    const bool api=r.profile=="api";
    require(r.context<=w.maxContext,"context exceeds model limit");
    require(r.resident<=(r.context?r.context:w.maxContext),"resident KV exceeds context");
    int ctx=std::min(std::max(autoContext(r.profile),r.resident),w.maxContext);
    auto lengths=candidates(r.context,ctx,2048);
    auto batches=candidates(r.batch,api?4:1,1);
    int limit=r.spec=="dflash2"?7:w.draftLimit;
    bool mayDraft=limit && !(r.parallel=="pp" && r.spec=="auto");
    require(r.spec=="auto" || r.spec=="off" || mayDraft,"draft weights missing");
    require(r.width<=limit,"unsupported draft length");
    const bool forceDraft=r.width || r.threshold!="auto" || (r.spec!="auto" && r.spec!="off");
    require(!forceDraft || mayDraft,"draft unavailable with these options");
    int preferred=r.spec=="dflash2"?7:std::min(limit,Engine::depth);
    vector<int> drafts{r.width?r.width:r.spec=="off" || !mayDraft || (api&&!forceDraft)?0:preferred};
    if (!forceDraft && drafts.front()) drafts.push_back(0);
    vector<Plan> valid;
    Size nearest=std::numeric_limits<Size>::max();
    for(int context:lengths) for(int batch:batches) for(int width:drafts) {
        if (r.resident>context) continue;
        // Try smaller work tiles only when the preferred size cannot fit.
        for(int chunk:candidates(r.chunk,std::min(4096,context/64*64),256)) {
            Plan p;
            p.context=context;
            p.batch=batch;
            p.width=width;
            p.threshold=r.threshold;
            if (width) p.method=r.spec=="dflash2"?"dflash2":Engine::method;
            if (r.cards==2) p.parallel=r.parallel=="pp"?"pp":"tp";
            p.chunk=chunk;
            p.prefix=r.prefix=="on" || (r.prefix=="auto" && (r.profile=="agent" || r.profile=="chat" || r.profile=="auto"));
            p.arg("--context",context);
            p.arg("--batch",batch);
            Engine::fit(p,r,w);
            Size gs=std::max<Size>(0,p.peak()-r.budget);
            Size hs=std::max<Size>(0,p.host-r.host);
            if(gs+hs<nearest){gpuShort=gs;hostShort=hs;nearest=gs+hs;}
            if(!gs && !hs && !(p.hybrid && r.offload=="deny")) {
                valid.push_back(std::move(p));
                break;
            }
        }
    }
    // Keep the profile's primary target, then prefer GPU placement and drafts.
    std::stable_sort(valid.begin(),valid.end(),[&](const Plan &a,const Plan &b){
        if(api && a.batch!=b.batch) return a.batch>b.batch;
        if(r.profile!="long" && a.hybrid!=b.hybrid) return !a.hybrid;
        if(a.context!=b.context) return a.context>b.context;
        if(a.hybrid!=b.hybrid) return !a.hybrid;
        return a.width>b.width;
    });
    if(valid.size()>3) valid.resize(3);
    return valid;
}
}
#include "launch_cli.h"

namespace fhlaunch {
inline void printPlans(const vector<Plan> &plans, Size gpu, Size host) {
    std::cout<<R"(,"gpu_short_mib":)"<<gpu<<R"(,"host_short_mib":)"<<host<<R"(,"plans":[)";
    for(size_t i=0;i<plans.size();++i) {if(i) std::cout << ',';plans[i].print();}
    std::cout<<"]}\n";
}
// Both CLI and --config use the engine's own plan-to-argv mapping. Keep owned
// strings alive until the process exits (fastnano uses views).
struct Args {
    bool requireGpu=false;
    vector<string> storage;
    vector<char*> pointers;
    template<class Engine>
    bool apply(int &argc,char **&argv,const string &model,const string &port,const string &id,
               const Request &request,const vector<Plan> &plans,size_t index) {
        require(index<plans.size(),"requested configuration cannot fit or candidate unavailable");
        const auto &plan=plans[index];
        requireGpu=request.offload=="deny";
        storage={argv[0],model,Engine::port,port};
        if(Engine::modelId) storage.insert(storage.end(),{"--model-name",id});
        storage.insert(storage.end(),plan.args.begin(),plan.args.end());
        for(auto &arg:storage) pointers.push_back(arg.data());
        argc=int(pointers.size());
        pointers.push_back(nullptr);
        argv=pointers.data();
        return false;
    }
    template<class Engine>
    bool prepare(int &argc,char **&argv) {
        if(argc<2) return false;
        string op=argv[1];
        if(op=="--hub-help") {
            std::cout<<Engine::name<<" MODEL --hub [--dry-run] [--port 8000] [--candidate 0|1|2]\n"
                "  --profile auto|chat|agent|api|long --context 64K --concurrency 4 --devices 0,1\n"
                "  --gpu-memory 16G --host-memory 64G --parallel auto|tp|pp --offload auto|allow|deny\n"
                "  --memory auto|strict|pooled --kv TYPE --precision TYPE --prefix-cache auto|on|off\n"
                "  --speculative METHOD --draft-tokens N --threshold P --chunk N --resident N --threads N --engram MODE\n"
                "See --describe-json for engine-specific choices. Omit options for automatic planning.\n";
            return true;
        }
        if(cli::unified(argc,argv)) {
            cli::Options opts(argc,argv,Engine::name);
            auto w=Engine::inspect(Path(op));
            auto result=cli::choose<Engine>(opts,w);
            Request request(parse(result.input));
            if(opts.dry) {
                std::cout<<R"({"schema":1,"engine":")"<<Engine::name<<R"(","devices":[)"<<result.ids
                    <<R"(],"gpu_mib":)"<<request.budget<<R"(,"host_mib":)"<<request.host;
                w.print();
                printPlans(result.plans,result.gpuShort,result.hostShort);
                return true;
            }
            cli::bindDevices(result.mask);
            return apply<Engine>(argc,argv,op,std::to_string(opts.port),Engine::name,request,result.plans,opts.candidate);
        }
        bool launch=op=="--config";
        if(op!="--describe-json" && op!="--inspect-json" && op!="--plan-json" && !launch) return false;
        if(op=="--describe-json") {
            std::cout << Engine::description << '\n';
            return true;
        }
        require(argc==(launch?6:3) && (!launch || string(argv[2])=="-"),"expected MODEL or --config - MODEL PORT MODEL_ID");
        string model=argv[launch?3:2];
        auto w=Engine::inspect(Path(model));
        if(!launch) {
            std::cout << R"({"schema":1,"engine":")" << Engine::name << '"';
            w.print();
            if(op=="--inspect-json") {std::cout << "}\n";return true;}
        }
        string line;
        require(bool(std::getline(std::cin,line)) && line.size()<=16384,"expected launch request on stdin");
        auto doc=parse(line);
        Request request(doc);
        require(request.sm==Engine::sm,"GPU architecture mismatch");
        Size gpu=0,host=0;
        auto plans=search<Engine>(request,w,gpu,host);
        if(!launch) {
            printPlans(plans,gpu,host);
            return true;
        }
        return apply<Engine>(argc,argv,model,argv[4],argv[5],request,plans,integer(doc,"candidate",0,2));
    }
};
}
