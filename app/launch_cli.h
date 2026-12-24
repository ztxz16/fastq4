// FastLLM Hub CLI v1. Include from launch_v1.h, after the request and policy search.
// Only the standalone CLI probes hardware. Hub --config uses its verified budget.
#pragma once
#include <cctype>
#include <cstdlib>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fhlaunch {
namespace cli {
inline string lower(string s) {
    for (auto &c : s) c=char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
inline bool oneOf(const string &s, std::initializer_list<const char *> values) {
    return std::find(values.begin(),values.end(),s)!=values.end();
}
// Preserve native invocations, including numeric --parallel and --context.
// Stop at the first native option so a prompt cannot be interpreted as a flag.
inline bool unified(int argc, char **argv) {
    if(argc<3 || argv[1][0]=='-') return false;
    for(int i=2;i<argc;i+=2) {
        string key=argv[i], value=i+1<argc ? lower(argv[i+1]) : "";
        if(oneOf(key,{"--hub","--dry-run","--candidate","--engine","--profile","--devices",
                      "--gpu-memory","--host-memory","--concurrency","--memory","--offload",
                      "--speculative","--draft-tokens","--threshold"})) return true;
        if(key=="--parallel") return oneOf(value,{"tp","pp","auto"});
        if(key=="--prefix-cache" && oneOf(value,{"auto","on","off"})) return true;
        if(oneOf(key,{"--context","--chunk","--resident"}) && !value.empty() &&
           (value=="auto" || value.back()=='k' || value.back()=='m')) return true;
        if(!oneOf(key,{"--port","--context","--chunk","--resident","--threads","--kv",
                       "--prefix-cache","--precision","--engram"})) return false;
    }
    return false;
}
inline Size quantity(const string &key, string raw) {
    if(raw=="auto") return 0;
    Size factor=1;
    const bool mem=key=="--gpu-memory" || key=="--host-memory";
    if(mem || oneOf(key,{"--context","--chunk","--resident"})) {
        auto strip=[&](const string &suffix) {
            if(raw.size()<suffix.size() || raw.compare(raw.size()-suffix.size(),suffix.size(),suffix)) return false;
            raw.resize(raw.size()-suffix.size());
            return true;
        };
        bool suffix=mem && (strip("ib") || strip("b"));
        if(strip(mem?"g":"m")) factor=mem?1024:1048576;
        else if(strip(mem?"m":"k")) factor=mem?1:1024;
        else require(!suffix,"invalid memory unit");
    }
    require(!raw.empty() && raw.size()<=10 && raw.find_first_not_of("0123456789")==string::npos,
            "invalid number for "+key);
    return std::stoll(raw)*factor;
}
struct Options {
    bool dry=false;
    int candidate=0, port=8000;
    Size gpu=0, host=0;
    string devices="auto", fields;
    bool dual=false;
    Options(int argc, char **argv, const string &name) {
        vector<string> seen;
        for(int i=2;i<argc;++i) {
            string key=argv[i];
            require(std::find(seen.begin(),seen.end(),key)==seen.end(),"duplicate flag "+key);
            seen.push_back(key);
            if(key=="--hub") continue;
            if(key=="--dry-run") {dry=true;continue;}
            require(++i<argc,"missing value for "+key);
            string raw=lower(argv[i]);
            if(key=="--devices") devices=raw;
            else if(key=="--engine") require(raw=="auto" || raw==name,"incompatible engine");
            else if(key=="--gpu-memory") gpu=quantity(key,raw);
            else if(key=="--host-memory") host=quantity(key,raw);
            else if(key=="--port" || key=="--candidate") {
                Size n=quantity(key,raw);
                require((key=="--port"?n>=1 && n<=65535:raw!="auto" && n<=2),"invalid "+key);
                if(key=="--port") port=int(n); else candidate=int(n);
            } else {
                bool numeric=oneOf(key,{"--context","--chunk","--concurrency","--threads","--resident","--draft-tokens"});
                require(numeric || oneOf(key,{"--profile","--parallel","--prefix-cache","--speculative","--threshold",
                        "--offload","--memory","--kv","--precision","--engram"}),"unknown unified option "+key);
                if(key=="--parallel") dual=raw!="auto";
                string field=key.substr(2);
                std::replace(field.begin(),field.end(),'-','_');
                require(!raw.empty() && raw.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.")==string::npos,
                        "invalid "+key);
                fields+=",\""+field+"\":"+(numeric ? std::to_string(quantity(key,raw)) : "\""+raw+"\"");
            }
        }
    }
};
inline Size availableHost() {
#ifdef _WIN32
    MEMORYSTATUSEX s{};
    s.dwLength=sizeof(s);
    if(GlobalMemoryStatusEx(&s)) return Size(s.ullAvailPhys>>20)-2048;
#else
    std::ifstream in("/proc/meminfo");
    string key,unit;
    Size kb=0;
    while(in>>key>>kb>>unit) if(key=="MemAvailable:") return kb/1024-2048;
#endif
    throw std::runtime_error("host memory information unavailable");
}
struct Device {
    int id, sm;
    Size available;
    string uuid;
};
inline vector<Device> select(const vector<Device> &all,const string &ids,bool mask) {
    vector<Device> out;
    size_t start=0;
    for(;;) {
        size_t end=ids.find(',',start);
        auto part=ids.substr(start,end-start);
        auto begin=part.find_first_not_of(" \t");
        require(begin!=string::npos,"empty GPU identifier");
        part=part.substr(begin,part.find_last_not_of(" \t")-begin+1);
        const Device *found=nullptr;
        for(const auto &g:all) {
            if(part==std::to_string(g.id) || (mask && part.find("GPU-")==0 && g.uuid.find(part)==0)) {
                require(!found,"ambiguous GPU identifier");
                found=&g;
            }
        }
        require(found,"GPU is not visible or incompatible");
        for(const auto &g:out) require(g.id!=found->id,"duplicate GPU");
        out.push_back(*found);
        if(end==string::npos) return out;
        start=end+1;
    }
}
inline vector<Device> devices(const Options &opts, int sm) {
    const char *cmd="nvidia-smi --query-gpu=index,uuid,memory.total,memory.free,compute_cap --format=csv,noheader,nounits";
#ifdef _WIN32
    auto openPipe=_popen;
    auto closePipe=_pclose;
#else
    auto openPipe=popen;
    auto closePipe=pclose;
#endif
    auto pipe=openPipe(cmd,"r");
    require(pipe,"cannot start nvidia-smi");
    vector<Device> all;
    char line[256],uuid[96];
    int id,major,minor,total,freeMiB;
    while(std::fgets(line,sizeof(line),pipe)) {
        if(std::sscanf(line,"%d, %95[0-9a-fA-FGPU-], %d, %d, %d.%d",&id,uuid,&total,&freeMiB,&major,&minor)==6)
            all.push_back({id,major*10+minor,std::min(total*9/10,freeMiB-1024),uuid});
    }
    require(!closePipe(pipe),"nvidia-smi failed");
    if(const char *mask=std::getenv("CUDA_VISIBLE_DEVICES")) all=select(all,mask,true);
    all.erase(std::remove_if(all.begin(),all.end(),[&](const Device &g){return g.sm!=sm;}),all.end());
    if(opts.devices=="auto") {
        std::stable_sort(all.begin(),all.end(),[](const Device &a,const Device &b){return a.available>b.available;});
        if(all.size()>2) all.resize(2);
    } else all=select(all,opts.devices,false);
    require(!all.empty() && all.size()<=2 && (!opts.dual || all.size()==2),"expected one or two compatible GPUs");
    return all;
}
struct Result {
    string input, mask, ids;
    vector<Plan> plans;
    Size gpuShort=0,hostShort=0;
};
template<class Engine> Result choose(const Options &opts,const Weights &w) {
    auto gpu=devices(opts,Engine::sm);
    auto host=availableHost();
    require(host>0 && opts.host<=host,"host budget exceeds available memory");
    Result best;
    size_t first=opts.devices=="auto" && !opts.dual ? 1 : gpu.size();
    Size limit=gpu[0].available;
    for(size_t n=first;n<=gpu.size();++n) {
        limit=std::min(limit,gpu[n-1].available);
        if((!best.input.empty()) && (limit<=0 || opts.gpu>limit)) break;
        require(limit>0 && opts.gpu<=limit,"GPU budget exceeds available memory");
        Result next;
        for(size_t i=0;i<n;++i) {
            if(i){next.ids+=',';next.mask+=',';}
            next.ids+=std::to_string(gpu[i].id);
            next.mask+=gpu[i].uuid;
        }
        next.input="{\"schema\":1,\"sm\":"+std::to_string(Engine::sm)+",\"cards\":"+std::to_string(n)
            +",\"gpu_mib\":"+std::to_string(opts.gpu?opts.gpu:limit)+",\"budget_locked\":"+(opts.gpu?"1":"0")
            +",\"host_mib\":"+std::to_string(opts.host?opts.host:host)+opts.fields+"}";
        Request request(parse(next.input));
        try { next.plans=search<Engine>(request,w,next.gpuShort,next.hostShort); }
        catch(const std::invalid_argument &) { if(best.input.empty()) throw; break; }
        bool full=!next.plans.empty() && !next.plans.front().hybrid;
        if(!best.plans.empty() && !full) break;
        best=std::move(next);
        if(full || request.memory=="strict" || request.resident) break;
    }
    return best;
}
inline void bindDevices(const string &mask) {
#ifdef _WIN32
    require(_putenv_s("CUDA_VISIBLE_DEVICES",mask.c_str())==0,"cannot set visible GPUs");
#else
    require(setenv("CUDA_VISIBLE_DEVICES",mask.c_str(),1)==0,"cannot set visible GPUs");
#endif
}
}
}
