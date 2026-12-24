#pragma once
// FastLLM Hub Engine API / Metrics v1. Vendored from FastLLM Hub spec/fastllm_hub_v1.h.
// HTTP-side only. No JSON DOM, heap buffers, GPU queries or per-token locks.
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string_view>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fhv1 {
using View = std::string_view;
using I = std::int64_t;
using Clock = std::chrono::steady_clock;

struct Profile {
    View engine, model;
    int context, batch;
    bool prefix, completions, responses, messages;
    View method;
};

// A negative internal sentinel is serialized as null, never as a zero sample.
struct Sample {
    I capacity = -1, active = -1, retained = -1;
    I proposed = -1, accepted = -1;
    I batchReplays = -1, prefillRows = -1, lastBatch = -1;
    I expertHits = -1, expertLookups = -1;
};

struct Timing {
    Clock::time_point start{}, first{}, last{};
    void token() {
        last = Clock::now();
        if (first == Clock::time_point{}) first = last;
    }
    static I us(Clock::duration d) {
        return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
    }
    I firstUs() const { return first == Clock::time_point{} ? -1 : us(first - start); }
    I decodeUs() const { return first == Clock::time_point{} ? -1 : us(last - first); }
};

struct Totals {
    I active = 0, ok = 0, failed = 0, rejected = 0;
    I input = 0, cached = 0, output = 0;
    I firstUs = -1, decodeUs = -1, lastOutput = -1;
};

class Meter {
    std::mutex lock;
    Totals counts;
public:
    // Construct after any fork and warmup.
#ifdef _WIN32
    const I pid = ::_getpid();
#else
    const I pid = ::getpid();
#endif
    const I born = Timing::us(std::chrono::system_clock::now().time_since_epoch());
    Totals read() {
        std::lock_guard<std::mutex> g(lock);
        return counts;
    }
    bool begin(int limit) {
        std::lock_guard<std::mutex> g(lock);
        if (counts.active >= limit) { ++counts.rejected; return false; }
        ++counts.active;
        return true;
    }
    void fail() {
        std::lock_guard<std::mutex> g(lock);
        --counts.active;
        ++counts.failed;
    }
    void finish(I input, I cached, I output, I firstUs, I decodeUs) {
        std::lock_guard<std::mutex> g(lock);
        --counts.active;
        ++counts.ok;
        counts.input += input;
        counts.cached += cached < 0 ? 0 : cached > input ? input : cached;
        counts.output += output;
        counts.firstUs = firstUs;
        counts.decodeUs = decodeUs;
        counts.lastOutput = output;
    }
};

struct Run {
    Meter &meter;
    bool pending;
    Timing timing;
    Run(Meter &m, int limit) : meter(m), pending(m.begin(limit)) { timing.start = Clock::now(); }
    Run(const Run &) = delete;
    Run &operator=(const Run &) = delete;
    ~Run() { if (pending) meter.fail(); }
    void finish(I in, I hit, I out) {
        meter.finish(in, hit, out, timing.firstUs(), timing.decodeUs());
        pending = false;
    }
};

class Json {
    char data[8192];
    size_t used = 0;
    bool overflow = false;
    void add(View s) {
        if (s.size() > sizeof(data) - used) { overflow = true; return; }
        if (!s.empty()) std::memcpy(data + used, s.data(), s.size());
        used += s.size();
    }
    void number(I n) {
        if (n < 0) { add("null"); return; }
        char tmp[24];
        add({tmp, size_t(std::to_chars(tmp, tmp + sizeof(tmp), n).ptr - tmp)});
    }
    void quote(View s) {
        add("\"");
        for (unsigned char c : s) {
            if (c < 32) {
                constexpr char hex[] = "0123456789abcdef";
                const char escape[] = {'\\','u','0','0',hex[c >> 4],hex[c & 15]};
                add({escape, sizeof(escape)});
            } else {
                if (c == '"' || c == '\\') add("\\");
                add({reinterpret_cast<const char *>(&c), 1});
            }
        }
        add("\"");
    }
public:
    View render(const Profile &p, Meter &m, bool capabilities, const Sample &s = {}) {
        used = 0;
        overflow = false;
        add("{\"schema\":1,\"engine\":"); quote(p.engine);
        add(",\"model\":"); quote(p.model);
        add(",\"instance\":\""); number(m.pid); add("-"); number(m.born); add("\"");
        if (capabilities) {
            add(",\"context\":"); number(p.context);
            add(",\"max_concurrent_requests\":"); number(p.batch);
            add(",\"prefix_cache\":"); add(p.prefix ? "true" : "false");
            add(",\"stream\":true,\"protocols\":[\"chat/completions\"");
            if (p.completions) add(",\"completions\"");
            if (p.responses) add(",\"responses\"");
            if (p.messages) add(",\"messages\"");
            add("],\"metrics\":\"/metrics\",\"metrics_schema\":1}");
        } else {
            const Totals t = m.read();
            add(",\"requests\":{\"started\":"); number(t.active + t.ok + t.failed);
            add(",\"active\":"); number(t.active);
            add(",\"succeeded\":"); number(t.ok);
            add(",\"failed\":"); number(t.failed);
            add(",\"rejected\":"); number(t.rejected);
            add(",\"queued\":null},\"tokens\":{\"input\":"); number(t.input);
            add(",\"cached\":"); number(t.cached);
            add(",\"output\":"); number(t.output);
            add("},\"kv\":{\"capacity_tokens\":"); number(s.capacity);
            add(",\"active_tokens\":"); number(s.active);
            add(",\"retained_tokens\":"); number(s.retained);
            add("},\"speculative\":{\"method\":"); quote(p.method);
            add(",\"proposed\":"); number(s.proposed);
            add(",\"accepted\":"); number(s.accepted);
            add("},\"graph\":{\"batch_replays\":"); number(s.batchReplays);
            add(",\"prefill_rows\":"); number(s.prefillRows);
            add("},\"batch\":{\"last_decode\":"); number(s.lastBatch);
            add("},\"expert_cache\":{\"hits\":"); number(s.expertHits);
            add(",\"lookups\":"); number(s.expertLookups);
            add("},\"last\":{\"first_us\":"); number(t.firstUs);
            add(",\"decode_us\":"); number(t.decodeUs);
            add(",\"output\":"); number(t.lastOutput); add("}}");
        }
        return overflow ? View{} : View(data, used);
    }
};
} // namespace fhv1
