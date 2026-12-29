#include "cli.h"
#include "http.h"
#include "json11.hpp"
#include <atomic>
#include <cmath>
#include <climits>
#include "protocol.h"
#include "events.h"
#include <cstdio>
#include <ctime>
#include <algorithm>
#include <thread>
#include <future>
#include <mutex>
#include <condition_variable>
#include <sys/prctl.h>
#include <sys/wait.h>

#include <fastllm_runtime/hub/fastllm_hub_v1.h>
#include <cstring>

namespace fastq4 {
namespace {
using J = json11::Json;
using Obj = J::object;
using Arr = J::array;
using http::Socket;
std::atomic<long long> requests{0};

J error(const std::string &message, const char *code = nullptr) {
    Obj detail{{"type","invalid_request_error"},{"message",message}};
    if (code) detail["code"] = code;
    return Obj{{"error", std::move(detail)}};
}
int integer(const J &j, const char *key, int fallback, int lo, int hi) {
    auto &v = j[key];
    if (v.is_null()) return fallback;
    if (!v.is_number() || !(v.number_value() >= lo && v.number_value() <= hi) ||
        std::floor(v.number_value()) != v.number_value())
        throw std::invalid_argument(std::string("invalid ") + key);
    return v.int_value();
}
float number(const J &j, const char *key, float fallback) {
    auto &v = j[key];
    if (v.is_null()) return fallback;
    if (!v.is_number() || !std::isfinite(float(v.number_value())))
        throw std::invalid_argument(std::string("invalid ") + key);
    return float(v.number_value());
}
std::string content(const J &v, Message &msg, Images &images, int maxPatches) {
    if (v.is_null()) return {};
    if (v.is_string()) return v.string_value();
    if (!v.is_array()) throw std::invalid_argument("invalid message content");
    std::string result;
    for (auto &part : v.array_items()) {
        if (part.is_string()) result += part.string_value();
        else if (part["type"].string_value() == "text" && part["text"].is_string())
            result += part["text"].string_value();
        else if (part["type"].string_value() == "image_url" && msg.role == "user") {
            const auto &uri = part["image_url"]["url"].string_value();
            if (images.size() >= 8) throw std::invalid_argument("too many images");
            images.emplace_back(inlineImage(uri, maxPatches));
            msg.pictures.push_back({result.size(),images.back().patches()/4});
        } else if (part["type"].string_value()=="video" && msg.role=="user") {
            const auto &frames = part["video"]["frames"].array_items();
            if (maxPatches < 256 || images.size() >= 8 || frames.empty() || frames.size()>768)
                throw std::invalid_argument("video requires --image-patches and 1 to 768 frames");
            Images decoded;
            size_t bytes=0;
            for (const auto &frame : frames) {
                decoded.emplace_back(inlineImage(frame.string_value(),65536));
                bytes += decoded.back().rgb.size();
                if (bytes > maxRgbBytes) throw std::invalid_argument("video frames exceed 48 MiB");
            }
            auto fps=number(part["video"],"fps",24);
            images.emplace_back(videoFrames(decoded,fps,maxPatches));
            const auto &video=images.back();
            msg.pictures.push_back({result.size(),video.gridW*video.gridH/4,video.times});
        } else throw std::invalid_argument("unsupported content part");
        if (!fitsMediaBudget(images)) throw std::invalid_argument("visual input exceeds 48 MiB");
    }
    return result;
}
std::vector<int> prompt(const Tokenizer &tok, const J &body, bool chat, std::string &effort, Images &images, int maxPatches) {
    if (!chat) {
        const auto &p = body["prompt"];
        if (p.is_string()) return tok.encode(p.string_value());
        if (!p.is_array()) throw std::invalid_argument("expected prompt or token IDs");
        std::vector<int> ids;
        for (auto &v : p.array_items()) {
            if (!v.is_number() || !(v.number_value() >= 0 && v.number_value() < 1000000) ||
                v.number_value() != v.int_value() || !tok.valid(v.int_value()))
                throw std::invalid_argument("invalid token");
            ids.push_back(v.int_value());
        }
        return ids;
    }
    auto schemas = protocol::schemas(body);
    const auto &kwargs = body["chat_template_kwargs"];
    for (const auto *v : {&kwargs["thinking_effort"], &kwargs["reasoning_effort"], &body["reasoning_effort"]})
        if (v->is_string()) effort = v->string_value();
    if (effort == "none") effort = "off";
    auto &flag = body["chat_template_kwargs"]["enable_thinking"];
    if ((flag.is_bool() && !flag.bool_value()) ||
        (body["enable_thinking"].is_bool() && !body["enable_thinking"].bool_value())) effort = "off";
    std::vector<Message> history;
    for (auto &m : body["messages"].array_items()) {

        auto role = m["role"].string_value();
        Message msg{role == "developer" ? "system" : role, "", m["reasoning_content"].string_value()};
        msg.text = content(m["content"], msg, images, maxPatches);
        for (const auto &call : m["tool_calls"].array_items())
            msg.calls.push_back(protocol::toolBody(call));
        history.emplace_back(std::move(msg));
    }
    if (history.empty()) throw std::invalid_argument("expected messages");
    return tok.chat(history, effort, schemas);
}
Sample sampling(const Options &o, const J &body) {
    auto s = o.sample;
    s.limit = integer(body, "max_tokens", s.limit, 1, INT_MAX);
    s.limit = integer(body, "max_completion_tokens", s.limit, 1, INT_MAX);
    s.top_k = integer(body, "top_k", s.top_k, 0, 248320);
    if (!s.top_k) s.top_k = 248320;
    s.temperature = number(body, "temperature", s.temperature);
    if (!s.temperature) s.top_k = 1;
    s.top_p = number(body, "top_p", s.top_p);
    s.repetition = number(body, "repetition_penalty", s.repetition);
    if (!(s.temperature >= 0 && s.temperature <= 100 && s.top_p > 0 && s.top_p <= 1 && s.repetition > 0))
        throw std::invalid_argument("invalid sampling settings");
    for (const char *key : {"frequency_penalty", "presence_penalty"}) {
        const auto &v = body[key];
        if (!v.is_null() && (!v.is_number() || v.number_value() != 0))
            throw std::invalid_argument(std::string("unsupported additive ") + key);
    }
    integer(body,"n",1,1,1);
    return s;
}
struct Remote;
void report(Engine &);
void report(Remote &);
template<class Backend>
struct RequestGuard {
    Backend &engine;
    int handle;
    ~RequestGuard() { if (handle >= 0) engine.cancel(handle); }
};
template<class Backend>
void handle(const Socket &client, const Options &o, Backend &engine, const Tokenizer &tok, fhv1::Meter &meter) {
    http::Request req(client);
    if (req.action == "GET /health") {
        client.reply("200 OK", R"({"status":"ok"})");
        return;
    }
    if (req.action == "GET /v1/models") {
        client.reply("200 OK", J(Obj{{"object","list"},{"data",Arr{Obj{
            {"id",o.modelName},{"object","model"},{"owned_by","local"}}}}}).dump());
        return;
    }
    const bool caps = req.action == "GET /v1/capabilities";
    if (caps || req.action == "GET /metrics") {
        const auto &p = o.plan;
        fhv1::Profile profile{"fastq4", o.modelName, p.context, p.batch, p.prefix, true, true, true,
                               !p.draft.empty() ? "dflash2" : p.mtp ? "mtp" : "none", p.patches > 0};
        fhv1::Json json;
        auto body = json.render(profile, meter, caps, caps ? fhv1::Sample{} : engine.metrics());
        if (body.empty()) client.reply("500 Internal Server Error", "{}");
        else client.reply("200 OK", std::string(body));
        return;
    }
    using protocol::Api;
    const auto api = req.action == "POST /v1/responses" ? Api::Responses :
        req.action == "POST /v1/messages" ? Api::Messages : Api::Chat;
    const bool adapted = api != Api::Chat;
    const bool chat = adapted || req.action == "POST /v1/chat/completions";
    if (!chat && req.action != "POST /v1/completions") {
        client.reply("404 Not Found", error("unknown endpoint").dump());
        return;
    }
    std::string err;
    J body = J::parse(req.body, err);
    if (!err.empty() || !body.is_object()) throw std::invalid_argument("expected JSON object");
    if (chat) body = protocol::normalize(body, api);
    if (!body["stream"].is_null() && !body["stream"].is_bool()) throw std::invalid_argument("stream must be boolean");
    auto sample = sampling(o, body);
    protocol::Stop stop(body["stop"]);
    const bool tools = chat && !body["tools"].array_items().empty() && body["tool_choice"] != "none";
    auto effort = o.effort;
    Images images;
    const auto tokens = prompt(tok, body, chat, effort, images, o.plan.patches);
    sample.limit = protocol::completionLimit(o.plan.context, tokens.size(), sample.limit);
    bool stream = body["stream"].bool_value();
    bool reasoning = chat && effort != "off";
    std::string id = (api == Api::Responses ? "resp_" : api == Api::Messages ? "msg_" :
        chat ? "chatcmpl-" : "cmpl-") + std::to_string(++requests);
    long long created = std::time(nullptr);
    protocol::Writer writer(api,client,id,o.modelName,created,stream,int(tokens.size()),body["parallel_tool_calls"]!=false);
    auto response = [&](const Arr &choices) {
        return Obj{{"id",id},{"created",created},{"model",o.modelName},
                   {"object",chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion"},
                   {"choices",choices}};
    };
    auto event = [&](const Obj &chunk) {
        return client.send("data: " + J(chunk).dump() + "\n\n");
    };
    auto emit = [&](const std::string &key, const std::string &value) {
        Obj choice{{"index",0},{"finish_reason",nullptr}};
        if (chat) choice["delta"] = Obj{{key,value}};
        else choice["text"] = value;
        return event(response(Arr{choice}));
    };
    auto generationError = [&](const std::string &reason) {
        if (adapted) writer.error(reason);
        else if (stream) client.send("data: " + error(reason).dump() + "\n\ndata: [DONE]\n\n");
        else client.reply("502 Bad Gateway", error(reason).dump());
    };
    fhv1::Run run(meter, o.plan.batch);
    if (!run.pending) { client.reply("503 Service Unavailable", error("busy").dump()); return; }
    int h = engine.launch(tokens, sample, images);
    if (h < 0) { client.reply("503 Service Unavailable", error("busy").dump()); return; }
    RequestGuard<Backend> guard{engine,h};
    if (stream) {
        if (!client.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                         "Connection: close\r\n\r\n") || (adapted ? !writer.start() : chat && !emit("role","assistant"))) return;
    }
    int stats[3]{}, count = 0;
    std::string answer, thought, pending, call;
    Arr calls;
    bool inTool = false;
    auto flush = [&](bool final = true) {
        if (pending.empty() || !protocol::prepareUtf8(pending, final)) return true;
        if (adapted) {
            if (!writer.add(reasoning,pending)) return false;
        } else if (stream) {
            if (!emit(reasoning ? "reasoning_content" : "content",pending)) return false;
        } else (reasoning ? thought : answer) += pending;
        pending.clear();
        return true;
    };
    for (;;) {
        int ids[64];
        int got = engine.fetch(h, ids, 64, stats);
        if (got > 0) run.timing.token();
        if (got < 0) {
            guard.handle = -1;
            if (got == -1) break;
            generationError("generation failed");
            return;
        }
        for (int i = 0; i < got && !stop.found; ++i) {
            ++count;
            auto bytes = tok.decode(ids[i]);
            if (inTool) {
                if (bytes != "</tool_call>") { call += bytes; continue; }
                inTool = false;
                protocol::prepareUtf8(call, true);
                auto item = protocol::parseTool(call,"call_"+id+"_"+std::to_string(calls.size()),body);
                if (!item.is_null()) {
                    try { protocol::validateCall(body,item,calls.size()); }
                    catch (const std::invalid_argument &ex) { generationError(ex.what()); return; }
                    if (adapted) {
                        if (!writer.tool(item)) return;
                    } else if (stream) {
                        auto part = item.object_items();
                        part["index"] = int(calls.size());
                        Obj delta{{"tool_calls",Arr{part}}};
                        if (!event(response(Arr{Obj{{"delta",delta},{"finish_reason",J()},{"index",0}}}))) return;
                    }
                    calls.push_back(std::move(item));
                } else {
                    pending += "<tool_call>"+call+"</tool_call>";
                    if (!flush()) return;
                }
                call.clear();
                continue;
            }
            if (tools && !reasoning && bytes == "<tool_call>") {
                stop.finish(pending);
                if (!flush()) return;
                inTool = true;
                continue;
            }
            if (reasoning && bytes == "</think>") {
                stop.finish(pending);
                if (!flush()) return;
                reasoning = false;
                continue;
            }
            stop.append(bytes, pending);
            if (!flush(false)) return;
        }
        if (stop.found) break;
    }
    stop.finish(pending);
    if (inTool) pending += "<tool_call>"+call;
    if (!flush()) return;
    if (body["tool_choice"]=="required" && calls.empty()) {
        generationError("model did not produce the required tool call");
        return;
    }
    run.finish(tokens.size(), stats[0], count);
    const char *finish = !calls.empty() ? "tool_calls" : count >= sample.limit && !stop.found ? "length" : "stop";
    Obj choice{{"index",0},{"finish_reason",finish}};
    Obj usage{{"prompt_tokens",int(tokens.size())},{"completion_tokens",count},
              {"total_tokens",int(tokens.size()) + count},
              {"prompt_tokens_details",Obj{{"cached_tokens",std::max(stats[0],0)}}}};
    if (adapted) {
        writer.finish(finish,count,std::clamp(stats[0],0,int(tokens.size())),stop.matched);
    } else if (stream) {
        if (chat) choice["delta"] = Obj{};
        else choice["text"] = "";
        if (!event(response(Arr{choice}))) return;
        if (body["stream_options"]["include_usage"].bool_value()) {
            auto result = response({});
            result["usage"] = usage;
            if (!event(result)) return;
        }
        client.send("data: [DONE]\n\n");
    } else {
        if (chat) {
            Obj message{{"role","assistant"},{"content",answer}};
            if (!thought.empty()) message["reasoning_content"] = thought;
            if (!calls.empty()) message["tool_calls"] = calls;
            choice["message"] = message;
        } else choice["text"] = answer;
        auto result = response(Arr{choice});
        result["usage"] = usage;
        client.reply("200 OK", J(result).dump());
    }
    report(engine);
}
}
template<class Backend>
void listenForRequests(const Options &o, Backend &engine, const Tokenizer &tok, const std::function<void()> &warm) {
    // Create all HTTP threads before the seal. No traffic reaches the engine
    // until CUDA prefill, decode, the scheduler and all memory pools are ready.
    fhv1::Meter meter;
    std::promise<int> ready;
    auto start = ready.get_future().share();
    auto worker = [&, start] {
        int fd = start.get();
        if (fd < 0) return;
        for (;;) {
            Socket c(accept4(fd, nullptr, nullptr, SOCK_CLOEXEC));
            if (c.fd < 0) {
                if (errno == EINTR) continue;
                std::perror("accept");
                return;
            }
            try { handle(c, o, engine, tok, meter); }
            catch (const protocol::ContextLengthExceeded &ex) {
                c.reply("400 Bad Request", error(ex.what(), "context_length_exceeded").dump());
            }
            catch (const std::exception &ex) { c.reply("400 Bad Request", error(ex.what()).dump()); }
        }
    };
    std::vector<std::thread> pool;
    Socket listener(-1);
    try {
        // Leave room for health and metrics when all model slots are busy.
        for (int i = 0; i < o.plan.batch; ++i) pool.emplace_back(worker);
        warm();
        listener.fd = http::listen(o.bind, o.port);
    } catch (...) {
        ready.set_value(-1);
        for (auto &thread : pool) thread.join();
        throw;
    }
    ready.set_value(listener.fd);
    std::fprintf(stderr, "fastq4 serving http://%s:%d/v1 batch=%d\n", o.bind.c_str(), o.port, o.plan.batch);
    worker();
    for (auto &thread : pool) thread.join();
}
// Local, same-binary wire protocol. All storage reachable from the inference
// loop is allocated before Engine::warm seals the process. The HTTP parser,
// tokenizer and network threads live in a separate, unsealed process.
namespace {
enum class Op { Launch, Fetch, Cancel, Report, Metrics };
struct Command {
    Op op;
    int arg;
    Sample sample{};
};
struct Result {
    int rc = 0, stats[3]{}, ids[64]{};
};
static bool transfer(int fd, void *buffer, size_t bytes, bool send) {
    auto *p = static_cast<char *>(buffer);
    while (bytes) {
        auto n = send ? ::send(fd, p, bytes, MSG_NOSIGNAL) : ::recv(fd, p, bytes, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        bytes -= size_t(n);
        p += n;
    }
    return true;
}
struct Remote {
    int fd;
    // The socket carries one command and reply at a time. Queue waiters in
    // arrival order so a fast reader cannot repeatedly reacquire the socket
    // while other HTTP workers are trying to launch or drain their slots.
    struct Waiter {
        std::condition_variable ready;
        Waiter *next = nullptr;
    };
    std::mutex lock;
    Waiter *head = nullptr, *tail = nullptr;
    explicit Remote(int fd) : fd(fd) {}
    Result call(Command cmd, const std::vector<int> *tokens = nullptr) {
        Waiter self;
        std::unique_lock<std::mutex> guard(lock);
        if (tail) tail->next = &self;
        else head = &self;
        tail = &self;
        self.ready.wait(guard, [&] { return head == &self; });
        guard.unlock();
        Result r;
        if (!transfer(fd, &cmd, sizeof(cmd), true) ||
            (tokens && !transfer(fd, const_cast<int *>(tokens->data()), tokens->size()*sizeof(int), true)) ||
            !transfer(fd, &r, sizeof(r), false)) _exit(1);
        guard.lock();
        head = self.next;
        if (head) head->ready.notify_one();
        else tail = nullptr;
        return r;
    }
    int launch(const std::vector<int> &tokens, const Sample &sample, const Images &images) {
        if (!images.empty()) throw std::invalid_argument("strict service accepts text only");
        return call({Op::Launch, int(tokens.size()), sample}, &tokens).rc;
    }
    int fetch(int h, int *out, int capacity, int *stats) {
        auto r = call({Op::Fetch, h});
        if (r.rc > capacity) _exit(1);
        if (r.rc > 0) std::copy_n(r.ids, r.rc, out);
        std::copy_n(r.stats, 3, stats);
        return r.rc;
    }
    fhv1::Sample metrics() {
        const auto r = call({Op::Metrics, 0});
        fhv1::Sample s;
        static_assert(sizeof(s) <= sizeof(r.ids));
        std::memcpy(static_cast<void *>(&s), r.ids, sizeof(s));
        return s;
    }
    void cancel(int h) { call({Op::Cancel, h}); }
};
void report(Engine &) { reportMemory(); }
void report(Remote &r) { r.call({Op::Report, 0}); }
}

void serve(const Options &o, Engine &engine, const Tokenizer &tok, const std::function<void()> &warm) {
    listenForRequests(o, engine, tok, warm);
}

int strictService(const Options &o) {
    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets))
        throw std::runtime_error("cannot set up inference channel");
    const pid_t parent = getpid();
    auto pid = fork();
    if (pid < 0) throw std::runtime_error("cannot start HTTP process");
    if (!pid) {
        close(sockets[0]);
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) || getppid() != parent) _exit(1);
        Remote remote(sockets[1]);
        Tokenizer tokenizer(o.plan.tokenizer);
        listenForRequests(o, remote, tokenizer, [&] {
            char ready;
            if (!transfer(remote.fd, &ready, 1, false) || ready != 1) _exit(1);
        });
        _exit(0);
    }
    close(sockets[1]);
    Socket channel(sockets[0]);
    Plan plan = o.plan;
    auto *engine = new Engine(plan, true);
    std::vector<int> input(plan.context);
    engine->warm();
    std::fprintf(stderr, "fastq4 strict inference pid=%d HTTP frontend pid=%d (unsealed)\n", int(parent), int(pid));
    char ready = 1;
    if (!transfer(channel.fd, &ready, 1, true)) return 1;
    Command cmd;
    while (transfer(channel.fd, &cmd, sizeof(cmd), false)) {
        Result result;
        switch (cmd.op) {
        case Op::Launch:
            if (cmd.arg < 1 || cmd.arg > plan.context) _exit(1);
            input.resize(cmd.arg);
            if (!transfer(channel.fd, input.data(), input.size() * sizeof(int), false)) _exit(1);
            result.rc = engine->launch(input, cmd.sample);
            break;
        case Op::Fetch:
            result.rc = engine->fetch(cmd.arg, result.ids, 64, result.stats);
            break;
        case Op::Cancel: engine->cancel(cmd.arg); break;
        case Op::Metrics: {
            // Reuse the fixed response payload. Token fetches stay the same size.
            const auto snapshot = engine->metrics();
            std::memcpy(result.ids, &snapshot, sizeof(snapshot));
            break;
        }
        case Op::Report: reportMemory(); break;
        default: _exit(1);
        }
        if (!transfer(channel.fd, &result, sizeof(result), true)) break;
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) if (errno != EINTR) return 1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

}
