#include "cli.h"
#include "http.h"
#include "json11.hpp"
#include <atomic>
#include <cmath>
#include "protocol.h"
#include <cstdio>
#include <ctime>
#include <algorithm>
#include <thread>
#include <future>

namespace fastq4 {
namespace {
using J = json11::Json;
using Obj = J::object;
using Arr = J::array;
using http::Socket;
std::atomic<long long> requests{0};

J error(const std::string &message) {
    return Obj{{"error", Obj{{"type","invalid_request_error"},{"message",message}}}};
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
    s.limit = integer(body, "max_tokens", s.limit, 1, o.plan.context);
    s.limit = integer(body, "max_completion_tokens", s.limit, 1, o.plan.context);
    s.top_k = integer(body, "top_k", s.top_k, 0, 248320);
    if (!s.top_k) s.top_k = 248320;
    s.temperature = number(body, "temperature", s.temperature);
    if (!s.temperature) s.top_k = 1;
    s.top_p = number(body, "top_p", s.top_p);
    s.repetition = number(body, "repetition_penalty", s.repetition);
    if (!(s.temperature >= 0 && s.temperature <= 100 && s.top_p > 0 && s.top_p <= 1 && s.repetition > 0))
        throw std::invalid_argument("invalid sampling settings");
    if (number(body, "frequency_penalty", 0) || number(body, "presence_penalty", 0))
        throw std::invalid_argument("additive penalties unavailable, use repetition_penalty explicitly");
    integer(body,"n",1,1,1);
    return s;
}
bool completeUtf8(const std::string &s) {
    if (s.empty() || uint8_t(s.back()) < 128) return true;
    size_t start = s.size() - 1;
    while (start && (uint8_t(s[start]) & 0xc0) == 0x80) --start;
    uint8_t first = s[start];
    size_t bytes = first < 0xc0 ? 1 : first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    return s.size() - start >= bytes;
}
struct RequestGuard {
    Engine &engine;
    int handle;
    ~RequestGuard() { if (handle >= 0) engine.cancel(handle); }
};
void handle(const Socket &client, const Options &o, Engine &engine, const Tokenizer &tok) {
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
    const bool chat = req.action == "POST /v1/chat/completions";
    if (!chat && req.action != "POST /v1/completions") {
        client.reply("404 Not Found", error("unknown endpoint").dump());
        return;
    }
    std::string err;
    J body = J::parse(req.body, err);
    if (!err.empty() || !body.is_object()) throw std::invalid_argument("expected JSON object");
    auto sample = sampling(o, body);
    protocol::Stop stop(body["stop"]);
    const bool tools = chat && !body["tools"].array_items().empty() && body["tool_choice"] != "none";
    auto effort = o.effort;
    Images images;
    const auto tokens = prompt(tok, body, chat, effort, images, o.plan.patches);
    if (tokens.empty() || tokens.size() + sample.limit > size_t(o.plan.context))
        throw std::invalid_argument("empty prompt or context limit exceeded");
    bool stream = body["stream"].bool_value();
    bool reasoning = chat && effort != "off";
    std::string id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(++requests);
    long long created = std::time(nullptr);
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
    int h = engine.launch(tokens, sample, images);
    if (h < 0) { client.reply("503 Service Unavailable", error("busy").dump()); return; }
    RequestGuard guard{engine,h};
    if (stream) {
        if (!client.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                         "Connection: close\r\n\r\n") || (chat && !emit("role","assistant"))) return;
    }
    int stats[3]{}, count = 0;
    std::string answer, thought, pending, call;
    Arr calls;
    bool inTool = false;
    auto flush = [&] {
        if (pending.empty()) return true;
        if (!completeUtf8(pending)) pending = "\xef\xbf\xbd";
        if (stream) {
            if (!emit(reasoning ? "reasoning_content" : "content",pending)) return false;
        } else (reasoning ? thought : answer) += pending;
        pending.clear();
        return true;
    };
    for (;;) {
        int ids[64];
        int got = engine.fetch(h, ids, 64, stats);
        if (got < 0) {
            guard.handle = -1;
            if (got == -1) break;
            if (stream) client.send("data: " + error("generation failed").dump() + "\n\ndata: [DONE]\n\n");
            else client.reply("500 Internal Server Error", error("generation failed").dump());
            return;
        }
        for (int i = 0; i < got && !stop.found; ++i) {
            ++count;
            auto bytes = tok.decode(ids[i]);
            if (inTool) {
                if (bytes != "</tool_call>") { call += bytes; continue; }
                inTool = false;
                auto item = protocol::parseTool(call,"call_"+id+"_"+std::to_string(calls.size()));
                if (!item.is_null()) {
                    if (stream) {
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
            if (completeUtf8(pending) && !flush()) return;
        }
        if (stop.found) break;
    }
    stop.finish(pending);
    if (inTool) pending += "<tool_call>"+call;
    if (!flush()) return;
    const char *finish = !calls.empty() ? "tool_calls" : count >= sample.limit && !stop.found ? "length" : "stop";
    Obj choice{{"index",0},{"finish_reason",finish}};
    Obj usage{{"prompt_tokens",int(tokens.size())},{"completion_tokens",count},
              {"total_tokens",int(tokens.size()) + count},
              {"prompt_tokens_details",Obj{{"cached_tokens",std::max(stats[0],0)}}}};
    if (stream) {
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
    reportMemory();
}
}
void serve(const Options &o, Engine &engine, const Tokenizer &tok, const std::function<void()> &warm) {
    // Create all HTTP threads before the seal. No traffic reaches the engine
    // until CUDA prefill, decode, the scheduler and all memory pools are ready.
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
            try { handle(c, o, engine, tok); }
            catch (const std::exception &ex) { c.reply("400 Bad Request", error(ex.what()).dump()); }
        }
    };
    std::vector<std::thread> pool;
    Socket listener(-1);
    try {
        for (int i = 1; i < o.plan.batch; ++i) pool.emplace_back(worker);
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
}
