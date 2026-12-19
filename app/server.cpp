#include "cli.h"
#include "http.h"
#include "json11.hpp"
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <thread>

namespace q4 {
namespace {
using J = json11::Json;
using Obj = J::object;
using Arr = J::array;
using http::Socket;
std::atomic<long long> requests{0};
const char *modelId = "qwen4";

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
std::string content(const J &v) {
    if (v.is_null()) return {};
    if (v.is_string()) return v.string_value();
    if (!v.is_array()) throw std::invalid_argument("invalid message content");
    std::string result;
    for (auto &part : v.array_items()) {
        if (part.is_string()) result += part.string_value();
        else if (part["type"].string_value() == "text" && part["text"].is_string())
            result += part["text"].string_value();
        else throw std::invalid_argument("this endpoint requires text content");
    }
    return result;
}
std::vector<int> prompt(const Tokenizer &tok, const J &body, bool chat, std::string &effort) {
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
    if (!body["tools"].array_items().empty()) throw std::invalid_argument("tool schemas unavailable");
    if (body["reasoning_effort"].is_string()) effort = body["reasoning_effort"].string_value();
    auto &flag = body["chat_template_kwargs"]["enable_thinking"];
    if ((flag.is_bool() && !flag.bool_value()) ||
        (body["enable_thinking"].is_bool() && !body["enable_thinking"].bool_value())) effort = "off";
    std::vector<Message> history;
    for (auto &m : body["messages"].array_items()) {
        if (!m["tool_calls"].array_items().empty()) throw std::invalid_argument("unsupported tool history");
        auto role = m["role"].string_value();
        history.push_back({role == "developer" ? "system" : role, content(m["content"]),
                           m["reasoning_content"].string_value()});
    }
    if (history.empty()) throw std::invalid_argument("expected messages");
    return tok.chat(history, effort);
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
    if (!body["stop"].is_null() || integer(body,"n",1,1,1) != 1)
        throw std::invalid_argument("custom stop unsupported");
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
            {"id",modelId},{"object","model"},{"owned_by","local"}}}}}).dump());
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
    auto effort = o.effort;
    const auto tokens = prompt(tok, body, chat, effort);
    if (tokens.empty() || tokens.size() + sample.limit > size_t(o.plan.context))
        throw std::invalid_argument("empty prompt or context limit exceeded");
    bool stream = body["stream"].bool_value();
    bool reasoning = chat && effort != "off";
    std::string id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(++requests);
    long long created = std::time(nullptr);
    auto response = [&](const Arr &choices) {
        return Obj{{"id",id},{"created",created},{"model",modelId},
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
    int h = engine.launch(tokens, sample);
    if (h < 0) { client.reply("503 Service Unavailable", error("busy").dump()); return; }
    RequestGuard guard{engine,h};
    if (stream) {
        if (!client.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                         "Connection: close\r\n\r\n") || (chat && !emit("role","assistant"))) return;
    }
    int stats[3]{}, count = 0;
    std::string answer, thought, pending;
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
        count += got;
        for (int i = 0; i < got; ++i) {
            auto bytes = tok.decode(ids[i]);
            if (reasoning && bytes == "</think>") {
                if (!flush()) return;
                reasoning = false;
                continue;
            }
            pending += bytes;
            if (completeUtf8(pending) && !flush()) return;
        }
    }
    if (!flush()) return;
    Obj choice{{"index",0},{"finish_reason",count >= sample.limit ? "length" : "stop"}};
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
            choice["message"] = message;
        } else choice["text"] = answer;
        auto result = response(Arr{choice});
        result["usage"] = usage;
        client.reply("200 OK", J(result).dump());
    }
    reportMemory();
}
}
void serve(const Options &o, Engine &engine, const Tokenizer &tok) {
    Socket listener(http::listen(o.bind, o.port));
    auto worker = [&] {
        for (;;) {
            Socket c(accept4(listener.fd, nullptr, nullptr, SOCK_CLOEXEC));
            if (c.fd < 0) {
                if (errno == EINTR) continue;
                std::perror("accept");
                return;
            }
            try { handle(c, o, engine, tok); }
            catch (const std::exception &ex) { c.reply("400 Bad Request", error(ex.what()).dump()); }
        }
    };
    std::fprintf(stderr, "q4 serving http://%s:%d/v1 batch=%d\n", o.bind.c_str(), o.port, o.plan.batch);
    std::vector<std::thread> pool;
    for (int i = 1; i < o.plan.batch; ++i) pool.emplace_back(worker);
    worker();
    for (auto &thread : pool) thread.join();
}
}
