#include "protocol.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

// Use the same libunistring runtime as the tokenizer.
extern "C" {
const uint8_t *u8_check(const uint8_t *, size_t);
int u8_mbtoucr(uint32_t *, const uint8_t *, size_t);
int u8_mbtouc(uint32_t *, const uint8_t *, size_t);
}

namespace fastq4::protocol {
using Obj = Json::object;
int completionLimit(int context, size_t prompt, int requested) {
    if (!prompt) throw std::invalid_argument("empty prompt");
    if (context <= 0 || prompt >= size_t(context))
        throw ContextLengthExceeded("This model's maximum context length is " + std::to_string(context) +
            " tokens. The prompt contains " + std::to_string(prompt) +
            " tokens. Leave room for at least one output token.");
    if (requested <= 0) throw std::invalid_argument("invalid completion limit");
    return std::min(requested, context - int(prompt));
}
bool prepareUtf8(std::string &text, bool final) {
    const auto *begin = reinterpret_cast<const uint8_t *>(text.data());
    const auto *end = begin + text.size();
    const auto *invalid = u8_check(begin, text.size());
    if (!invalid) return true;
    std::string clean;
    while (invalid) {
        uint32_t code;
        if (!final && u8_mbtoucr(&code, invalid, end - invalid) == -2) return false;
        clean.append(reinterpret_cast<const char *>(begin), invalid - begin);
        clean += "\xef\xbf\xbd";
        begin = invalid + u8_mbtouc(&code, invalid, end - invalid);
        invalid = u8_check(begin, end - begin);
    }
    clean.append(reinterpret_cast<const char *>(begin), end - begin);
    text.swap(clean);
    return true;
}
namespace {
std::string name(std::string value) {
    if (value.empty() || value.find_first_of("<>\r\n") != value.npos)
        throw std::invalid_argument("invalid function or parameter name");
    return value;
}
std::string literal(const Json &v) {
    if (v.is_string()) return v.string_value();
    return v.dump();
}
}
std::vector<std::string> schemas(const Json &body) {
    auto &choice=body["tool_choice"];
    if (choice == "none") return {};
    if (!choice.is_null() && choice != "auto" && choice != "required")
        throw std::invalid_argument("invalid tool_choice");
    const auto &items = body["tools"];
    if (!items.is_null() && !items.is_array()) throw std::invalid_argument("expected tools array");
    std::vector<std::string> out;
    for (auto &item : items.array_items()) {
        auto &fn = item["function"].is_object() ? item["function"] : item;
        if (!item["type"].is_null() && item["type"] != "function")
            throw std::invalid_argument("only function tools are supported");
        name(fn["name"].string_value());
        out.emplace_back("{\"type\": \"function\", \"function\": "+fn.dump()+"}");
    }
    return out;
}
std::string toolBody(const Json &call) {
    auto &fn = call["function"].is_object() ? call["function"] : call;
    auto args = fn["arguments"];
    if (args.is_string()) {
        std::string error;
        args=Json::parse(args.string_value(),error);
        if (!error.empty()) throw std::invalid_argument("invalid JSON tool arguments");
    }
    if (!args.is_null() && !args.is_object()) throw std::invalid_argument("tool arguments must be an object");
    auto out="<function="+name(fn["name"].string_value())+">\n";
    for (auto &kv : args.object_items()) {
        out+="<parameter="+name(kv.first)+">\n"+literal(kv.second)+"\n</parameter>\n";
    }
    return out+"</function>\n";
}

// Consume the bytes between two *token* boundaries. Text resembling a tag
// in a normal response or in a reasoning block does not open a tool call.
Json parseTool(std::string_view text, const std::string &id, const Json &body) {
    auto eat = [&](std::string_view word) {
        if (text.substr(0,word.size())!=word) return false;
        text.remove_prefix(word.size());
        return true;
    };
    auto field = [&](std::string_view delimiter, std::string &result) {
        size_t i=text.find(delimiter);
        if (i==text.npos) return false;
        result.assign(text.substr(0,i));
        text.remove_prefix(i+delimiter.size());
        return true;
    };
    Obj args;
    std::string fn;
    eat("\n");
    if (!eat("<function=") || !field(">\n",fn) || fn.empty()) return {};
    Json properties;
    for (const auto &tool : body["tools"].array_items()) {
        if (tool["function"]["name"] == fn)
            properties = tool["function"]["parameters"]["properties"];
    }
    while (eat("<parameter=")) {
        std::string key, value, error;
        if (!field(">\n",key) || key.empty() || !field("\n</parameter>\n",value)) return {};
        Json parsed=Json::parse(value,error);
        // XML parameters have no quotes around string values. Preserve
        // numeric-looking strings and literals such as "true" as text.
        if (!error.empty() || (properties[key]["type"]=="string" && !parsed.is_string()))
            parsed = Json(value);
        if (!args.emplace(key,parsed).second) return {};
    }
    if (!eat("</function>") || (!text.empty() && text!="\n")) return {};
    return Obj{{"type","function"},{"id",id},{"function",Obj{{"name",fn},{"arguments",Json(args).dump()}}}};
}
Stop::Stop(const Json &value) {
    if (value.is_null()) return;
    if (value.is_string()) strings.push_back(value.string_value());
    else if (value.is_array()) {
        if (value.array_items().size()>4) throw std::invalid_argument("too many stop strings");
        for (auto &s : value.array_items()) strings.push_back(s.string_value());
    } else throw std::invalid_argument("expected stop string or array");
    for (auto &s : strings) if (s.empty() || s.size()>256)
        throw std::invalid_argument("stop strings must be 1 to 256 bytes");
}
void Stop::append(std::string_view bytes, std::string &out) {
    if (found) return;
    if (strings.empty()) { out+=bytes; return; }
    held += bytes;
    size_t end=held.npos, keep=0;
    for (auto &s : strings) {
        auto where=held.find(s);
        if (where<end) { end=where; matched=s; }
        for (size_t n=std::min(s.size()-1,held.size()); n>keep; --n) {
            if (held.compare(held.size()-n,n,s,0,n)==0) { keep=n; break; }
        }
    }
    found=end!=held.npos;
    out.append(held,0,found ? end : held.size()-keep);
    if (found) held.clear();
    else held.erase(0,held.size()-keep);
}
void Stop::finish(std::string &out) { out+=held; held.clear(); }
}
