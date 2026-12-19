#include "protocol.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace fastq4::protocol {
using J=Json;
using Obj=J::object;
using Arr=J::array;
namespace {
std::string text(const J &v) {
    if (v.is_string()) return v.string_value();
    if (!v.is_array()) throw std::invalid_argument("expected text or a content array");
    std::string out;
    for (auto &part : v.array_items()) {
        if ((part["type"]!="text" && part["type"]!="input_text" && part["type"]!="output_text") ||
            !part["text"].is_string()) throw std::invalid_argument("unsupported content block");
        out += part["text"].string_value();
    }
    return out;
}
J message(const J &role, const J &content) { return Obj{{"role",role},{"content",content}}; }
void checkValue(const J &value, const J &schema, int depth=0) {
    if (depth>24) throw std::invalid_argument("tool schema nesting too deep");
    auto &type = schema["type"];
    if (!type.is_null() && !((type=="object" && value.is_object()) ||
        (type=="string" && value.is_string()) || (type=="array" && value.is_array()) ||
        (type=="number" && value.is_number()) || (type=="boolean" && value.is_bool()) ||
        (type=="null" && value.is_null()) || (type=="integer" && value.is_number() &&
        std::floor(value.number_value())==value.number_value())))
        throw std::invalid_argument("tool argument type mismatch");
    auto &choices = schema["enum"].array_items();
    if (schema["enum"].is_array() && std::find(choices.begin(),choices.end(),value)==choices.end())
        throw std::invalid_argument("tool argument outside enum");
    if (value.is_object()) {
        for (auto &key : schema["required"].array_items())
            if (!key.is_string() || !value.object_items().count(key.string_value()))
                throw std::invalid_argument("missing tool argument");
        for (auto &[k,v] : value.object_items()) {
            const J &child = schema["properties"][k];
            if (child.is_null() && schema["additionalProperties"]==false)
                throw std::invalid_argument("unexpected tool argument");
            checkValue(v, child, depth+1);
        }
    }
    if (value.is_array())
        for (const auto &v : value.array_items()) checkValue(v, schema["items"], depth+1);
}
}
J normalize(const J &body, Api api) {
    Obj b=body.object_items();
    Arr history;
    if (api==Api::Responses) {
        if (!body["previous_response_id"].is_null() || body["store"]==true || body["background"]==true ||
            !body["conversation"].is_null() || (!body["text"]["format"].is_null() && body["text"]["format"]["type"]!="text"))
            throw std::invalid_argument("only stateless text responses are supported");
        if (!body["max_output_tokens"].is_null()) b["max_tokens"]=body["max_output_tokens"];
        if (!body["reasoning"]["effort"].is_null()) b["reasoning_effort"]=body["reasoning"]["effort"];
        if (body["instructions"].is_string()) history.push_back(message("system",body["instructions"]));
        const auto &input=body["input"];
        if (input.is_string()) history.push_back(message("user",input));
        else if (!input.is_array() || input.array_items().empty()) throw std::invalid_argument("missing input");
        for (auto &item : input.array_items()) {
            if (item["type"]=="function_call") {
                history.emplace_back(Obj{{"role","assistant"},{"content",""},{"tool_calls",Arr{item}}});
            } else if (item["type"]=="function_call_output") {
                history.push_back(message("tool", text(item["output"])));
            } else if (item["type"]=="reasoning") {
                if (!item["encrypted_content"].is_null()) throw std::invalid_argument("encrypted content unavailable");
            } else if (item["role"].is_string()) {
                history.push_back(message(item["role"],text(item["content"])));
            } else throw std::invalid_argument("unsupported input item");
        }
        b["messages"]=history;
    } else if (api==Api::Messages) {
        if (!body["max_tokens"].is_number()) throw std::invalid_argument("max_tokens is required");
        if (!body["system"].is_null()) history.push_back(message("system",text(body["system"])));
        if (body["messages"].array_items().empty()) throw std::invalid_argument("missing messages");
        if (!body["stop_sequences"].is_null()) b["stop"]=body["stop_sequences"];
        if (body["thinking"]["type"]=="disabled") b["enable_thinking"]=false;
        if (body["thinking"]["type"]=="enabled") b["reasoning_effort"]="high";
        for (auto &item : body["messages"].array_items()) {
            auto &role=item["role"];
            if (role!="user" && role!="assistant") throw std::invalid_argument("invalid message role");
            if (item["content"].is_string()) { history.push_back(item); continue; }
            if (!item["content"].is_array()) throw std::invalid_argument("missing content");
            std::string plain, thought;
            Arr calls;
            for (auto &part : item["content"].array_items()) {
                if (part["type"]=="text" && part["text"].is_string()) plain+=part["text"].string_value();
                else if (part["type"]=="thinking" && role=="assistant") thought+=part["thinking"].string_value();
                else if (part["type"]=="tool_use" && role=="assistant")
                    calls.emplace_back(Obj{{"name",part["name"]},{"arguments",part["input"]}});
                else if (part["type"]=="tool_result" && role=="user")
                    history.push_back(message("tool",text(part["content"])));
                else throw std::invalid_argument("unsupported message block");
            }
            if (!plain.empty() || !calls.empty() || !thought.empty())
                history.emplace_back(Obj{{"role",role},{"content",plain},{"reasoning_content",thought},{"tool_calls",calls}});
        }
        b["messages"]=history;
    }
    if (!body["parallel_tool_calls"].is_null() && !body["parallel_tool_calls"].is_bool())
        throw std::invalid_argument("parallel_tool_calls must be boolean");
    auto choice=body["tool_choice"];
    std::string only;
    if (choice.is_object()) {
        if (choice["disable_parallel_tool_use"]==true) b["parallel_tool_calls"]=false;
        auto &kind=choice["type"];
        if (api==Api::Messages && (kind=="none" || kind=="auto" || kind=="any"))
            choice=kind=="any" ? J("required") : J(kind);
        else if (kind=="function" || (api==Api::Messages && kind=="tool")) {
            only=(choice["function"].is_object()?choice["function"]["name"]:choice["name"]).string_value();
            if (only.empty()) throw std::invalid_argument("missing named tool");
            choice="required";
        } else throw std::invalid_argument("unsupported tool_choice");
    }
    if (!choice.is_null() && choice!="auto" && choice!="required" && choice!="none")
        throw std::invalid_argument("unsupported tool_choice");
    if (!body["tools"].is_null() && !body["tools"].is_array()) throw std::invalid_argument("expected tools array");
    std::set<std::string> names;
    Arr tools;
    for (auto &t : body["tools"].array_items()) {
        auto &fn=t["function"].is_object()?t["function"]:t;
        auto name=fn["name"].string_value();
        if (name.empty() || name.find_first_of("<>\r\n")!=name.npos || !names.insert(name).second ||
            (!t["type"].is_null() && t["type"]!="function" && !(api==Api::Messages && t["type"]=="custom")))
            throw std::invalid_argument("expected unique function tools");
        if (!only.empty() && name!=only) continue;
        Obj function=fn.object_items();
        function.erase("type");
        if (api==Api::Messages) {
            function["parameters"]=fn["input_schema"];
            function.erase("input_schema");
        }
        if (function.count("parameters") && !function["parameters"].is_null() && !function["parameters"].is_object())
            throw std::invalid_argument("expected tool schema object");
        tools.emplace_back(Obj{{"type","function"},{"function",function}});
    }
    if (choice=="required") {
        if (tools.empty()) throw std::invalid_argument("required tool unavailable");
        auto msgs=b["messages"].array_items();
        std::string instruction=only.empty() ? "You must call an available tool." : "You must call the function "+only+".";
        if (b["parallel_tool_calls"]==false) instruction+=" Make exactly one call.";
        if (!msgs.empty() && (msgs[0]["role"]=="system" || msgs[0]["role"]=="developer"))
            msgs[0]=message("system",text(msgs[0]["content"])+"\n"+instruction);
        else msgs.insert(msgs.begin(),message("system",instruction));
        b["messages"]=msgs;
    }
    b["tools"]=tools;
    b["tool_choice"]=choice;
    return b;
}
J validateCall(const J &body, const J &call, size_t index) {
    if (body["tool_choice"]=="none") throw std::invalid_argument("tool calls disabled");
    if (index && body["parallel_tool_calls"]==false) throw std::invalid_argument("multiple tool calls disabled");
    const auto &fn=call["function"];
    for (auto &tool : body["tools"].array_items()) {
        auto &spec=tool["function"];
        if (spec["name"]!=fn["name"]) continue;
        std::string err;
        J input=J::parse(fn["arguments"].string_value(),err);
        if (!err.empty() || !input.is_object()) throw std::invalid_argument("invalid tool arguments");
        checkValue(input,spec["parameters"]);
        return call;
    }
    throw std::invalid_argument("undeclared tool");
}
}
