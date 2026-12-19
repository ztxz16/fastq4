#include "protocol.h"
#include <cassert>
#include <stdexcept>

using namespace fastq4::protocol;
using Obj=Json::object;
int main() {
    std::string output;
    Stop stop(Json::array{"</stop>", "终止"});
    stop.append("a</st",output);
    assert(output=="a" && !stop.found);
    stop.append("uff>终",output);
    assert(output=="a</stuff>" && !stop.found);
    stop.append("止 ignored", output);
    assert(stop.found);
    stop.finish(output);
    assert(output=="a</stuff>");
    Stop partial("abc");
    partial.append("ab",output);
    partial.finish(output);
    assert(output=="a</stuff>ab");
    auto fn = Obj{{"name","temperature"},{"arguments",R"({"location":"北京","days":2})"}};
    auto body = toolBody(Obj{{"function",fn}});
    auto parsed = parseTool("\n"+body, "id");
    assert(parsed["type"]=="function" && parsed["function"]["name"]=="temperature");
    std::string err;
    auto args=Json::parse(parsed["function"]["arguments"].string_value(),err);
    assert(err.empty() && args["location"]=="北京" && args["days"]==2);
    assert(parseTool("\n<function=unfinished>", "id").is_null());
    assert(schemas(Obj{{"tools",Json::array{fn}}}).size()==1);
    assert(schemas(Obj{{"tools",Json::array{fn}},{"tool_choice","none"}}).empty());
    auto json = [](const std::string &input) {
        std::string err;
        auto result = Json::parse(input, err);
        assert(err.empty());
        return result;
    };
    auto reject = [](auto run) {
        try { run(); assert(false); } catch (const std::invalid_argument &) {}
    };
    assert(completionLimit(262144, 131072, 131072) == 131072);
    assert(completionLimit(262144, 196608, 131072) == 65536);
    assert(completionLimit(262144, 196608, 128) == 128);
    assert(completionLimit(4096, 4095, 131072) == 1);
    reject([]{ completionLimit(4096, 0, 1); });
    for (int prompt : {4096, 4097}) {
        try { completionLimit(4096, prompt, 1); assert(false); }
        catch (const ContextLengthExceeded &e) {
            assert(std::string(e.what()).find(std::to_string(prompt)) != std::string::npos);
        }
    }
    reject([]{ completionLimit(4096, 1, 0); });
    std::string bytes = "A\xe4\xb8";
    assert(!prepareUtf8(bytes, false) && bytes == "A\xe4\xb8");
    bytes += "\xad";
    assert(prepareUtf8(bytes, false) && bytes == "A中");
    bytes = "A\xa7" "B\xf0\x9f";
    assert(!prepareUtf8(bytes, false));
    assert(prepareUtf8(bytes, true) && bytes == "A\ufffdB\ufffd");
    bytes = "\xa7";
    assert(prepareUtf8(bytes, false) && bytes == "\ufffd");
    auto response = normalize(json(R"({
        "instructions":"system", "input":"lookup", "max_output_tokens":17,
        "tools":[{"type":"function","name":"other"},{"type":"function","name":"lookup",
            "parameters":{"type":"object","properties":{"zip":{"type":"string"},
                "days":{"type":"integer","enum":[1,2]}},"required":["zip"],"additionalProperties":false}}],
        "tool_choice":{"type":"function","name":"lookup"},"parallel_tool_calls":false})"), Api::Responses);
    assert(response["messages"][1]["content"]=="lookup" && response["max_tokens"]==17);
    assert(response["tool_choice"]=="required" && schemas(response).size()==1);
    auto check = [&](const std::string &input, size_t i=0) {
        auto call = parseTool(toolBody(Obj{{"name","lookup"},{"arguments",input}}),"id",response);
        return validateCall(response,call,i);
    };
    auto zip = check(R"({"zip":"123","days":1})");
    assert(json(zip["function"]["arguments"].string_value())["zip"]=="123");
    reject([&]{ check("{}"); });
    reject([&]{ check(R"({"zip":"z","days":2.5})"); });
    reject([&]{ check(R"({"zip":"z","days":3})"); });
    reject([&]{ check(R"({"zip":"z","extra":false})"); });
    reject([&]{ check(R"({"zip":"z"})",1); });
    reject([&]{ validateCall(response, parsed, 0); });
    reject([&]{ normalize(Obj{{"store",true},{"input","a"}}, Api::Responses); });
    reject([&]{ normalize(Obj{{"tool_choice","required"}}, Api::Chat); });
    auto msg=normalize(json(R"({"max_tokens":32,"system":"bot","messages":[{"role":"user","content":"test"}],
        "tools":[{"name":"lookup","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"},
        "stop_sequences":["end"]})"), Api::Messages);
    assert(msg["tool_choice"]=="required" && msg["stop"][0]=="end");
    assert(msg["tools"][0]["function"]["parameters"]["type"]=="object");
    auto continuation=normalize(json(R"({"input":[{"type":"function_call","name":"lookup","arguments":"{}"},
        {"type":"function_call_output","output":"ok"}]})"), Api::Responses);
    assert(continuation["messages"][0]["role"]=="assistant" && continuation["messages"][1]["role"]=="tool");
    try { Stop invalid(""); assert(false); } catch (const std::invalid_argument &) {}
}
