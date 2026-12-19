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
    try { Stop invalid(""); assert(false); } catch (const std::invalid_argument &) {}
}
