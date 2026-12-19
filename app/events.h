#pragma once
#include "protocol.h"
#include "http.h"

namespace fastq4::protocol {
// Stateless response writers. Tool arguments are emitted only after parsing
// their closing token and checking the declared schema.
class Writer {
    using J=Json;
    using Obj=J::object;
    using Arr=J::array;
    Api api;
    const http::Socket &client;
    std::string id,model;
    long long created;
    bool stream;
    int input,seq=0;
    Arr output;
    std::string active,buffer;
    bool anthropic() const { return api==Api::Messages; }
    int index() const { return int(output.size()); }
    std::string itemId() const { return "item_"+id+"_"+std::to_string(index()); }
    bool event(const std::string &type, Obj fields) {
        if (!stream) return true;
        fields["type"]=type;
        if (!anthropic()) fields["sequence_number"]=seq++;
        return client.send("event: "+type+"\ndata: "+J(fields).dump()+"\n\n");
    }
    Obj base(const std::string &status) const {
        if (anthropic()) return {{"id",id},{"type","message"},{"role","assistant"},{"model",model},
            {"content",output},{"stop_reason",nullptr},{"stop_sequence",nullptr},
            {"usage",Obj{{"input_tokens",input},{"output_tokens",0}}}};
        return {{"id",id},{"object","response"},{"created_at",created},{"model",model},
            {"status",status},{"error",nullptr},{"incomplete_details",nullptr},{"output",output},
            {"store",false},{"parallel_tool_calls",parallel}};
    }
    bool parallel;
    bool open(bool thought) {
        active=thought?"thinking":"text";
        if (anthropic()) return event("content_block_start",{{"index",index()},
            {"content_block",Obj{{"type",active},{active,""}}}});
        auto item=thought ? Obj{{"type","reasoning"},{"summary",Arr{}}} :
            Obj{{"type","message"},{"role","assistant"},{"content",Arr{}}};
        item["id"]=itemId();
        item["status"]="in_progress";
        if (!event("response.output_item.added",{{"output_index",index()},{"item",item}})) return false;
        return event(thought?"response.reasoning_summary_part.added":"response.content_part.added",
            {{"item_id",itemId()},{"output_index",index()},{thought?"summary_index":"content_index",0},
             {"part",thought?Obj{{"type","summary_text"},{"text",""}}:Obj{{"type","output_text"},{"text",""},{"annotations",Arr{}}}}});
    }
    bool closeBlock() {
        if (active.empty()) return true;
        bool thought=active=="thinking";
        Obj item;
        if (anthropic()) {
            item={{"type",active},{active,buffer}};
            if (!event("content_block_stop",{{"index",index()}})) return false;
        } else {
            Obj part{{"type",thought?"summary_text":"output_text"},{"text",buffer}};
            if (!thought) part["annotations"]=Arr{};
            item={{"id",itemId()},{"status","completed"},{"type",thought?"reasoning":"message"},
                {thought?"summary":"content",Arr{part}}};
            if (!thought) item["role"]="assistant";
            Obj meta{{"item_id",itemId()},{"output_index",index()},{thought?"summary_index":"content_index",0},{"text",buffer}};
            if (!event(thought?"response.reasoning_summary_text.done":"response.output_text.done",meta)) return false;
            meta.erase("text"); meta["part"]=part;
            if (!event(thought?"response.reasoning_summary_part.done":"response.content_part.done",meta) ||
                !event("response.output_item.done",{{"output_index",index()},{"item",item}})) return false;
        }
        output.emplace_back(item);
        buffer.clear();
        active.clear();
        return true;
    }
public:
    Writer(Api api, const http::Socket &client, std::string id, std::string model, long long created,
           bool stream,int input,bool parallel)
        : api(api),client(client),id(id),model(model),created(created),stream(stream),input(input),parallel(parallel) {}
    bool start() {
        if (anthropic()) return event("message_start",{{"message",base("")}});
        return event("response.created",{{"response",base("in_progress")}}) &&
            event("response.in_progress",{{"response",base("in_progress")}});
    }
    bool add(bool thought,const std::string &text) {
        if (!active.empty() && (active=="thinking")!=thought && !closeBlock()) return false;
        if (active.empty() && !open(thought)) return false;
        buffer+=text;
        if (anthropic()) return event("content_block_delta",{{"index",index()},
            {"delta",Obj{{"type",active+"_delta"},{active,text}}}});
        return event(thought?"response.reasoning_summary_text.delta":"response.output_text.delta",
            {{"item_id",itemId()},{"output_index",index()},{thought?"summary_index":"content_index",0},{"delta",text}});
    }
    bool tool(const J &call) {
        if (!closeBlock()) return false;
        const auto &fn=call["function"];
        auto args=fn["arguments"].string_value();
        Obj item;
        if (anthropic()) {
            item={{"type","tool_use"},{"id",call["id"]},{"name",fn["name"]},{"input",Obj{}}};
            if (!event("content_block_start",{{"index",index()},{"content_block",item}}) ||
                !event("content_block_delta",{{"index",index()},{"delta",Obj{{"type","input_json_delta"},{"partial_json",args}}}}) ||
                !event("content_block_stop",{{"index",index()}})) return false;
            std::string err;
            item["input"]=J::parse(args,err);
        } else {
            item={{"id",itemId()},{"call_id",call["id"]},{"type","function_call"},
                  {"name",fn["name"]},{"status","in_progress"},{"arguments",""}};
            if (!event("response.output_item.added",{{"output_index",index()},{"item",item}}) ||
                !event("response.function_call_arguments.delta",{{"item_id",itemId()},{"output_index",index()},{"delta",args}}) ||
                !event("response.function_call_arguments.done",{{"item_id",itemId()},{"output_index",index()},
                    {"name",fn["name"]},{"arguments",args}})) return false;
            item["status"]="completed"; item["arguments"]=args;
            if (!event("response.output_item.done",{{"output_index",index()},{"item",item}})) return false;
        }
        output.emplace_back(item);
        return true;
    }
    void error(const std::string &reason) {
        Obj e{{"type","api_error"},{"message",reason}};
        if (stream) {
            if (anthropic()) event("error",{{"error",e}});
            else event("error",{{"message",reason},{"code","generation_failed"},{"param",nullptr}});
        } else client.reply("502 Bad Gateway",J(Obj{{"type","error"},{"error",e}}).dump());
    }
    void finish(std::string reason,int count,int cached,const std::string &stop) {
        if (!closeBlock()) return;
        bool limit=reason=="length";
        auto result=base(limit?"incomplete":"completed");
        if (anthropic()) {
            result["stop_reason"]=reason=="tool_calls"?"tool_use":limit?"max_tokens":stop.empty()?"end_turn":"stop_sequence";
            if (!stop.empty()) result["stop_sequence"]=stop;
            result["usage"]=Obj{{"input_tokens",input-cached},{"cache_read_input_tokens",cached},{"output_tokens",count}};
            if (stream) {
                event("message_delta",{{"delta",Obj{{"stop_reason",result["stop_reason"]},{"stop_sequence",result["stop_sequence"]}}},
                    {"usage",result["usage"]}});
                event("message_stop",{});
                return;
            }
        } else {
            result["usage"]=Obj{{"input_tokens",input},{"input_tokens_details",Obj{{"cached_tokens",cached}}},
                {"output_tokens",count},{"total_tokens",input+count}};
            if (limit) result["incomplete_details"]=Obj{{"reason","max_output_tokens"}};
            if (stream) {
                event(limit?"response.incomplete":"response.completed",{{"response",result}});
                return;
            }
        }
        client.reply("200 OK",J(result).dump());
    }
};
}
