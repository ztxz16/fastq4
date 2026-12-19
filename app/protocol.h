#pragma once
#include "json11.hpp"
#include <string_view>
#include <vector>

namespace fastq4::protocol {
using Json = json11::Json;
enum class Api { Chat, Responses, Messages };
Json normalize(const Json &, Api);
Json validateCall(const Json &, const Json &, size_t index);
std::vector<std::string> schemas(const Json &body);
std::string toolBody(const Json &call);
Json parseTool(std::string_view text, const std::string &id, const Json &body = {});
class Stop {
    std::vector<std::string> strings;
    std::string held;
public:
    bool found = false;
    std::string matched;
    explicit Stop(const Json &value);
    void append(std::string_view bytes, std::string &out);
    void finish(std::string &out);
};
}
