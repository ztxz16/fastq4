#pragma once
#include "json11.hpp"
#include <string_view>
#include <vector>

namespace fastq4::protocol {
using Json = json11::Json;
std::vector<std::string> schemas(const Json &body);
std::string toolBody(const Json &call);
Json parseTool(std::string_view text, const std::string &id);
class Stop {
    std::vector<std::string> strings;
    std::string held;
public:
    bool found = false;
    explicit Stop(const Json &value);
    void append(std::string_view bytes, std::string &out);
    void finish(std::string &out);
};
}
