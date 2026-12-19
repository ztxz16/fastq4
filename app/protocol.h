#pragma once
#include "json11.hpp"
#include <stdexcept>
#include <string_view>
#include <vector>

namespace fastq4::protocol {
using Json = json11::Json;
enum class Api { Chat, Responses, Messages };
struct ContextLengthExceeded : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
int completionLimit(int context, size_t prompt, int requested);
// Retain an incomplete trailing character until the next token or final flush.
bool prepareUtf8(std::string &text, bool final);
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
