#pragma once
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace fastq4 {
struct Message {
    std::string role, text, reasoning;
    struct Picture { size_t offset; int tokens; std::vector<double> times{}; };
    std::vector<Picture> pictures{};
    std::vector<std::string> calls{};
};
class Tokenizer {
    struct Impl;
    std::unique_ptr<Impl> state;
public:
    explicit Tokenizer(const std::string &directory);
    ~Tokenizer();
    std::vector<int> encode(std::string_view text) const;
    std::vector<int> chat(const std::vector<Message> &messages, const std::string &effort,
                          const std::vector<std::string> &tools = {}) const;
    std::string_view decode(int id) const;
    bool valid(int id) const;
};
}
