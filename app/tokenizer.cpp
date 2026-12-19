#include "tokenizer.h"
#include "json11.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

// Use PCRE2's stable 8-bit ABI. Some CUDA images have only the runtime package.
extern "C" {
struct pcre2_real_code_8;
struct pcre2_real_match_data_8;
struct pcre2_real_general_context_8;
using Regex = pcre2_real_code_8;
using Match = pcre2_real_match_data_8;
using General = pcre2_real_general_context_8;
General *pcre2_general_context_create_8(void *(*)(size_t,void *),void (*)(void *,void *),void *);
void pcre2_general_context_free_8(General *);
Regex *pcre2_compile_8(const unsigned char *,size_t,uint32_t,int *,size_t *,void *);
void pcre2_code_free_8(Regex *);
Match *pcre2_match_data_create_from_pattern_8(const Regex *,General *);
void pcre2_match_data_free_8(Match *);
int pcre2_match_8(const Regex *,const unsigned char *,size_t,size_t,uint32_t,Match *,void *);
size_t *pcre2_get_ovector_pointer_8(Match *);
}
namespace q4 {
namespace {
std::string base64(const std::string &input) {
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string bytes;
    unsigned value = 0, bits = 0;
    for (char c : input) {
        if (c == '=') break;
        auto digit = alphabet.find(c);
        if (digit == alphabet.npos) throw std::runtime_error("bad base64 in vocab");
        value = (value << 6) | unsigned(digit);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes += char((value >> bits) & 255);
        }
    }
    return bytes;
}
constexpr auto pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr uint32_t utf = 0x00080000u, ucp = 0x00020000u, checked = 0x40000000u;
std::string_view trim(std::string_view s) {
    auto start = s.find_first_not_of(" \r\n\t");
    return start == s.npos ? std::string_view() : s.substr(start, s.find_last_not_of(" \r\n\t") + 1 - start);
}
}

struct Tokenizer::Impl {
    std::vector<std::string> vocab;
    std::unordered_map<std::string_view, int> ranks;
    std::unordered_map<std::string, int> special;
    size_t longest = 0;
    std::unique_ptr<Regex, decltype(&pcre2_code_free_8)> regex{nullptr, pcre2_code_free_8};
    std::unique_ptr<General, decltype(&pcre2_general_context_free_8)> context{nullptr, pcre2_general_context_free_8};

    explicit Impl(const std::string &dir) {
        int error;
        size_t offset;
        regex.reset(pcre2_compile_8(reinterpret_cast<const unsigned char *>(pattern),
                                     std::char_traits<char>::length(pattern), utf | ucp, &error, &offset, nullptr));
        context.reset(pcre2_general_context_create_8(
            [](size_t n, void *) -> void * { return ::operator new(n, std::nothrow); },
            [](void *p, void *) { ::operator delete(p); }, nullptr));
        if (!regex || !context) throw std::runtime_error("PCRE2 UTF support required");
        std::ifstream in(dir + "/tiktoken.model");
        std::string token;
        int rank;
        vocab.reserve(256000);
        while (in >> token >> rank) {
            if (rank != int(vocab.size()) || rank >= 1000000)
                throw std::runtime_error("non-contiguous Qwen4 ranks");
            vocab.emplace_back(base64(token));
            longest = std::max(longest, vocab.back().size());
        }
        size_t ordinary = vocab.size();
        if (ordinary < 256 || !in.eof()) throw std::runtime_error("invalid or missing tiktoken.model in " + dir);
        std::ifstream cfg(dir + "/tokenizer_config.json");
        std::string json((std::istreambuf_iterator<char>(cfg)), {}), err;
        auto config = json11::Json::parse(json, err);
        if (!err.empty()) throw std::runtime_error("invalid tokenizer_config.json in " + dir);
        for (const auto &kv : config["added_tokens_decoder"].object_items()) {
            size_t id = std::stoul(kv.first);
            if (id < ordinary || id >= 1000000) throw std::runtime_error("invalid special token");
            if (id >= vocab.size()) vocab.resize(id + 1);
            vocab[id] = kv.second["content"].string_value();
            if (vocab[id].empty() || !special.emplace(vocab[id], int(id)).second)
                throw std::runtime_error("bad special token");
        }
        ranks.reserve(ordinary);
        for (size_t i = 0; i < ordinary; ++i)
            if (!ranks.emplace(vocab[i], int(i)).second) throw std::runtime_error("duplicate rank");
        for (const char *tag : {"<|im_start|>", "<|im_end|>", "<think>", "</think>"})
            if (!special.count(tag)) throw std::runtime_error("incompatible Qwen4 special tokens");
    }

    void piece(std::string_view word, std::vector<int> &out) const {
        auto whole = ranks.find(word);
        if (whole != ranks.end()) { out.push_back(whole->second); return; }
        // Merge the lowest rank first, with the leftmost position breaking ties.
        using Candidate = std::pair<int, size_t>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
        struct Node {size_t prev, next; int token;};
        size_t n = word.size();
        std::vector<Node> links(n);
        auto offer = [&](size_t left) {
            size_t right = links[left].next;
            if (right >= n) return;
            size_t len = links[right].next - left;
            if (len > longest) return;
            auto it = ranks.find(word.substr(left, len));
            if (it != ranks.end()) queue.emplace(it->second, left);
        };
        for (size_t i = n; i--;) {
            links[i] = {i - 1, i + 1, ranks.at(word.substr(i, 1))};
            offer(i);
        }
        while (!queue.empty()) {
            auto [id, i] = queue.top();
            queue.pop();
            const size_t j = links[i].next;
            if (j >= n || links[j].next - i != vocab[id].size()) continue;
            links[i].next = links[j].next;
            links[i].token = id;
            links[j].next = n;
            if (links[i].next < n) links[links[i].next].prev = i;
            if (i) offer(links[i].prev);
            offer(i);
        }
        for (size_t i = 0; i < n; i = links[i].next) out.push_back(links[i].token);
    }
    void append(std::string_view s, std::vector<int> &out) const {
        std::unique_ptr<Match, decltype(&pcre2_match_data_free_8)> match(
            pcre2_match_data_create_from_pattern_8(regex.get(), context.get()), pcre2_match_data_free_8);
        if (!match) throw std::bad_alloc();
        for (size_t pos = 0; pos < s.size();) {
            int rc = pcre2_match_8(regex.get(), reinterpret_cast<const unsigned char *>(s.data()), s.size(),
                                   pos, pos ? checked : 0, match.get(), nullptr);
            auto span = pcre2_get_ovector_pointer_8(match.get());
            if (rc <= 0 || span[0] != pos || span[1] <= pos)
                throw std::invalid_argument("invalid UTF-8 or token boundary");
            piece(s.substr(pos, span[1] - pos), out);
            pos = span[1];
        }
    }
};
Tokenizer::Tokenizer(const std::string &dir) : state(new Impl(dir)) {}
Tokenizer::~Tokenizer() = default;
std::vector<int> Tokenizer::encode(std::string_view text) const {
    std::vector<int> out;
    state->append(text, out);
    return out;
}
std::vector<int> Tokenizer::chat(const std::vector<Message> &messages, const std::string &effort) const {
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh")
        throw std::invalid_argument("unknown reasoning_effort");
    std::vector<int> out;
    auto sp = [&](const char *s) { out.push_back(state->special.at(s)); };
    auto text = [&](std::string_view s) { state->append(s, out); };
    auto message = [&](const Message &m) {
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool")
            throw std::invalid_argument("unknown message role");
        sp("<|im_start|>");
        text(m.role + "\n");
        if (m.role == "assistant") {
            sp("<think>");
            text(trim(m.reasoning));
            sp("</think>");
            text(trim(m.text));
        } else text(m.text);
        if (m.role == "tool") text("\n");
        sp("<|im_end|>");
        text("\n");
    };
    message({"system", "Reasoning effort is set to " + effort + ".", ""});
    for (auto &m : messages) message(m);
    sp("<|im_start|>");
    text("assistant\n");
    sp("<think>");
    if (effort == "off") sp("</think>");
    return out;
}
bool Tokenizer::valid(int id) const {
    return id >= 0 && size_t(id) < state->vocab.size() && !state->vocab[id].empty();
}
std::string_view Tokenizer::decode(int id) const {
    if (!valid(id)) throw std::out_of_range("invalid token: " + std::to_string(id));
    return state->vocab[id];
}
}
