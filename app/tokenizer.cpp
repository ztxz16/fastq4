#include "tokenizer.h"
#include "json11.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#endif

// Use PCRE2's stable 8-bit ABI. Some CUDA images have only the runtime package.
extern "C" {
#if !defined(_WIN32)
// GNU libunistring provides the NFC normalizer for Qwen2Tokenizer HF files.
struct unicode_normalization_form;
extern const unicode_normalization_form uninorm_nfc;
uint8_t *u8_normalize(const unicode_normalization_form *, const uint8_t *, size_t, uint8_t *, size_t *);
#endif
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
namespace fastq4 {
namespace {
#if defined(_WIN32)
std::string normalizeText(std::string_view s) {
    if (s.size() > INT_MAX) throw std::length_error("tokenizer input too long");
    int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), nullptr, 0);
    std::wstring wide(length, 0);
    if (!length || !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), wide.data(), length))
        throw std::invalid_argument("invalid UTF-8 input");
    int capacity = NormalizeString(NormalizationC, wide.data(), length, nullptr, 0);
    if (capacity <= 0) throw std::invalid_argument("cannot normalize text");
    std::wstring normalized(capacity, 0);
    length = NormalizeString(NormalizationC, wide.data(), length, normalized.data(), capacity);
    if (length <= 0) throw std::invalid_argument("cannot normalize text");
    int bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, normalized.data(), length, nullptr, 0, nullptr, nullptr);
    std::string result(bytes, 0);
    if (!bytes || !WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, normalized.data(), length,
                                      result.data(), bytes, nullptr, nullptr))
        throw std::invalid_argument("cannot encode normalized text");
    return result;
}
#endif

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
    bool normalize = false;
    bool flashNext = false;
    std::string xhigh, low, toolGuide;

    // Only the model-provided prose is variable. Never execute a template.
    void readInstructions(const std::string &dir, const json11::Json &config) {
        std::ifstream f(dir + "/chat_template.jinja");
        std::string tpl((std::istreambuf_iterator<char>(f)), {});
        if (tpl.empty()) tpl = config["chat_template"].string_value();
        // Qwen4-Exp also ships a ByteLevel HF export. Its chat format
        // uses the original effort prefix, independently of the BPE format.
        flashNext = tpl.find("'Reasoning effort is set to ' + effort + '.'") == tpl.npos;
        if (!flashNext) return;
        auto literal = [&](const std::string &prefix) {
            std::string out;
            size_t at = tpl.find("'" + prefix);
            if (at == tpl.npos) return out;
            for (++at; at < tpl.size(); ++at) {
                if (tpl[at] == '\'') return out;
                if (tpl[at] == '\\' && at + 1 < tpl.size()) {
                    ++at;
                    out += tpl[at] == 'n' ? '\n' : tpl[at];
                } else out += tpl[at];
            }
            throw std::invalid_argument("unterminated Qwen instruction");
        };
        xhigh = literal("Reasoning effort is set to xhigh.");
        low = literal("Reasoning effort is set to low.");
        toolGuide = literal("\\n\\nIf you choose to call a function ONLY");
    }

    // Qwen's HF export uses the same rank order as the original byte BPE.
    // Invert the ByteLevel alphabet. It covers exactly 256 code points.
    void loadHF(const std::string &dir) {
        std::ifstream in(dir + "/vocab.json");
        const bool tokenizerJson = !in;
        if (tokenizerJson) in.open(dir + "/tokenizer.json");
        if (!in) throw std::runtime_error("need tiktoken.model, vocab.json or tokenizer.json in " + dir);
        std::string data((std::istreambuf_iterator<char>(in)), {}), err;
        auto root = json11::Json::parse(data, err);
        auto &dict = (tokenizerJson ? root["model"]["vocab"] : root).object_items();
        if (!err.empty() || dict.size() < 256 || dict.size() > 248320)
            throw std::runtime_error("invalid Qwen4 HF vocabulary");
        int alphabet[324];
        std::fill_n(alphabet, 324, -1);
        int other = 256;
        for (int i = 0; i < 256; ++i) {
            bool visible = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
            alphabet[visible ? i : other++] = i;
        }
        vocab.resize(dict.size());
        for (auto &kv : dict) {
            auto &k = kv.first;
            double val = kv.second.number_value();
            if (!kv.second.is_number() || !(val >= 0 && val < dict.size()) || val != int(val) ||
                !vocab[int(val)].empty() || k.empty()) throw std::runtime_error("invalid Qwen4 rank");
            auto &out = vocab[int(val)];
            for (size_t pos = 0; pos < k.size();) {
                unsigned cp = uint8_t(k[pos++]);
                if (cp >= 128) {
                    if (cp < 194 || cp > 197 || pos == k.size() || (k[pos] & 192) != 128)
                        throw std::runtime_error("invalid ByteLevel character");
                    cp = ((cp & 31) << 6) | (k[pos++] & 63);
                }
                if (cp >= 324 || alphabet[cp] < 0) throw std::runtime_error("invalid ByteLevel code");
                out.push_back(char(alphabet[cp]));
            }
            longest = std::max(longest, out.size());
        }
        normalize = true;
    }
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
        if (!in) loadHF(dir);
        else while (in >> token >> rank) {
            if (rank != int(vocab.size()) || rank >= 1000000)
                throw std::runtime_error("non-contiguous Qwen4 ranks");
            vocab.emplace_back(base64(token));
            longest = std::max(longest, vocab.back().size());
        }
        size_t ordinary = vocab.size();
        if (ordinary < 256 || (!normalize && !in.eof())) throw std::runtime_error("invalid or missing tiktoken.model in " + dir);
        std::ifstream cfg(dir + "/tokenizer_config.json");
        std::string json((std::istreambuf_iterator<char>(cfg)), {}), err;
        auto config = json11::Json::parse(json, err);
        if (!err.empty()) throw std::runtime_error("invalid tokenizer_config.json in " + dir);
        if (normalize) readInstructions(dir, config);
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
        if (s.empty()) return;
#if defined(_WIN32)
        std::string nfc;
#else
        std::unique_ptr<uint8_t, decltype(&std::free)> nfc(nullptr, std::free);
#endif
        if (normalize && std::any_of(s.begin(), s.end(), [](unsigned char c) { return c >= 128; })) {
#if defined(_WIN32)
            nfc = normalizeText(s);
            s = nfc;
#else
            size_t len = 0;
            nfc.reset(u8_normalize(&uninorm_nfc, reinterpret_cast<const uint8_t *>(s.data()),
                                   s.size(), nullptr, &len));
            if (!nfc) throw std::invalid_argument("cannot normalize text");
            s = {reinterpret_cast<const char *>(nfc.get()), len};
#endif
        }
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
std::vector<int> Tokenizer::chat(const std::vector<Message> &messages, const std::string &requested,
                                  const std::vector<std::string> &tools) const {
    auto effort = requested;
    if (effort == "auto") effort = state->flashNext ? "xhigh" : "high";
    if (effort == "medium" && !state->flashNext) effort = "high";
    if (effort == "high" && state->flashNext) effort = "xhigh";
    if (effort != "off" && effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh")
        throw std::invalid_argument("unknown reasoning_effort");
    std::vector<int> out;
    auto sp = [&](const char *s) { out.push_back(state->special.at(s)); };
    auto text = [&](std::string_view s) { state->append(s, out); };
    auto call = [&](const std::string &body) {
        sp("<tool_call>");
        text("\n");
        text(body);
        sp("</tool_call>");
    };
    auto content = [&](const Message &m, bool strip) {
        if (strip && m.pictures.empty()) {
            text(trim(m.text));
            return;
        }
        size_t offset = 0;
        for (const auto &picture : m.pictures) {
            text(std::string_view(m.text).substr(offset, picture.offset-offset));
            auto visual = [&](const char *pad) {
                sp("<|vision_start|>");
                out.insert(out.end(), picture.tokens, state->special.at(pad));
                sp("<|vision_end|>");
            };
            if (picture.times.empty()) visual("<|image_pad|>");
            else for (double t : picture.times) {
                char tag[64];
                std::snprintf(tag, sizeof(tag), "<%.1f seconds>", t);
                text(tag);
                visual("<|video_pad|>");
            }
            offset = picture.offset;
        }
        text(std::string_view(m.text).substr(offset));
    };
    if (state->flashNext) {
        // Qwen3.8 Flash Next (ByteLevel BPE). Whitespace around thinking
        // markers, grouped tool results and the system prefix differ from Exp.
        auto end = [&] { sp("<|im_end|>"); text("\n"); };
        std::string system;
        if (effort == "xhigh" || effort == "low") {
            system = effort == "xhigh" ? state->xhigh : state->low;
            if (system.empty()) throw std::invalid_argument("need matching chat_template.jinja for this effort");
        }
        if (!tools.empty()) {
            if (state->toolGuide.empty()) throw std::invalid_argument("need matching chat_template.jinja for tools");
            if (!system.empty()) system += "\n\n";
            system += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (auto &schema : tools) system += "\n" + schema;
            system += "\n</tools>";
            sp("<|im_start|>");
            text("system\n");
            text(system);
            // Split only trusted template markers, never user-supplied strings.
            const std::string &guide = state->toolGuide;
            size_t start = guide.find("<tool_call>"), stop = guide.find("</tool_call>");
            if (start == guide.npos || stop == guide.npos || stop < start + 11)
                throw std::invalid_argument("bad Qwen tool template");
            text(guide.substr(0, start));
            sp("<tool_call>");
            text(guide.substr(start + 11, stop - start - 11));
            sp("</tool_call>");
            system = guide.substr(stop + 12);
        }
        size_t i = 0;
        if (!messages.empty() && messages[0].role == "system") {
            auto value = trim(messages[i++].text);
            if (!value.empty()) {
                if (!system.empty() || !tools.empty()) system += "\n\n";
                system += value;
            }
        }
        if (!system.empty() || !tools.empty()) {
            if (tools.empty()) { sp("<|im_start|>"); text("system\n"); }
            text(system);
            end();
        }
        bool user = false;
        for (; i < messages.size(); ++i) {
            const auto &m = messages[i];
            if (m.role == "tool") {
                if (!i || messages[i-1].role != "tool") { sp("<|im_start|>"); text("user"); }
                text("\n"); sp("<tool_response>"); text("\n" + std::string(trim(m.text)) + "\n");
                sp("</tool_response>");
                if (i+1 == messages.size() || messages[i+1].role != "tool") end();
                continue;
            }
            sp("<|im_start|>");
            if (m.role == "user") {
                user = true;
                text("user\n");
                content(m, true);
            } else if (m.role == "assistant") {
                text("assistant\n");
                sp("<think>");
                text("\n" + std::string(trim(m.reasoning)) + "\n");
                sp("</think>");
                auto value = trim(m.text);
                std::string reply = "\n\n" + std::string(value);
                if (!m.calls.empty() && !value.empty()) reply += "\n\n";
                text(reply);
                for (size_t j = 0; j < m.calls.size(); ++j) {
                    if (j) text("\n");
                    call(m.calls[j]);
                }
            } else throw std::invalid_argument("unexpected message role or misplaced system prompt");
            end();
        }
        if (!user) throw std::invalid_argument("no user message");
        sp("<|im_start|>");
        text("assistant\n");
        sp("<think>");
        if (effort == "off") { text("\n\n"); sp("</think>"); text("\n\n"); }
        else text("\n");
        return out;
    }
    auto message = [&](const Message &m, bool instructions=false) {
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool")
            throw std::invalid_argument("unknown message role");
        sp("<|im_start|>");
        text(m.role + "\n");
        if (m.role == "assistant") {
            sp("<think>");
            text(trim(m.reasoning));
            sp("</think>");
            text(trim(m.text));
            for (auto &body : m.calls) call(body);
        } else {
            content(m, false);
        }
        if (instructions && !tools.empty()) {
            text("\n\n");
            text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (auto &schema : tools) {
                text(schema);
                text("\n");
            }
            text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
            call("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                 "</parameter>\n</function>\n");
        }
        if (m.role == "tool") text("\n");
        sp("<|im_end|>");
        text("\n");
    };
    message({"system", "Reasoning effort is set to " + effort + ".", ""}, true);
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
