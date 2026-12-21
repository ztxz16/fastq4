#pragma once

#include "core/tensor.h"
#include "json11.hpp"
#include <queue>
#include <unordered_map>
#include <locale>
#include <codecvt>

namespace q4core {
    struct PartitionLinkNode {
        std::pair <int, int> *cur = nullptr;
        PartitionLinkNode *next = nullptr;
        PartitionLinkNode *prev = nullptr;
        int id = -1;

        PartitionLinkNode *Skip(int t) {
            PartitionLinkNode *ret = this;
            while (t--) {
                if (ret != nullptr) {
                    ret = ret->next;
                }
            }
            return ret;
        }
    };

    struct Tokenizer {
        enum TokenizerType {
            BPE = 0,
            NORMAL = 1,
            QWEN = 2,
            GLM = 3,
            BERT = 4,
            UNIGRAM = 5
        };

        struct TrieNode {
            int tokenId;
            float score;
            std::map <int, TrieNode*> next;
            TrieNode();
        };
        struct Symbol {
            TrieNode *node;
            char *s;
            int pos, len;
            int prev, next;
            int fixId;

            Symbol (Tokenizer::TrieNode *node,
                    char *s, int pos, int len,
                    int prev, int next, int fixId) {
                this->node = node;
                this->s = s;
                this->pos = pos;
                this->len = len;
                this->prev = prev;
                this->next = next;
                this->fixId = fixId;
            }
        };
        struct SymbolPairs {
            float score;
            int l, r, size;

            SymbolPairs(float score, int l, int r, int size) {
                this->score = score;
                this->l = l;
                this->r = r;
                this->size = size;
            }
        };

        friend bool operator < (const SymbolPairs &a, const SymbolPairs &b) {
            return a.score < b.score || (a.score == b.score && a.l > b.l);
        }

        json11::Json tokenizerConfig;
        std::string chatTemplate = "";

        TrieNode *root;

        TrieNode *specialRoot = nullptr;

        TokenizerType type = TokenizerType::BPE;

        int blankRepeatCount = 0;     // 重复空格替换数量，0表示不替换
        bool addDummyPrefix = true;   // 是否在首位添加空格
        bool removeExtraWhitespaces = true;   // 是否将多个空格合并为一个
        bool byteAsChar = false;  // 是否将byte变为展示字符
        std::string preTokenizer;
        std::unordered_map<std::string, int> bpeMergeRanks;

        std::unordered_map <int, std::string> tokenToStringDict;
        std::unordered_map <int, float> tokenToScoreDict;
        std::unordered_map <std::string, int> stringToTokenDict;
        std::vector <std::string> specialTokens;

        std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
        std::unordered_map <wchar_t, wchar_t> byteCharDict;
        std::unordered_map <wchar_t, wchar_t> charByteDict;

        Tokenizer ();

        ~Tokenizer();

        void Clear(); // 清空分词器

        void TryMergePairs(std::vector<Symbol> &symbols, int l, int r, std::priority_queue <SymbolPairs> &q); // 插入备选symbol

        int GetRank(std::vector <Symbol> &symbols, PartitionLinkNode *cur, int skip);

        int GetRank(std::vector<Symbol> &symbols,  std::vector<std::pair<int, int>> &partitions, int idx, int skip);

        void Insert(const std::string &s, int tokenId, float score = 1.0f); // 插入一个token

        void SetSpecialTokens(const std::map <std::string, int> &specialTokens); // 设置需要优先处理的特殊token

        // Derived caches must also account for decoder options such as byteAsChar.
        uint64_t GetVocabularyRevision() const { return vocabularyRevision; }

        void SetTokenizerConfig(const json11::Json &config);

        std::string Normalize(const std::string &ori, const bool addDummyPrefix=true); // 字符规范化

        Data Encode(const std::string &s); // 编码

        std::string Decode(const Data &data); // 解码

        std::string DecodeTokens(const std::vector <int> &tokens); // 解码

        int GetTokenId(const std::string &s); // 获取s对应的tokenid

        std::string GetToken(int id); // 获取id对应的token
    private:
        uint64_t vocabularyRevision = 0;
        std::vector<float> BytePairEncode(const std::string &s);

        std::vector<float> UnigramEncode(const std::string &s);
    };
}
