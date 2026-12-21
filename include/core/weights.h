#pragma once

#include "core/vocabulary.h"

namespace q4core {
    struct WeightMap {
        int versionId = 2;

        Tokenizer tokenizer;

        std::map <std::string, std::string> dicts;

        std::unordered_map <std::string, Data> weight;

        std::map <std::string, std::map <std::string, std::string>> peftDict;

        std::set <std::string> embeddingNames;

        std::set <std::string> linearNames;

        void AddTokenizerWord(const std::string &key, int value, float score); // 增加一个词

        void AddDict(const std::string &key, const std::string &value); // 插入一个词条

        void AddAdapterDict(const std::string &name, const std::string &key, const std::string &value);

        void AddEmptyWeight(const std::string &key, const std::vector<int> &dims, q4core::DataType dataType);

        void AddEmptyGGMLWeight(const std::string &key, const std::vector<int> &dims, q4core::DataType dataType, int ggmlType);

        void AddWeight(const std::string &key, const std::vector <int> &dims,
                       DataType dataType, WeightType weightType, DataType oriDataType, uint8_t *oriData,
                       int groupCnt = -1); // 插入一个权重

        void ReleaseWeight(); // 释放所有权重占用的空间

        void AddQLinearWeight(const std::string &key, const std::vector <int> &dims,
                              int bit, float *scales, uint8_t *oriData); // 插入一个Qlinear层的权重，量化规则为float value = scales * oriData

        WeightType GetWeightType(const std::string &key); // 获取某个权重的类型（若未判断出来，则为None)

        Data &operator [] (const std::string &key);
    };
}
