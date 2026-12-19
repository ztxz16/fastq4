//
// Created by huangyuyang on 6/20/23.
//

#ifndef FASTLLM_MODEL_H
#define FASTLLM_MODEL_H

#include "basellm.h"



namespace q4 { struct Placement; }
namespace fastllm {
    std::unique_ptr<basellm> CreateLLMModelFromGGUFFile(
        const std::string &fileName, const std::string &originalPath,
        const std::string &externalMtpPath, const std::string &mmprojPath,
        const ContextOptions &contextOptions, q4::Placement *placement = nullptr);

    std::unique_ptr<basellm> CreateLLMModelFromHF(const std::string &modelPath, DataType linearDataType,
        int groupCnt, bool skipTokenizer, const std::string &modelConfig, const std::string &loraPath,
        bool weightOnly, bool useMoeDataType, DataType moeDataType, int moeGroupCnt,
        const std::string &dtypeConfigString, const ContextOptions &contextOptions, bool pdPrefillOnly,
        DataType projectionType, q4::Placement *placement = nullptr);

}
#endif
