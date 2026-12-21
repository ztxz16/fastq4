//
// Created by huangyuyang on 6/20/23.
//

#ifndef FASTQ4_MODEL_H
#define FASTQ4_MODEL_H

#include "model_runtime.h"

namespace fastq4 { struct Placement; }
namespace q4core {
    std::unique_ptr<ModelRuntime> CreateLLMModelFromGGUFFile(
        const std::string &fileName, const std::string &originalPath,
        const std::string &externalMtpPath, const std::string &mmprojPath,
        const ContextOptions &contextOptions, fastq4::Placement *placement = nullptr);

    std::unique_ptr<ModelRuntime> LoadSafeTensors(
        const std::string &modelPath, const ContextOptions &contextOptions,
        DataType projectionType, fastq4::Placement *placement = nullptr);

}
#endif
