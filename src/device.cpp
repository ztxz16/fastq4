//
// Created by huangyuyang on 6/13/23.
//

#include "utils.h"
#include "device.h"

namespace q4core {
    const char *OpName(Op op) noexcept {
        static constexpr const char *names[] = {
#define FASTQ4_OP(name) #name,
#include "core/ops.inc"
#undef FASTQ4_OP
        };
        static_assert(sizeof(names) / sizeof(*names) == OpCount);
        return names[static_cast<size_t>(op)];
    }

    bool BaseDevice::CanRun(Op opType, const q4core::DataDict &datas,
                            const q4core::FloatDict &floatParams, const q4core::IntDict &intParams) {
        auto *kernel = KernelFor(opType);
        return kernel && kernel->CanRun(opType, datas, floatParams, intParams);
    }

    void BaseDevice::Reshape(Op opType, const q4core::DataDict &datas,
                             const q4core::FloatDict &floatParams, const q4core::IntDict &intParams) {
        KernelFor(opType)->Reshape(opType, datas, floatParams, intParams);
    }

    void BaseDevice::Run(Op opType, const q4core::DataDict &datas,
                         const q4core::FloatDict &floatParams, const q4core::IntDict &intParams) {
        KernelFor(opType)->Run(opType, datas, floatParams, intParams);
    }

    bool BaseOperator::CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams,
                              const IntDict &intParams) {
        return true;
    }

    void BaseOperator::Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams,
                               const IntDict &intParams) {
        if (datas.find("output") == datas.end()) {
            return;
        }
        // 默认的Reshape，把output和input变成一样的形状
        Data *inputs = (datas.find("input")->second);
        Data *outputs = (datas.find("output")->second);
        if (inputs == outputs) {
            return;
        }
        outputs[0].dataType = inputs[0].dataType;
        outputs[0].Resize(inputs[0].dims);
    }

    void BaseBatchOperator::Reshape(Op opType, const q4core::DataDict &datas,
                                    const q4core::FloatDict &floatParams, const q4core::IntDict &intParams) {
        if (datas.find("output") == datas.end()) {
            return;
        }
        // 默认的Reshape，把output和input变成一样的形状
        Data **inputs = (Data**)(datas.find("input")->second);
        Data **outputs = (Data**)(datas.find("output")->second);
        if (inputs == outputs) {
            return;
        }

        int batch = 1;
        if (intParams.find("input___batch") != intParams.end()) {
            batch = intParams.find("input___batch")->second;
        }

        for (int i = 0; i < batch; i++) {
            outputs[i]->dataType = inputs[i]->dataType;
            outputs[i]->Resize(inputs[i]->dims);
        }
    }
}
