//
// Created by huangyuyang on 6/13/23.
//

#ifndef FASTQ4_DEVICE_H
#define FASTQ4_DEVICE_H

#include "core/operators.h"
#include <array>
#include <memory>
#include <utility>

namespace q4core {
    // Keep operator identity typed all the way to the backend. Only tracing
    // and diagnostics need the printable names.
    enum class Op : unsigned char {
#define FASTQ4_OP(name) name,
#include "core/ops.inc"
#undef FASTQ4_OP
        Count
    };
    constexpr size_t OpCount = static_cast<size_t>(Op::Count);
    const char *OpName(Op op) noexcept;

    typedef std::map <std::string, Data*> DataDict;
    typedef std::map <std::string, float> FloatDict;
    typedef std::map <std::string, int> IntDict;

    class BaseOperator {
    public:
        virtual ~BaseOperator() = default;

        // 是否可以运行某一个算子  
        virtual bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);

        // 对某一个算子进行形状推理
        virtual void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);

        // 对某一个算子进行推理  
        virtual void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams) = 0;
    };

    class BaseBatchOperator : public BaseOperator {
    public:
        // 对某一个算子进行形状推理  
        virtual void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams,
                             const IntDict &intParams);
    };

    class BaseDevice {
    public:
        BaseDevice() = default;
        BaseDevice(const BaseDevice &) = delete;
        BaseDevice &operator=(const BaseDevice &) = delete;
        virtual ~BaseDevice() = default;

        // 是否可以运行某一个算子  
        virtual bool CanRun(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);

        // 对某一个算子进行形状推理
        virtual void Reshape(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);

        // 对某一个算子进行推理  
        virtual void Run(Op opType, const DataDict &datas, const FloatDict &floatParams, const IntDict &intParams);

        std::string deviceType;
        std::string deviceName;
        std::vector <int> deviceIds;
        std::map <int, int> deviceIdsRatio;

    protected:
        template<class Kernel, class... Args>
        void Bind(Op op, Args&&... args) {
            kernels[static_cast<size_t>(op)] = std::make_unique<Kernel>(std::forward<Args>(args)...);
        }

        BaseOperator *KernelFor(Op op) const {
            return kernels[static_cast<size_t>(op)].get();
        }

    private:
        std::array<std::unique_ptr<BaseOperator>, OpCount> kernels;
    };
}

#endif //FASTQ4_DEVICE_H
