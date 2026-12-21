#include "devices/cuda/cuda-nvfp4-fused.h"
#include "devices/cuda/cuda-native-prefill.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "cuda_common.cuh"
#include "devices/cuda/tensor_ops.cuh"
namespace q4core {
bool CudaNvfp4LinearSwigluBlock(Data &input, Data &weight, const Data &bias, Data &middle, Data &output) {
    // The fused gate writes the whole reshaped destination. Its storage must
    // exist before the layout and alias checks, including on the first layer.
    if (weight.cudaNativeNvfp4Layout && bias.dims.empty() && output.dataDevice == DataDevice::CUDA &&
        output.dataType == FLOAT16 && !output.multiDeviceData && !output.dims.empty()) {
        output.Allocate(false);
    }
    if (Q4CudaNativeNvfp4FusedCanRun(input, weight, bias, output, true) &&
        Q4CudaNativeNvfp4Fused(input, weight, output, true)) return true;
    if (Q4CudaTryNvfp4Swiglu(input, weight, bias, output)) return true;
    DoCudaLinearReshape(input, weight, middle);
    DoCudaLinear(input, weight, bias, middle);
    DoCudaSwigluReshape(middle, output);
    DoCudaSwiglu(middle, output);
    return false;
}
bool CudaNvfp4LinearAddBlock(Data &input, Data &weight, const Data &bias, Data &middle, Data &output) {
    if (Q4CudaNativeNvfp4FusedCanRun(input, weight, bias, output, false) &&
        Q4CudaNativeNvfp4Fused(input, weight, output, false)) return true;
    if (Q4CudaNvfp4FusedCanRun(input, weight, bias, output, false)) {
        Q4CudaNvfp4Fused(input, weight, output, false);
        return true;
    }
    DoCudaLinearReshape(input, weight, middle);
    DoCudaLinear(input, weight, bias, middle);
    Q4CudaAddTo(output, middle, 1.f);
    return false;
}
} // namespace q4core
