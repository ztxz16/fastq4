#pragma once
#include <fastllm_runtime/moe/block16.cuh>

namespace q4core::cuda::block16 {
using flrt::moe::block16::Arithmetic;
using flrt::moe::block16::Projection;
using flrt::moe::block16::Routes;
using flrt::moe::block16::Operation;
using flrt::moe::block16::execute;
using flrt::moe::block16::workspaceBytes;
using flrt::moe::block16::prefillFp4WorkspaceBytes;
using flrt::moe::block16::executePrefillFp4;
bool supported();
int choose(const Operation &op, const std::function<bool()> &reference);
}
