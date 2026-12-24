#pragma once
#include <fastllm_runtime/moe/lru.cuh>

namespace q4core::cuda {
using flrt::moe::ExpertCacheView;
using flrt::moe::EnsureExpertCache;
using flrt::moe::ExpertCacheThreads;
namespace expert_cache_detail = flrt::moe::expert_cache_detail;
}
