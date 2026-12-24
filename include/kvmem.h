#pragma once
#include <fastllm_runtime/kv/pages.h>

namespace q4core {
    using flrt::kv::KvMemConfig;
    using flrt::kv::KvMemPagePolicy;
    using flrt::kv::KvMemStats;
    using flrt::kv::KvMemPages;

    class Data;
    // Detach a borrowed sparse view without releasing its slots into a global
    // page pool. Returns false for an ordinary cache; dimensions stay caller-owned.
    bool ReleaseKvMemCache(Data &cache);

    class KvMemCache {
    public:
        virtual ~KvMemCache() = default;
        virtual const KvMemStats& Stats() const = 0;
        virtual void BeginTransaction(int tokens) = 0;
        // Commit only accepted normalized keys to the retrieval index and
        // republish both attention views. May finish with 0 before Append.
        virtual void FinishTransaction(int acceptedTokens, Data &keyCache, Data &valueCache) = 0;
        // rawQ/rawK: normalized pre-RoPE [1,T,H,D]; q/k/v: post-RoPE
        // [H,T,D]. Q/K/V inputs share their FP16 or BF16 compute dtype.
        // Cache tensors specify the stored dtype, which can also be E4M3.
        virtual void Append(const Data &rawQ, const Data &rawK,
                            const Data &k, const Data &v,
                            Data &keyCache, Data &valueCache) = 0;
    };

    // Publishes a non-owning compact paged-attention view into key/valueCache.
    // RoPE must use absolute positions. Supports ordinary causal MHA/GQA;
    // sliding-window attention and position-dependent biases need another view.
    void KvMemAppend(const Data &rawQ, const Data &rawK, const Data &k, const Data &v,
                     Data &keyCache, Data &valueCache);
}
