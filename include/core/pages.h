#pragma once

#include "core/tensor.h"
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace q4core {
    // Non-owning match anchor. A node ID plus physical generation prevents
    // stale anchors from being revived after eviction or allocator reuse.
    struct PagedPrefixMatch {
        uint64_t nodeId = 0;
        int pageId = -1, pages = 0;
        long long generation = 0;
    };

    struct PagedPrefixPath {
        const PagedCacheManager *manager = nullptr;
        PagedPrefixMatch anchor;
        uint64_t bindingVersion = 0;
        std::vector<int> pageIds; // Metadata only; does not acquire references.
    };

    struct CacheTrieNode {
        uint64_t nodeId = 0;
        long long timestamp = 0;
        long long lastAccess = 0;
        CacheTrieNode *parent = nullptr;
        uint64_t edgeHash = 0;
        int pageId = -1;
        int unusedIndex = -1;
        bool evictable = false;
        // Most cached token pages have exactly one successor. Allocate a hash
        // table only at a fork, rather than two heap allocations per page.
        CacheTrieNode *singleChild = nullptr;
        std::unique_ptr<std::unordered_map<uint64_t, CacheTrieNode*>> branches;
        bool HasChildren() const { return singleChild || (branches && !branches->empty()); }
        CacheTrieNode *FindChild(uint64_t hash) const {
            if (singleChild) return singleChild->edgeHash == hash ? singleChild : nullptr;
            if (!branches) return nullptr;
            auto it = branches->find(hash);
            return it == branches->end() ? nullptr : it->second;
        }
        void AddChild(CacheTrieNode *child) {
            if (branches) {
                branches->emplace(child->edgeHash, child);
                singleChild = branches->size() == 1 ? child : nullptr;
            } else if (singleChild) {
                branches = std::make_unique<std::unordered_map<uint64_t, CacheTrieNode*>>();
                branches->emplace(singleChild->edgeHash, singleChild);
                branches->emplace(child->edgeHash, child);
                singleChild = nullptr;
            } else {
                singleChild = child;
            }
        }
        void EraseChild(uint64_t hash) {
            if (branches) {
                branches->erase(hash);
                singleChild = branches->size() == 1 ? branches->begin()->second : nullptr;
                // Keep an existing fork's bucket order so subtree eviction
                // returns physical pages in the same order after it shrinks.
            } else if (singleChild && singleChild->edgeHash == hash) singleChild = nullptr;
        }
    };

    // 一个带PageCache功能的Data，可以管理多个PageCache
    class PagedCacheManager : public Data {
        public:
            enum PagedCacheManagerType {
                PAGED_CACHE_MANAGER_TYPE_KV_CACHE = 0,
                PAGED_CACHE_MANAGER_TYPE_MLP_CACHE = 1
            };

            // 类型
            PagedCacheManagerType type;

            // 页长
            int pageLen;

            // 最大页数
            int maxPages;

            // 空闲页双池：freePages 不在 Trie 中，triePages 在 Trie 中但未被引用
            std::vector<int> freePages;
            std::vector<int> triePages;
            // Page IDs are dense. Avoid allocating hash-set nodes whenever
            // a cached prefix enters or leaves the unused-page pools.
            std::vector<uint8_t> freePageFlags;
            std::mutex pageIndexLocker;

            // Optional per-page payload. Its rows follow the same physical page
            // IDs, references and copy-on-write operations as the primary cache.
            std::unique_ptr<Data> auxiliaryPages;

            // A paged allocation may have a second virtual mapping into a
            // host-backed expert cache. Free IDs stay visible to admission.
            // The owner must revoke the overlap before publishing an ID.
            struct PageLoan {
                virtual ~PageLoan() = default;
                virtual void Reclaim(int firstPage) = 0;
                virtual void Relend(int freePrefix) = 0;
            };
            std::unique_ptr<PageLoan> pageLoan;
            void AllocatePages();
            void RelendFreePages();
            // Caller holds pageIndexLocker. Cached trie pages are not lendable.
            int FreePagePrefixLocked() const;

            int FreePageCount() const { return (int)freePages.size() + (int)triePages.size(); }

            // 每个页面的使用时间戳
            std::vector<long long> pageTimestamp;
            long long currentTimestamp = 0;

            // 每个页面的引用计数
            std::vector<int> pageRefCount;
            // Caller holds pageIndexLocker, as for pageRefCount.
            bool HasSharedPages() const { return sharedPageCount != 0; }

            // Trie树缓存管理
            CacheTrieNode *trieRoot = nullptr;
            std::vector<CacheTrieNode*> pageToTrieNode;

            void SetMaxPages(int maxPages);
            int GetUnusedPageIndex(bool pick);
            void ExtendPageIndices(std::vector<int> &pages, int total);
            bool TryExtendFreePages(std::vector<int> &pages, int total, int spare);
            // Reserve contiguous, unreferenced pages without evicting trie entries.
            bool TryTakeFreePageRun(std::vector<int> &pages, int count, int spare);
            bool MatchesPinnedPrefix(const std::vector<int> &pages, int count, long long generation);
            void EvictTrieSubtree(CacheTrieNode *node);
            void ReleasePageIndex(int pageIndex);
            void ReleasePageIndices(const std::vector<int> &pageIndices);
            void Pick(std::vector<int> &pageIds);

            static constexpr uint64_t TokenHashMultiplier = 1000000007ULL;
            static uint64_t HashTokenPage(const int *tokens, int len);
            void Record(const std::vector<int> &tokens, const std::vector<int> &pages);
            void Query(const std::vector<int> &tokens, std::vector<int> &cachedPageIds);
            // Hashes belong to an immutable, caller-validated query. These
            // methods neither allocate KV nor acquire request page references.
            int PreviewPrefix(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match);
            // Reuse hashes across layers/ranks. A match belongs to this exact
            // immutable query; a stale cache generation falls back to the trie.
            void QueryPrefix(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match,
                             std::vector<int> &cachedPageIds);
            void RecordPrefix(const std::vector<uint64_t> &hashes, const std::vector<int> &pages);
            void RecordPrefix(const std::vector<uint64_t> &hashes, const std::vector<int> &pages, size_t completePages);
            bool PreviewUnreferencedPrefixPages(const PagedPrefixMatch &match, int pages,
                                               std::vector<int> &unreferenced);
            bool PreviewUnreferencedPrefixPages(const PagedPrefixMatch &match, int pages,
                                               std::vector<int> &unreferenced, PagedPrefixPath &path);


            // Materialize free pages in the same order used by allocation.
            // This may evict unreferenced cache entries, but never reserves pages.
            void PreviewUnusedPageIndices(int count, std::vector<int> &pages);
            bool IsCachedPage(int pageIndex, long long generation);
            // Models with bounded companion state register exact restorable
            // boundaries. Prefer reclaiming unused suffixes beyond those
            // boundaries; ordinary paged caches retain their existing LRU.
            void RegisterPrefixCheckpoint(int pageIndex, long long generation);
            void ReleasePrefixCheckpoint(int pageIndex, long long generation);
            struct CacheStatistics {
                size_t capacityPages = 0, freePages = 0, unusedCachedPages = 0;
                uint64_t pressureEvictedPages = 0;
            };
            CacheStatistics CacheStats();

        private:
            uint64_t nextTrieNodeId = 0;
            uint64_t prefixBindingVersion = 0;
            CacheTrieNode *FindPrefixLocked(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match);
            std::set<std::pair<long long, int>> evictableLeaves;
            std::set<std::pair<long long, int>> unrestorableLeaves;
            std::unordered_map<int, int> prefixCheckpoints;
            bool requirePrefixCheckpoints = false;
            int sharedPageCount = 0;
            void UpdateEvictableLeaf(CacheTrieNode *node);
            void TouchTrieNode(CacheTrieNode *node, long long access);
            void RemoveTriePage(int pageIndex);
            void ReleasePageIndexLocked(int pageIndex);
            void PrepareFreePages(int count);
            void ClaimFreePageLocked(int pageIndex);
            void ExtendPageIndicesLocked(std::vector<int> &pages, int total);
            uint64_t pressureEvictedPages = 0;
    };

    PagedCacheManager* AllocatePagedCacheManager(int layerIndex,
        PagedCacheManager::PagedCacheManagerType type,
        const Data &cacheData,
        int pageLen =  -1,
        int maxPages = -1);

    PagedCacheManager* GetPagedCacheManager(int layerIndex);

    void ClearAllPagedCacheManagers();

    void AppendPagedCache(PagedCacheManager &pagedCacheManager, Data &cache, const Data &input);

    // 从batch个pastKey中生成AppendPagedCacheBatch所需要的insertIndexs和insertPositions
    // pastKeys: batch个pastKey的列表，每个元素是一个Data*
    // batch: 批量大小
    // insertIndexs: 是INT32PARAM，长度为(batch), 第i个询问的插入的page id为insertIndexs[i]
    // insertPositions: 是INT32PARAM，长度为(batch), 第i个询问的插入位置为insertPositions[i]
    void GenerateAppendPagedCacheBatchParams(PagedCacheManager &pagedCacheManager,
        const std::vector<Data*> &pastKeys, int batch,
        Data &insertIndexs, Data &insertPositions);

    // insertPositions: 是INT32PARAM，长度为(batch), 第i个询问的插入位置为insertPositions[i]
    void AttentionPaged(const Data &q, const Data &k, const Data &v, Data &output,
        int group, float scale, int attentionType, bool inited = false);

    // 这里一般都是Decode部分，q中所有batch的seqlen都是1
    // kCaches, vCaches: 总的PagedKVCache
    // qSizes: 是INT32PARAM，长度为(batch + 1), 第i个询问位于q的[qSizes[i], qSizes[i+1])范围内
    // pageSizes: 是INT32PARAM，长度为(batch + 1), 第i个询问缓存于pageIndexs[pageSizes[i] : pageSizes[i + 1]]
    // pageIndexs: 是INT32PARAM，长度为所有询问使用的pages数目之和
    // lastPageLens: 是INT32PARAM，长度为(batch), 第i个询问的最后一个page的长度为lastPageLens[i]
    void AttentionPagedBatch(const Data &q, const Data &kCaches, const Data &vCaches,
        const Data &qSizes, const Data &pageSizes, const Data &pageIndexs, const Data &lastPageLens,
        Data &output, int group, float scale, int attentionType, bool inited = false, bool sync = true);

    // 从batch个pastKey中生成AttentionPagedBatch所需要的qSizes, pageSizes, pageIndexs, lastPageLens
    // pastKeys: batch个pastKey的列表，每个元素是一个Data*
    // q: query数据，维度为[num_heads, batch, head_dim]
    // batch: 批量大小
    // qSizes, pageSizes, pageIndexs, lastPageLens: 输出的参数
    // seqLens: 可选，每个batch的seqLen（prefill时使用）。为空时每个batch的seqLen默认为1（decode）
    void GeneratePagedBatchParams(const Data &q, const std::vector<Data*> &pastKeys,
        int batch, Data &qSizes, Data &pageSizes, Data &pageIndexs, Data &lastPageLens,
        const std::vector<int> &seqLens = {}, bool lastPageLensOnDevice = false);
}
