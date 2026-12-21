#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

namespace q4core { class Data; }
struct Q4CudaMoeCacheLayer;

// BorrowImmutable permits the backend to read ordinary CPU expert tensors
// and scales until cache release. Registered NUMA weights use their own layout.
enum class Q4CompactHostWeights { Snapshot, BorrowImmutable };
bool Q4CudaPrepareMoeCacheWithBudgets(const Q4CudaMoeCacheLayer *layers, int count,
    const std::function<void()> &registerNumaWeights, bool allowStreaming,
    const std::map<int, uint64_t> &budgets, bool fullyResident, Q4CompactHostWeights hostWeights);
bool Q4CudaCanBorrowHostMoeLayer(const Q4CudaMoeCacheLayer &layer);
// A mounted canonical table must stay readable by graph replay on CPU fallback.
bool Q4CudaMoeCacheBorrowsCompactWeights(q4core::Data *const *weights, int count);

// Decode-only mode selection; the ordinary cache and hybrid capability APIs
// keep their existing meaning. Begin/End bracket a complete sampled token.
bool Q4CudaUseMoeHybrid(q4core::Data **weights, int weightsBatch);
void *Q4CudaBeginMoeDecode(q4core::Data **weights, int weightsBatch, int topk);
// Configure supported GLM TP2 caches before allocating per-device caches.
bool Q4CudaPrepareMoeTensorParallel(q4core::Data **weights, int weightsBatch,
                                       const std::vector<int> &devices);
// Whole experts belong to devices[expert_id % devices.size()]. Configure before
// prefill so both prefill admission and decode use the same ownership.
bool Q4CudaPrepareMoeExpertCache(q4core::Data **weights, int weightsBatch,
                                    const std::vector<int> &devices);
// A supported TP group distributes complete experts across its devices.
// Other formats and zero-cache configurations retain ordinary hybrid execution.
void *Q4CudaBeginMoeDecode(q4core::Data **weights, int weightsBatch, int topk,
                              const std::vector<int> *devices);
void Q4CudaEndMoeDecode(void *state);
// Finish an independently owned cache; concurrent ranks must not iterate peers.
void Q4CudaEndMoeDecodeOnDevice(void *state);
// Join deferred CPU experts before another operation borrows the host pool.
void Q4CudaWaitMoeDecodeCpu(void *state);

// The caller hands off these devices' compute streams before borrowing them.
// A nonempty list includes the current device and bounds every GPU used,
// including fallback. Empty retains ordinary hybrid behavior. Cache admission
// remains independent of temporary expert execution.
bool Q4CudaMergeMOEHybridOnDevices(const q4core::Data &input,
    const q4core::Data &index, const q4core::Data &score, q4core::Data &output,
    q4core::Data **weights, int weightsBatch, int layer,
    const std::vector<int> &devices, const std::function<void()> &launchParallel);

// Set before allocating device caches. Main and draft groups share the model's
// configured per-device budget instead of each allocating the entire budget.
bool Q4CudaSetMoeCacheBudgetFraction(q4core::Data **weights, int count, double fraction);

// Link independently budgeted storage groups belonging to one model step.
// Begin/End on any member advances all live members, including graph users.
bool Q4CudaLinkMoeCacheGroups(const std::vector<const q4core::Data *> &keys);

// Attribute small-batch routes without changing cache or scheduling decisions.
// Scopes are thread-local and nest across model callbacks.
enum class Q4MoeRoutePhase { Unspecified = -1, Decode, Verify, Draft, SmallPrefill };
Q4MoeRoutePhase Q4CudaSetMoeRoutePhase(Q4MoeRoutePhase phase);
class Q4CudaMoeRouteScope {
    Q4MoeRoutePhase previous;
public:
    explicit Q4CudaMoeRouteScope(Q4MoeRoutePhase phase)
        : previous(Q4CudaSetMoeRoutePhase(phase)) {}
    ~Q4CudaMoeRouteScope() { Q4CudaSetMoeRoutePhase(previous); }
    Q4CudaMoeRouteScope(const Q4CudaMoeRouteScope &) = delete;
    Q4CudaMoeRouteScope &operator=(const Q4CudaMoeRouteScope &) = delete;
};
