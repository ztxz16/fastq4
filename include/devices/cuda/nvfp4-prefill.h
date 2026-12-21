#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4core { class Data; }

// Convert a host expert before its first device allocation.
bool Q4CudaPackSm70Nvfp4Expert(q4core::Data &weight, const std::string &modelType,
                                   const std::string &name, int device);
bool Q4CudaPackSm70Nvfp4Expert(q4core::Data &weight, const std::string &modelType,
                                   const std::string &name, const std::vector<int> &devices);

// Run the row-major block-16 linear without changing the expert table's weight layout.
bool Q4CudaHalfExpertLinearNVFP4Block16(const q4core::Data &input, const q4core::Data &weight,
                                        q4core::Data &output);

struct Q4Nvfp4ScaleRun {
    int endRow;
    float scale;
};
using Q4Nvfp4ScaleRuns = std::vector<Q4Nvfp4ScaleRun>;
using Q4Nvfp4PrefillPlan = std::unordered_map<const q4core::Data *, Q4Nvfp4ScaleRuns>;

class Q4CompactMarlinCache;
std::shared_ptr<Q4CompactMarlinCache> Q4CreateCompactMarlinCache();
bool Q4CudaCompactMarlinLinear(Q4CompactMarlinCache &cache, const Q4Nvfp4PrefillPlan &plan,
        const q4core::Data &weight, const void *input, void *output, int rows, int columns, int inner);

// The original layout can be converted in place; compact BF16 keeps a second
// copy for decode. Callers supply their default when the shared switch is unset.
bool Q4CudaNvfp4MarlinEnabled(bool defaultEnabled);
void Q4CudaPlanNvfp4Prefill(Q4Nvfp4PrefillPlan &plan, const q4core::Data &weight);

// Forward-local compact NVFP4 policy. Nested target verification restores the
// draft's policy on return. Equal-length prompts share each unpacked panel.
class Q4CudaNvfp4Scope {
    const Q4CudaNvfp4Scope *previous;
public:
    const Q4Nvfp4PrefillPlan &plan;
    const bool batched;
    // Verifier cohorts use two or three rows. Keep the existing public field offsets.
    const unsigned char verifyRows;
    const int promptRows;
    Q4CompactMarlinCache *const marlin;

    explicit Q4CudaNvfp4Scope(const Q4Nvfp4PrefillPlan &plan, bool batched = false,
                                   int promptRows = 0, Q4CompactMarlinCache *marlin = nullptr);
    Q4CudaNvfp4Scope(const Q4Nvfp4PrefillPlan &plan, bool batched, int promptRows,
                          Q4CompactMarlinCache *marlin, int verifyRows);
    ~Q4CudaNvfp4Scope();
    static bool IsBatched();
    Q4CudaNvfp4Scope(const Q4CudaNvfp4Scope &) = delete;
    Q4CudaNvfp4Scope &operator=(const Q4CudaNvfp4Scope &) = delete;
};
