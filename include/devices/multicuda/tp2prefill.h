#ifndef FASTQ4_TP2_PREFILL_H
#define FASTQ4_TP2_PREFILL_H
namespace q4core {
class Data;
}
bool Q4CanUseTP2WHT6AllReduceAdd(int count, int dataType, int deviceId);
// FASTQ4_TP2_WHT6_ALLREDUCE=1; default off, SM80/86 only.
// Opt-in lossy WHT6 transport for large eager FP16 TP=2 contributions.
// Both ranks retain the same uncompressed residual and add it after reduction.
// Returns false without changing tensors if the path is not applicable.
bool Q4TryTP2WHT6AllReduceAdd(const q4core::Data &partial, q4core::Data &residual, int deviceId);
// FASTQ4_TP2_MLP_OVERLAP=1; default off, independent of the WHT6 flag.
// Opt-in eager SM80/86 MLP pipeline, 2048 tokens split into four 512-token chunks.
// Requires Marlin FP8 weights. Uses WHT6 when enabled, otherwise native NCCL FP16.
// False means ineligible with no work submitted; execution errors never fall back.
bool Q4TryTP2MlpOverlap(const q4core::Data &input, q4core::Data &gateUp,
                             const q4core::Data &gateUpBias, q4core::Data &down,
                             const q4core::Data &downBias, q4core::Data &residual, int deviceId);
#endif
