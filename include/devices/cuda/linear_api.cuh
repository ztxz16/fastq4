#pragma once

#include "cuda_common.cuh"

extern "C" {
bool Q4CudaGptqMarlinRepack(const uint32_t *b_q_weight, uint32_t *out,
                                 int size_k, int size_n);
bool Q4CudaGptqMarlinRepackStream(const uint32_t *b_q_weight, uint32_t *out,
                                       int size_k, int size_n, void *stream);
bool Q4CudaGptqMarlinRepackBits(const uint32_t *b_q_weight, uint32_t *out,
                                     int size_k, int size_n, int num_bits);
bool Q4CudaGptqMarlinRepackBitsStream(const uint32_t *b_q_weight, uint32_t *out,
                                           int size_k, int size_n, int num_bits,
                                           void *stream);
bool Q4CudaMarlinHalfInt4Gemm(const void *a, const uint32_t *b_q_weight,
                                   const void *b_scales, const uint32_t *b_zeros,
                                   void *c, int size_m, int size_n, int size_k,
                                   int group_size, int *workspace);
// SM75+ weight-only FP8 Marlin (W8A16), for small-batch / MTP verify (n<=8).
// Returns false to fall back to native FP8 GEMV.
bool Q4CudaMarlinHalfFP8Gemm(const void *a, const uint32_t *b_q_weight,
                                  const void *b_scales, void *c,
                                  int size_m, int size_n, int size_k,
                                  int group_size, int *workspace);
// SM80+ BF16 / E4M3 / E8M0 block-32; preserves generic row-major weights.
bool Q4CudaMarlinBFloat16MXFP8Gemm(const void *a, const uint32_t *weight,
    const uint8_t *scales, void *c, int rows, int columns, int inner, int *workspace);
// Small-M MXFP8 partial dot products, with FP32 output and no BF16 rounding.
bool Q4CudaMarlinBFloat16MXFP8GemmToFloat(const void *a, const uint32_t *weight,
    const uint8_t *scales, float *c, int rows, int columns, int inner, int *workspace);
bool Q4CudaTryMarlinBFloat16MatMulFP8E4M3ToFloat(const void *input,
    q4core::Data &weight, float *output, int rows, int inner, int columns);
bool Q4CudaTryMarlinBFloat16MatMulFP8E4M3(const void *input,
    q4core::Data &weight, void *output, int rows, int inner, int columns);
// SM120 W8A8 MXFP8 linear: FP8 E4M3 weights with exact block-32 UE8M0
// scales, BF16 input/output.  The implementation is optional and returns
// false when the current device or weight layout is unsupported.
void Q4CudaReleaseMxfp8CutlassCache(const q4core::Data *weight);
bool Q4CudaTryMxfp8QuantizedLinear(const q4core::Data &input,
    q4core::Data &weight, q4core::Data &output);
bool Q4CudaTryMxfp8WoA(const q4core::Data &input,
    const q4core::Data &weight, int groups, int rank, q4core::Data &output);
// SM75+ weight-only NVFP4 Marlin (W4A16, group size 16).  SM75 selects the
// two-stage Turing specialization; SM80+ selects the four-stage kernel.
// Small-batch residual epilogue: same Marlin FP32 reduction, no temporary output.
bool Q4CudaMarlinNVFP4AddSupported(int size_n, int size_k);
bool Q4CudaMarlinHalfNVFP4Add(const void *a, const uint32_t *b_q_weight,
                                const void *b_scales, const float *global_scale,
                                void *c, int size_m, int size_n, int size_k,
                                int *workspace, void *c_tmp);
bool Q4CudaMarlinHalfNVFP4Gemm(const void *a,
                                    const uint32_t *b_q_weight,
                                    const void *b_scales,
                                    const float *global_scale, void *c,
                                    int size_m, int size_n, int size_k,
                                    int *workspace, void *c_tmp);
bool Q4CudaMarlinNVFP4Supported(int size_n, int size_k);
// Exclusive disk-expert cache use: reversible, equal-size block32/E8M0 repack.
// IsRepacked marks this layout only for NVFP4_BLOCK_32_E8M0. No extra persistent
// allocation is attached to the weight; its cache record remains the owner.
bool Q4CudaSetDiskMxfp4MarlinLayout(q4core::Data &weight, bool enable);
// Restores the native layout before returning false (including unsafe FP16
// operand ranges). Repacking happens only after validating the BF16 input.
bool Q4CudaTryDiskMxfp4Marlin(const void *input, q4core::Data &weight,
    void *output, int rows);
bool Q4CudaDiskMxfp4Enabled(const q4core::Data &weight);
// Process-start opt-in for measured SM75 M=1..8 shapes. Also used by the
// single-row dispatcher so its GEMV shortcut cannot bypass the tuned GEMM.
bool Q4CudaMarlinNVFP4DecodeTuneEnabled(int size_m, int size_n, int size_k,
                                          bool swiglu);
bool Q4CudaMarlinNVFP4SwigluSupported(int size_n, int size_k);
bool Q4CudaMarlinHalfNVFP4Swiglu(const void *a, const uint32_t *b_q_weight,
    const void *b_scales, const float *global_scale, void *c,
    int size_m, int size_n, int size_k, int *workspace, void *c_tmp);
bool Q4CudaHasFp8MarlinLayout(const q4core::Data &weight);
// Initialization of bias-free weights only, before use by other streams.
bool Q4CudaPrepareFp8MarlinLayout(q4core::Data &weight);
// Prepare and execute bias-free projections whose output requires the BF16 exponent range.
bool Q4CudaPrepareFp8MarlinWideLinear(q4core::Data &weight);
bool Q4CudaMarlinFp8WideLinear(const q4core::Data &input, q4core::Data &weight, q4core::Data &output);
bool Q4CudaTryMarlinHalfMatMulFloatFP8E4M3(const q4core::Data &input,
                                                q4core::Data &weight,
                                                const q4core::Data &bias,
                                                 q4core::Data &output,
                                                 int n, int m, int k);
bool Q4CudaHasNVFP4MarlinLayout(const q4core::Data &weight);
bool Q4CudaTryMarlinHalfMatMulFloatNVFP4Block16(
        const q4core::Data &input, q4core::Data &weight,
        const q4core::Data &bias, q4core::Data &output,
        int n, int m, int k);

bool Q4CudaMatMulFloatInt8(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatInt4(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatInt4NoZero(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatInt4Group(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
// Materialize the persistent device-specific INT4_GROUP representation without
// running a GEMM. Returns false when the current device/shape needs the generic
// fallback and therefore must retain the original weight and host metadata.
bool Q4CudaPrepareInt4GroupWeight(q4core::Data &weight);
bool Q4CudaMatMulFloatInt4Group32(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloat32(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloat16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulBFloat16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatFP8E4M3(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
// The half panel uses the same 1/256 weight convention as the W8A16 Linear GEMM.
bool Q4CudaCanUnpackBlockFp8LinearWeight(const q4core::Data &weight);
float *Q4CudaBlockFp8Scales(q4core::Data &weight);
void Q4CudaUnpackBlockFp8LinearWeight(q4core::Data &weight, int firstRow, int rows, void *halfPanel);
bool Q4CudaQuantizeLinearWeightFP8E4M3Block128(
    const q4core::Data &input, q4core::Data &output);
// Requires dense, unrepacked weights on a single CUDA device.
// Supports FP16/BF16, per-row FP8, INT4/INT4_NOZERO/INT4_GROUP, and contiguous
// GGUF weights with a CUDA FP16 decoder. GGUF conversion uses bounded staging.
// INT4 uses FP16 dequantization semantics, with FP16 group metadata for INT4_GROUP.
// Empty selection quantizes all rows; nonempty selection preserves its row order.
bool Q4CudaQuantizeLinearWeightNVFP4Block16Rows(
        const q4core::Data &input, q4core::Data &output,
        const std::vector<int> &selectedRows);

bool Q4CudaQuantizeLinearWeightNVFP4Block16(
    const q4core::Data &input, q4core::Data &output);
// Check the concrete GGUF layout before NUMA prefill streams it to CUDA.
bool Q4CudaGGUFPrefillSupported(q4core::DataType inputType, int weightType);

bool Q4CudaMatMulFloatGGUF(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaFloatMergeMOEGGUFBatch1(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                        q4core::Data **gateups, q4core::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter);
bool Q4CudaMatMulFloatFP8E4M3Block128(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatFP8E4M3PerChannel(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatNVFP4(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatNVFP4Block16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaMatMulFloatNVFP4Block16E8M0(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);

bool Q4CudaHalfMatMulFloat32(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);

enum Q4CudaLinearFp16Path {
    FASTQ4_CUDA_LINEAR_FP16_PATH_AUTO = 0,
    FASTQ4_CUDA_LINEAR_FP16_PATH_NATIVE = 1,
    FASTQ4_CUDA_LINEAR_FP16_PATH_CUBLAS = 2,
};
// AUTO keeps B1-B7 on the native kernels, uses the verified Qwen3.6 B8 GDN
// specialization for 5120x48 without bias, and retains cuBLAS otherwise.
// Exposed so correctness tests can verify the production dispatch policy.
Q4CudaLinearFp16Path Q4CudaResolveLinearFp16AutoPath(int n, int m, int k, bool addTo, bool hasBias);
// Explicit path selection is intended for correctness tests and benchmarks.
// Production callers should use AUTO through Q4CudaHalfMatMulFloat16.
// NATIVE supports one to eight rows; CUBLAS bypasses AUTO dispatch.
bool Q4CudaHalfMatMulFloat16WithPath(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k, bool addTo, bool allowRouterSpecialization, Q4CudaLinearFp16Path path);
bool Q4CudaHalfMatMulFloat16WithRouterSpecialization(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k, bool addTo, bool allowRouterSpecialization);
bool Q4CudaHalfMatMulFloat16AddToNoBias(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulBFloat16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatInt8(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMergeMOEInt8Batch1Indexed(const q4core::Data &input,
                                              q4core::Data &scratch,
                                              q4core::Data &output,
                                              q4core::Data **weights,
                                              int weightsBatch,
                                              const int32_t *indices,
                                              const float *scores,
                                              int topk);
bool Q4CudaHalfMatMulFloatInt4Group(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatInt4Group32(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMergeMOEInt4GroupBatch1Indexed(const q4core::Data &input,
                                                   q4core::Data &scratch,
                                                   q4core::Data &output,
                                                   q4core::Data **weights,
                                                   int weightsBatch,
                                                   const int32_t *indices,
                                                   const float *scores,
                                                   int topk);
bool Q4CudaHalfMergeMOEInt4GroupSmallBatchIndexed(const q4core::Data &input,
                                                       q4core::Data &scratch,
                                                       q4core::Data &output,
                                                       q4core::Data **weights,
                                                       int weightsBatch,
                                                       const int32_t *indices,
                                                       const float *scores,
                                                       int batch,
                                                       int topk);

bool Q4CudaHalfMatMulFloatInt4Group128(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatInt4NoZero(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatFP8E4M3(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
void Q4CudaFP8E4M3EnsureScalesAndBiasOnDevice(q4core::Data &weight, const q4core::Data &bias, int k);
bool Q4CudaHalfMatMulFloatFP8E4M3Swiglu(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatFP8E4M3AddTo(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool Q4CudaFloat32MergeMOEBFloat16Indexed(
    const q4core::Data &input, const q4core::Data &index, const q4core::Data &score,
    q4core::Data &gate, q4core::Data &middle, q4core::Data &parts, q4core::Data &output,
    q4core::Data **weights, int weightsBatch);

bool Q4CudaRegisterMoeFp8ExpertTableFromPacked(q4core::Data **weights, int weightsBatch, int hidden, int inter,
                                                    void *packedGateWeights, void *packedGateScales,
                                                    void *packedDownWeights, void *packedDownScales,
                                                    int gateBlockM, int gateBlockK, int downBlockM, int downBlockK);
bool Q4CudaHalfMergeMOEFP8E4M3Batch1(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                          q4core::Data **gateups, q4core::Data **downs, const float *scores,
                                          bool scoresOnCuda, int topk, int hidden, int inter);
bool Q4CudaHalfMergeMOEFP8E4M3Batch1Indexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                 q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                 const float *scores, int topk, int hidden, int inter,
                                                 bool allowWarpSpecialization = true);
bool Q4CudaHalfMergeMOEFP8E4M3Block128Batch1Indexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                         q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int topk, int hidden, int inter);
bool Q4CudaHalfFusedMOEFP8E4M3(const q4core::Data &input, q4core::Data &gate, q4core::Data &up,
                                    q4core::Data &down, const q4core::Data &index, const q4core::Data &score,
                                    q4core::Data &w1, q4core::Data &output,
                                    int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
                                    bool allowWarpSpecialization = true);
bool Q4CudaHalfFusedMOEFP8E4M3Block128(const q4core::Data &input, q4core::Data &gate, q4core::Data &up,
                                            q4core::Data &down, const q4core::Data &index, const q4core::Data &score,
                                            q4core::Data &w1, q4core::Data &output,
                                            int batch, int topk, int hidden, int inter, int experts, float swigluLimit);
bool Q4CudaHalfMergeMOEFP8E4M3SmallBatchIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                     q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int batch, int topk, int hidden, int inter);
bool Q4CudaHalfMergeMOEFP8E4M3GroupedIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &w2, q4core::Data &output,
                                                  q4core::Data **weights, int weightsBatch,
                                                  const int *routeRows, const float *routeScales,
                                                  const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                  int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool Q4CudaHalfMergeMOENVFP4Batch1(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                        q4core::Data **gateups, q4core::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter);
bool Q4CudaHalfMergeMOENVFP4Batch1Indexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                               q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                               const float *scores, int topk, int hidden, int inter);
bool Q4CudaHalfMergeMOENVFP4Batch1IndexedSharedFP8(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                        q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                        const float *scores, float sharedScale,
                                                        int topk, int hidden, int inter);
bool Q4CudaHalfMergeMOENVFP4SmallBatchIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                   q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int batch, int topk, int hidden, int inter);
bool Q4CudaHalfMergeMOENVFP4GroupedIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &w2, q4core::Data &output,
                                                q4core::Data **weights, int weightsBatch,
                                                const int *routeRows, const float *routeScales,
                                                const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool Q4CudaHalfMatMulFloatFP8E4M3Block128(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatFP8E4M3PerChannel(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatFP8E4M3Block128Swiglu(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatFP8E4M3Block128AddTo(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool Q4CudaHalfMatMulFloatNVFP4(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatNVFP4Block16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulFloatNVFP4Block16E8M0(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMatMulGGUF(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaFloatMatMulGGUFMMQ(const void *input, const void *weight,
                                void *output, int weight_type,
                                int n, int m, int k, void *stream);
bool Q4CudaHalfMatMulGGUFMMQ(const void *input, const void *weight,
                                 void *output, int ggmlType,
                                 int n, int m, int k, void *stream);
bool Q4CudaBFloat16MatMulGGUFMMQ(const void *input, const void *weight,
                                     void *output, int ggmlType,
                                     int n, int m, int k, void *stream);
bool Q4CudaHalfMatMulGGUFMMVQ(const void *input, const void *weight,
                                  void *output, int ggmlType,
                                  int n, int m, int k, void *stream);
bool Q4CudaBFloat16MatMulGGUFMMVQ(const void *input, const void *weight,
                                      void *output, int ggmlType,
                                      int n, int m, int k, void *stream);
bool Q4CudaFloatMatMulGGUFMMVQ(const void *input, const void *weight,
                                   void *output, int ggmlType,
                                   int n, int m, int k, void *stream);
bool Q4CudaHalfGgufGateUpSiluMulMMVQ(
        const void *input, const void *gateWeight, const void *upWeight,
        void *output, int ggmlType, int n, int m, int k, void *stream);
bool Q4CudaHalfGgufGateUpSiluMul(const q4core::Data &input,
                                     q4core::Data &gateWeight,
                                     q4core::Data &upWeight,
                                     q4core::Data &output,
                                     int n, int m, int k);
bool Q4CudaHalfGgufMergedGateUpSiluMul(
        const q4core::Data &input, q4core::Data &weight,
        q4core::Data &output, int n, int m, int k);
bool Q4CudaHalfMergeMOEGGUFBatch1(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                       q4core::Data **gateups, q4core::Data **downs, const float *scores,
                                       bool scoresOnCuda, int topk, int hidden, int inter);

// Gather a single K=256 embedding row and multiply directly into a preallocated BF16 output.
// Write a BF16 projection into a column range of an already peer-accessible device buffer.
bool Q4CudaBFloat16MatMulBFloat16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
// Hopper BF16 Indexer, K=4096 and Q/K/score widths 2048/128/16. Wq owns the
// packed allocation; Wk/weights borrow its trailing rows. Shapes and separate
// Linear remain valid. Pack once before graph warmup; keep weights immutable
// and Wq alive while the slices are used. Unsupported layouts return false.
bool Q4CudaPackIndexerWeights(q4core::Data &wq, q4core::Data &wk, q4core::Data &weights);
// Project all three outputs, preserving BF16 rounding before weights scaling.
// Scratch may alias a later operator's output, but not input or these outputs.
// Supports 1..256 rows; unsupported inputs return false without writing outputs.
bool Q4CudaIndexerProjection(const q4core::Data &input,
    const q4core::Data &wq, const q4core::Data &wk, const q4core::Data &weights,
    q4core::Data &query, q4core::Data &key, q4core::Data &scores, q4core::Data &scratch,
    const q4core::Data *kNormWeight = nullptr, const q4core::Data *kNormBias = nullptr,
    const q4core::Data *positions = nullptr, int rotaryDim = 0, float theta = 0.0f,
    bool *fusedNormRope = nullptr);
bool Q4CudaBFloat16MatMulInt4Group32(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFloat32(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFloat16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFP8E4M3(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulNVFP4(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFP8E4M3Swiglu(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFP8E4M3AddTo(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool Q4CudaBFloat16MergeMOEFP8E4M3Batch1(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                              q4core::Data **gateups, q4core::Data **downs, const float *scores,
                                              bool scoresOnCuda, int topk, int hidden, int inter);
bool Q4CudaBFloat16MergeMOEFP8E4M3Batch1Indexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                     q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int topk, int hidden, int inter,
                                                     bool allowWarpSpecialization = true);
bool Q4CudaBFloat16MergeMOEFP8E4M3Block128Batch1Indexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                             q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                             const float *scores, int topk, int hidden, int inter);
bool Q4CudaBFloat16FusedMOEFP8E4M3(const q4core::Data &input, q4core::Data &gate, q4core::Data &up,
                                        q4core::Data &down, const q4core::Data &index, const q4core::Data &score,
                                        q4core::Data &w1, q4core::Data &output,
                                        int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
                                        bool allowWarpSpecialization = true);
bool Q4CudaBFloat16FusedMOEFP8E4M3Block128(const q4core::Data &input, q4core::Data &gate, q4core::Data &up,
                                                q4core::Data &down, const q4core::Data &index, const q4core::Data &score,
                                                q4core::Data &w1, q4core::Data &output,
                                                int batch, int topk, int hidden, int inter, int experts, float swigluLimit);
bool Q4CudaBFloat16MergeMOEFP8E4M3SmallBatchIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                         q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int batch, int topk, int hidden, int inter);
bool Q4CudaBFloat16MergeMOEFP8E4M3GroupedIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &w2, q4core::Data &output,
                                                      q4core::Data **weights, int weightsBatch,
                                                      const int *routeRows, const float *routeScales,
                                                      const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                      int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool Q4CudaBFloat16MergeMOENVFP4Batch1(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                            q4core::Data **gateups, q4core::Data **downs, const float *scores,
                                            bool scoresOnCuda, int topk, int hidden, int inter);
bool Q4CudaBFloat16MergeMOENVFP4Batch1Indexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                   q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int topk, int hidden, int inter);
bool Q4CudaHalfMergeMOENVFP4Batch1ExpertParallel(const q4core::Data &input, q4core::Data &w1,
                                                      q4core::Data &output, q4core::Data **weights,
                                                      int weightsBatch, const int32_t *globalIndices,
                                                      const float *scores, int topk,
                                                      int ownerRank, int ownerCount);
bool Q4CudaBFloat16MergeMOENVFP4Batch1ExpertParallel(const q4core::Data &input, q4core::Data &w1,
                                                           q4core::Data &output, q4core::Data **weights,
                                                           int weightsBatch, const int32_t *globalIndices,
                                                           const float *scores, int topk,
                                                           int ownerRank, int ownerCount);
bool Q4CudaHalfMergeMOEVllmMarlinBatch1ExpertParallel(
        const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
        q4core::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount);
bool Q4CudaBFloat16MergeMOEVllmMarlinBatch1ExpertParallel(
        const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
        q4core::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount,
        bool deepSeekV41 = false, float swigluLimit = 0.0f,
        const q4core::Data *prequantizedInput = nullptr);

// Optional verification epilogue: preserve routed/shared BF16 rounding,
// then write the BF16 input of the existing rank reduction. Returns false
// before arithmetic for unsupported shapes; the caller retains ordinary join.
bool Q4CudaV41MarlinExpertParallelShared(
        const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
        q4core::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount,
        float swigluLimit,
        const q4core::Data *prequantizedInput,
        const q4core::Data &sharedPartial, q4core::Data &joinedOutput, int parallelJoinLayer);
int Q4CudaNvfp4ExpertShardAlignment(const std::vector<int> &devices);
bool Q4CudaPrepareNVFP4E4M3Moe(q4core::Data **weights, int weightsBatch);
void Q4CudaReleaseMergeMOEVllmMarlinCache(const q4core::Data *layerKey);
// Read-only readiness check: no repacking or allocation during graph capture.
bool Q4CudaV41MarlinGraphReady(const q4core::Data *layerKey, int rows,
        const q4core::Data *prequantizedInput = nullptr);
// Resident backend admission, independent of checkpoint bit width. Unknown
// backends and CPU routing fallbacks must not enter a GPU MoE graph.
bool Q4CudaExl3MoeGraphReady(const q4core::Data *key, int rows, int topk);
bool Q4CudaV41MoeGraphReady(const q4core::Data *layerKey, int rows, int topk,
        const q4core::Data *prequantizedInput = nullptr);
bool Q4CudaBFloat16MergeMOENVFP4Batch1IndexedSharedFP8(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                            q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                            const float *scores, float sharedScale,
                                                            int topk, int hidden, int inter);
bool Q4CudaBFloat16MergeMOENVFP4SmallBatchIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                                       q4core::Data **weights, int weightsBatch, const int32_t *indices,
                                                       const float *scores, int batch, int topk, int hidden, int inter);
bool Q4CudaBFloat16MergeMOENVFP4GroupedIndexed(const q4core::Data &input, q4core::Data &w1, q4core::Data &w2, q4core::Data &output,
                                                    q4core::Data **weights, int weightsBatch,
                                                    const int *routeRows, const float *routeScales,
                                                    const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                    int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool Q4CudaBFloat16MatMulFP8E4M3Block128(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFP8E4M3Block128ToFloat(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFP8E4M3PerChannel(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFP8E4M3Block128Swiglu(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulFP8E4M3Block128AddTo(const q4core::Data &input, q4core::Data &weight, q4core::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3PerChannel(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassCanLinearFP8E4M3Block128(const q4core::Data &weight, q4core::DataType actType, int n, int m, int k);
bool Q4CudaCutlassAcquireFp8InputScratch(int rows, int cols, void **quantOut, float **scalesOut);
bool Q4CudaCutlassLinearFP8E4M3Block128FromPreQuant(const void *quantInput, const float *inputScales, q4core::Data &weight, q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128Multi(const q4core::Data &input, q4core::Data *const *weights, q4core::Data *const *outputs, int count, const std::function<void()> &afterQuantize = {}, const std::function<void(int)> &afterEach = {});
bool Q4CudaCutlassLinearFP8E4M3Block128Add(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128FromRMSNorm(const q4core::Data &input, q4core::Data &normWeight, float eps, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128FromRMSNormMaterialize(
        const q4core::Data &input, q4core::Data &normWeight, float eps,
        q4core::Data &normOutput,
        q4core::Data &weight, const q4core::Data &bias,
        q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128FromGdnOutputGate(
        const q4core::Data &headMajorInput, q4core::Data &normWeight,
        const q4core::Data &combinedGateInput,
        int batch, int seqLen, int gateOffset, int gateHeads, float eps,
        q4core::Data &weight, const q4core::Data &bias,
        q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128FromGdnOutputGateAdd(
        const q4core::Data &headMajorInput, q4core::Data &normWeight,
        const q4core::Data &combinedGateInput,
        int batch, int seqLen, int gateOffset, int gateHeads, float eps,
        q4core::Data &weight, const q4core::Data &bias,
        q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128FromSwigluAvailable();
bool Q4CudaCutlassLinearFP8E4M3Block128FromSwiglu(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaCutlassLinearFP8E4M3Block128FromSwigluAdd(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulNVFP4Block16(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulNVFP4Block16E8M0(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MatMulGGUF(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
bool Q4CudaBFloat16MergeMOEGGUFBatch1(const q4core::Data &input, q4core::Data &w1, q4core::Data &output,
                                           q4core::Data **gateups, q4core::Data **downs, const float *scores,
                                           bool scoresOnCuda, int topk, int hidden, int inter);

bool Q4CudaHalfMatMulFloat16Swiglu(const q4core::Data &input, q4core::Data &weight, const q4core::Data &bias, q4core::Data &output, int n, int m, int k);
}
