#ifndef FASTQ4_CUDA_VISION_H
#define FASTQ4_CUDA_VISION_H
#include "core/tensor.h"

// Dense, bias-free vision TP partial projection. Both operands use the
// same floating type; accumulation and output remain FP32 until reduction.
bool Q4CudaVisionLinearFloat32(const q4core::Data &input,
                                    const q4core::Data &weight,
                                    q4core::Data &output);
// Convert a reduced vision projection with the round-to-nearest-even mode
// used by native half GEMV and tensor-core GEMM outputs. Generic ToDataType
// intentionally truncates toward zero and is not equivalent to this epilogue.
bool Q4CudaVisionFloat32ToHalf(const q4core::Data &input,
                                  q4core::Data &output);
void Q4CudaVisionPackPixels(q4core::Data &rgb, q4core::Data &pixels, int device,
                                 int frames, int gridH, int gridW, int patch, int time, int merge,
                                 const std::vector<float> &mean, const std::vector<float> &stddev);
void Q4CudaVisionProjectionResidual(const q4core::Data &partial, const q4core::Data &bias,
                                         q4core::Data &residual, bool mlp);
bool Q4CudaVisionAddPosition(q4core::Data &hidden, q4core::Data &weight,
                                  int side, int h, int w, int merge);
// Bound Q/K/V staging by head-token pairs; each spatial frame still attends in full.
constexpr int Q4VisionAttentionHeadRows = 65536;
// Rotate packed Q/K in two spatial axes and run full bidirectional attention.
bool Q4CudaVisionAttention(q4core::Data &qkv, q4core::Data &positionH,
                                q4core::Data &positionW, q4core::Data &angles,
                                int frames, int heads, int dim, q4core::Data &output);
#endif
