#ifndef FASTQ4_CUDA_TOKEN_CONSTRAINT_H
#define FASTQ4_CUDA_TOKEN_CONSTRAINT_H
#include "token_constraint.h"
#include <memory>

// Batch configuration runs outside capture. Finish the stream before using
// the synchronous prepare API again. Mask and advance are capture-safe.
// Null programs represent unrestricted rows. IDs are float because
// the embedding/sampling graph uses the exact integer range below 2^24.
std::shared_ptr<void> Q4CudaCreateTokenConstraintBatch(int capacity, int steps);
// Reserve once per serving device before admitting private PD receives.
void Q4CudaReserveTokenConstraintPrograms(void *batch);
// Warm an immutable grammar on the current device without changing any live row.
std::shared_ptr<void> Q4CudaPreloadTokenConstraintProgram(
    const std::shared_ptr<const q4core::TokenConstraintProgram> &program);
void Q4CudaPrepareTokenConstraintBatch(void *batch,
    const std::vector<std::shared_ptr<const q4core::TokenConstraintProgram>> &programs,
    const std::vector<int> &states, int vocab);
// Decode tickets own the pinned upload buffers until their sampler readback completes.
void Q4CudaInitTokenConstraintUploads(void *batch);
void Q4CudaUpdateTokenConstraintRows(void *batch, int slot,
    const std::vector<std::shared_ptr<const q4core::TokenConstraintProgram>> &programs,
    const std::vector<int> &states, const std::vector<char> &retain, int vocab);
// Release program references displaced by this upload after its stream completes.
void Q4CudaReleaseTokenConstraintUpload(void *batch, int slot);
void Q4CudaTokenConstraintMask(void *batch, int step, uint32_t *mask);
// Snapshot the cursor after the accepted proposals and the emitted correction/bonus.
// Rows refer to the previous proposal layout; the destination is in live request order.
bool Q4CudaStageAcceptedConstraintRows(void *batch, const std::vector<int> &sourceRows,
    const int *prefix, const int *output, int width);
bool Q4CudaBindContinuedConstraints(void *batch,
    const std::vector<std::shared_ptr<const q4core::TokenConstraintProgram>> &programs,
    const std::vector<int> &initialStates, const std::vector<int> &sourceRows, int vocab);
void Q4CudaSealContinuedConstraints(void *batch);
// Invalid branches use a safe embedding ID until the final step reports -1.
void Q4CudaTokenConstraintAdvance(void *batch, int step, float *tokens, bool finalStep = false);
void Q4CudaTokenConstraintApply(void *batch, float *logits, int steps);
void Q4CudaTokenConstraintApplySpan(void *batch, float *logits, int steps, int first, int rows);
// Continuous decode uses one private cursor per row, including captured
// padded batches. Invalid IDs remain visible to the host, but embeddings get 0.
void Q4CudaTokenConstraintApplyRows(void *batch, float *logits, int rows);
void Q4CudaTokenConstraintAdvanceInPlace(void *batch, int *tokens,
                                           float *embeddingTokens, int rows);

#endif
