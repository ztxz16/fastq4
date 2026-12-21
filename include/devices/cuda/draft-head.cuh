#pragma once

namespace q4core {
class Data;
}

// Optional SM12x draft-only W8A8 head. Target weights stay BF16; logits are FP32.
// Defaults on when eligible; FASTQ4_DSPARK_FP8_HEAD=0 restores the original head.
// Unsupported layouts/backends and graph capture return false without launching.
extern "C" bool Q4CudaTryFp8DraftHead(const q4core::Data &input,
    const q4core::Data &weight, q4core::Data &output);
