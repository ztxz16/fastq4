#pragma once

#include "gguf.h"

// CPU mirrors of the hybrid CUDA expert dots. Only accepts symmetric
// Q8_1 activations in [-127, 127]. Unsupported targets return nullptr.
mul_mat_t GetIQ32Function(ggml_type type, int rows);
