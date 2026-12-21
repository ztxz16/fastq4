#pragma once
#include "core/tensor.h"

namespace q4core::qwen4 {
// Dense aliases pin the source layout. Copies never inherit device-specific storage.
void ShareHeadStorage(const Data &source, Data &view);
bool IsCompactHead(const Data &weight);
bool UseCompactHeadForProjection(const Data &weight);
void RestoreCompactHead(const Data &weight);
void CopyCompactHead(const Data &weight, void *dense);

void UnpackHeadRows(const Data &weight, int first, int count, void *dst);
bool TryCompactVerifyHead(const Data &input, Data &weight, Data &output, bool adaptiveWidth);
}
