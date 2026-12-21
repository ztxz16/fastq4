#pragma once

namespace q4core {
// Restrict the optional GGUF prefill fast path to the Qwen4 forward scope.
inline thread_local bool qwen4ForwardActive = false;
class Qwen4ForwardScope {
    bool previous = qwen4ForwardActive;
public:
    Qwen4ForwardScope() { qwen4ForwardActive = true; }
    ~Qwen4ForwardScope() { qwen4ForwardActive = previous; }
    Qwen4ForwardScope(const Qwen4ForwardScope &) = delete;
    Qwen4ForwardScope &operator=(const Qwen4ForwardScope &) = delete;
};
} // namespace q4core
