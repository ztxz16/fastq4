#pragma once

#include <cstddef>
#include <functional>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace q4core {
#include <fastllm_runtime/memory/workspace_api.inc>

// Only the scheduler thread inside its request cleanup handler can
// unwind a failed eager allocation. Worker threads retain fatal semantics.
class RequestWorkspaceScope {
    inline static thread_local bool active = false;
    bool previous;
public:
    explicit RequestWorkspaceScope(bool enable) : previous(active) { active = enable; }
    ~RequestWorkspaceScope() { active = previous; }
    static bool Enabled() { return active; }
    RequestWorkspaceScope(const RequestWorkspaceScope &) = delete;
    RequestWorkspaceScope &operator=(const RequestWorkspaceScope &) = delete;
};
}
