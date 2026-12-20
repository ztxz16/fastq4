#pragma once

namespace fastllm {
    inline void AdvancePLEHistory(int current, int eos, int &previous1, int &previous2) {
        previous2 = current == eos ? eos : previous1;
        previous1 = current;
    }
}
