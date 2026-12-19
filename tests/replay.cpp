#include "engine.h"
#include "memory.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <unistd.h>

size_t fastq4ExternalBorrows();

int main(int argc, char **argv) {
    assert(argc == 2);
    // Different input lengths, a KV page boundary, interrupted generation,
    // a changed output address and a return to the original prompt.
    fastq4::Plan plan;
    plan.model = plan.tokenizer = argv[1];
    plan.automatic = true;
    plan.context = 8192;
    plan.chunk = 256;
    plan.prefillRows = 4096;
    auto *engine = new fastq4::Engine(plan);
    const std::vector<int> a{16, 11, 220, 17, 11, 220, 18, 11};
    std::vector<int> b(386, 1);
    std::vector<int> c(plan.prefillRows, 220), d(plan.prefillRows, 1);
    std::copy(a.begin(), a.end(), c.end() - a.size());
    fastq4::Sample sample;
    sample.force = true;
    sample.limit = 16;
    int first[16], again[16], stats[3];
    engine->warm();
    assert(fastq4::memory::sealed() && fastq4::memory::strict());
    auto run = [&](const std::vector<int> &prompt, int *out) {
        int h = engine->launch(prompt, sample);
        assert(h >= 0);
        assert(engine->replayedPrefillRows() == int(prompt.size()) / plan.chunk * plan.chunk);
        for (int i = 0; i < 16; ++i) {
            assert(engine->fetch(h, out+i, 1, stats) == 1);
            assert(out[i] >= 0 && out[i] < 248320 && stats[0] == 0);
        }
        int extra;
        assert(engine->fetch(h, &extra, 1, stats) == -1);
    };
    run(a, first);
    sample.top_k = 20;
    sample.repetition = 1.05f;
    int h = engine->launch(b, sample);
    assert(h >= 0 && engine->launch(a, sample) < 0);
    assert(engine->replayedPrefillRows() == plan.chunk);
    int id;
    for (int i = 0; i < 3; ++i) assert(engine->fetch(h, &id, 1, stats) == 1);
    engine->cancel(h);
    assert(engine->fetch(h, &id, 1, stats) == -1);
    sample.top_k = 1;
    sample.repetition = 1;
    run(a, again);
    assert(std::equal(first, first+16, again));
    // Sixteen windows cross the QSA boundary. Reuse the same graphs with
    // different input, then check that no prior state affects this request.
    int other[16];
    run(c, first);
    run(d, other);
    assert(!std::equal(first, first+16, other));
    run(c, again);
    assert(std::equal(first, first+16, again));
    auto s = fastq4::memory::stats();
    assert(!s.capacity && !s.committed && !s.borrows && !s.denied && !fastq4ExternalBorrows());
    std::fprintf(stderr, "strict replay reset and cancellation OK, driver=%zu\n",
                 fastq4::memory::driverRequests());
    _exit(0);
}
