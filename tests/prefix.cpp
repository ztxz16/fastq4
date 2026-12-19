#include "engine.h"
#include "memory.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

int main(int argc, char **argv) {
    assert(argc == 2 || (argc == 3 && std::string(argv[2]) == "shared"));
    fastq4::Plan plan;
    plan.strictMemory = false;
    plan.model = plan.tokenizer = argv[1];
    plan.automatic = plan.prefix = true;
    if (argc == 3) {
        plan.batch = 2;
        plan.context = 4096;
    }
    plan.chunk = 2048;
    auto *engine = new fastq4::Engine(plan);
    engine->warm();
    assert(fastq4::memory::sealed());
    fastq4::Sample s;
    s.force = true;
    s.limit = 4;
    std::vector<int> prompt(1200);
    for (int i = 0; i < 1200; ++i) prompt[i] = 100 + i;
    auto run = [&] {
        int h = engine->launch(prompt, s);
        assert(h >= 0);
        int ids[32], stats[3]{}, count = 0, n;
        while ((n = engine->fetch(h, ids, 32, stats)) >= 0) count += n;
        assert(n == -1 && count == s.limit);
        std::fprintf(stderr, "prefix test cached=%d\n", stats[0]);
        return stats[0];
    };
    if (argc == 3) {
        // Each history fits the per-request context, but their sum exceeds it.
        // Neither history should evict the other from the shared page pool.
        for (int expected : {0, 2999}) {
            for (int token : {22, 33}) {
                prompt.assign(3000, token);
                assert(run() == expected);
            }
        }
    } else {
        assert(run() == 0);
        prompt[1160] = 15;
        assert(run() == 0); // This pass observes the fork.
        prompt[1160] = 16;
        int shared = run();
        assert(shared >= 1024 && shared <= 1160);
        assert(run() == 1199);
        prompt.front() = 42;
        assert(run() == 0); // A suffix match alone is invalid.
    }
    assert(fastq4::memory::stats().denied == 0);
    _exit(0);
}
