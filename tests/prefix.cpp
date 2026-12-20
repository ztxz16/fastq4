#include "engine.h"
#include "memory.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

int main(int argc, char **argv) {
    const bool pressure = argc == 3 && std::string(argv[2]) == "pressure";
    const bool aligned = argc == 3 && std::string(argv[2]) == "aligned";
    assert(argc == 2 || pressure || aligned || (argc == 3 && std::string(argv[2]) == "shared"));
    fastq4::Plan plan;
    plan.strictMemory = false;
    plan.model = plan.tokenizer = argv[1];
    plan.automatic = plan.prefix = true;
    if (argc == 3) {
        plan.batch = 2;
        plan.context = pressure ? 65536 : 4096;
    }
    plan.alignedPrefix = aligned;
    plan.chunk = aligned ? 1024 : 2048;
    auto *engine = new fastq4::Engine(plan);
    engine->warm();
    assert(fastq4::memory::sealed());
    fastq4::Sample s;
    s.force = true;
    s.limit = 4;
    std::vector<int> answer;
    std::vector<int> prompt(1200);
    for (int i = 0; i < 1200; ++i) prompt[i] = 100 + i;
    auto run = [&] {
        int h = engine->launch(prompt, s);
        assert(h >= 0);
        int ids[32], stats[3]{}, count = 0, n;
        answer.clear();
        while ((n = engine->fetch(h, ids, 32, stats)) >= 0) {
            answer.insert(answer.end(), ids, ids + n);
            count += n;
        }
        assert(n == -1 && count == s.limit);
        std::fprintf(stderr, "prefix test cached=%d\n", stats[0]);
        return stats[0];
    };
    if (aligned) {
        // Whole chunks only. Leave a row for logits, never use an answer
        // checkpoint or the incomplete prompt on the next turn.
        s.top_k = 20;
        prompt.resize(1024);
        assert(run() == 0 && run() == 0);
        prompt.push_back(17);
        assert(run() == 0 && run() == 1024);
        prompt.insert(prompt.end(), answer.begin(), answer.end());
        prompt.push_back(18);
        assert(run() == 1024);
        prompt.resize(2141, 19);
        assert(run() == 1024 && run() == 2048);
        // A cold greedy prompt has a page split at 1920, before 2048.
        s.top_k = 1;
        assert(run() == 1024);
        const auto first = answer;
        assert(run() == 1024 && first == answer);
        prompt[1023] = 42;
        assert(run() == 0 && first.size() == answer.size());
        const auto fresh = answer;
        assert(run() == 1024 && fresh == answer);
    } else if (argc == 3 && !pressure) {
        // Each history fits the per-request context, but their sum exceeds it.
        // Neither history should evict the other from the shared page pool.
        for (int expected : {0, 2999}) {
            for (int token : {22, 33}) {
                prompt.assign(3000, token);
                assert(run() == expected);
            }
        }
    } else if (pressure) {
        // Two unrelated histories keep changing their last page. Repeating
        // past capacity must not evict the only reusable state for either.
        for (int step = 0; step < 6; ++step) {
            for (int token : {22, 33}) {
                prompt.assign(3000, token);
                prompt[2980] = 150 + step;
                const int shared = run();
                assert(shared == (step == 0 ? 0 : 2816));
            }
        }
        // Force a miss just before the protected page and reject suffix hits.
        prompt[2815] = 77;
        assert(run() <= 2815);
        // Many intermediate chunks from the second prompt must not age
        // the first fork out before the batch returns in reverse order.
        for (int step = 0; step < 4; ++step) {
            for (int i = 0; i < 2; ++i) {
                prompt.assign(41000, 51 + (step % 2 ? 1 - i : i));
                prompt[40980] = 160 + step;
                const int shared = run();
                assert(shared == (step == 0 ? 0 : 40832));
            }
        }
        // Once all records have owners, completed answers still need to
        // displace stale history so the next turn can resume at decode end.
        for (int step = 0; step < 12; ++step) {
            prompt.assign(512, 80 + step);
            assert(run() == 0);
            prompt.insert(prompt.end(), answer.begin(), answer.end());
            prompt.push_back(17);
            assert(run() == 512 + s.limit - 1);
        }
        // A format retry replaces the assistant trailer. After several turns
        // the only remaining common state can be an earlier answer or prompt.
        s.top_k = 20;
        std::vector<int> histories[2] = {std::vector<int>(1440, 31), std::vector<int>(1440, 32)};
        for (int step = 0; step < 20; ++step) {
            for (auto &history : histories) {
                prompt = history;
                const int cached = run();
                if (step >= 10) assert(cached > 0 && cached <= int(prompt.size()) - 56);
                if (step < 9) {
                    history.insert(history.end(), answer.begin(), answer.end());
                    history.insert(history.end(), 51, 200 + step);
                } else {
                    history.resize(history.size() - 5);
                    history.insert(history.end(), 56, 200 + step);
                }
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
