#include "engine.h"
#include "json11.hpp"
#include "memory.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <unistd.h>

static int turnMarker(const std::string &directory) {
    std::ifstream stream(directory + "/tokenizer_config.json");
    std::string json(std::istreambuf_iterator<char>{stream}, {}), error;
    auto config = json11::Json::parse(json, error);
    assert(error.empty());
    for (const auto &entry : config["added_tokens_decoder"].object_items())
        if (entry.second["content"].string_value() == "<think>") return std::stoi(entry.first);
    return -1;
}

int main(int argc, char **argv) {
    const std::string mode = argc >= 3 ? argv[2] : "";
    const bool pressure = mode == "pressure", aligned = mode == "aligned";
    const bool turns = mode == "turns", tiered = mode == "tiered", media = mode == "tp2-media";
    assert(argc == 2 || (argc == 3 && (pressure || aligned || turns || tiered || media || mode == "shared")) ||
           (argc == 4 && tiered));
    const int marker = turns ? turnMarker(argv[1]) : -1;
    assert(!turns || marker >= 0);
    fastq4::Plan plan;
    plan.strictMemory = false;
    plan.model = argv[1];
    plan.tokenizer = argc == 4 ? argv[3] : argv[1];
    plan.automatic = plan.prefix = true;
    if (media) {
        plan.automatic = false;
        plan.tp = 2;
        plan.patches = 1024;
        plan.resident = 8192;
        plan.kv = "fp8";
        plan.gpuRatio = .98f;
        plan.tune = "off";
        plan.mtp = 7;
        plan.min_p = "auto";
    } else if (argc >= 3) {
        plan.batch = 2;
        // The turn test keeps both the endpoint and a spare full block.
        plan.context = (pressure || turns || tiered) ? 65536 : 4096;
    }
    if (tiered) {
        // Fit recurrent state, but not a separate copy of the long KV.
        setenv("FASTQ4_PREFIX_CACHE_SNAPSHOT_MAX_MB", "320", 1);
        plan.resident = 8192;
        plan.kv = "fp8";
    }
    plan.alignedPrefix = aligned;
    plan.turnPrefill = turns;
    plan.strictThinking = !turns;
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
    fastq4::Images images;
    auto run = [&] {
        int h = engine->launch(prompt, s, images);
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
    if (media) {
        std::ifstream stream(plan.model + "/config.json");
        std::string json(std::istreambuf_iterator<char>{stream}, {}), error;
        auto config = json11::Json::parse(json, error);
        assert(error.empty() && config["image_token_id"].is_number());
        s.top_k = 20;
        assert(run() == 0);
        const int text = int(prompt.size());
        auto &image = images.emplace_back();
        image.width = image.height = 256;
        image.gridW = image.gridH = 16;
        image.rgb.assign(image.width * image.height * 3, 0);
        prompt.push_back(config["vision_start_token_id"].int_value());
        prompt.insert(prompt.end(), image.patches() / 4, config["image_token_id"].int_value());
        prompt.push_back(config["vision_end_token_id"].int_value());
        prompt.insert(prompt.end(), 12, 20);
        int hit = run();
        assert(hit > 0 && hit <= text);
        assert(run() == int(prompt.size()) - 1);
        // Same dimensions and token IDs, different content.
        std::fill(image.rgb.begin(), image.rgb.end(), 255);
        hit = run();
        assert(hit > 0 && hit <= text);
        images.clear();
        prompt.resize(text);
        prompt.push_back(21);
        assert(run() > 0);
    } else if (tiered) {
        constexpr int length = 34816;
        prompt.assign(length, 22);
        assert(run() == 0);
        prompt.resize(length + 257, 23);
        assert(run() == length - 1);
        const auto extended = answer;
        assert(run() == int(prompt.size()) - 1 && answer == extended);
        // Rewind before the changed suffix. Its old endpoint is no longer valid.
        prompt[length] = 24;
        assert(run() == length - 1);
        prompt[length] = 23;
        assert(run() == length - 1);
        // Exceed the borrowed allocation. Rebuild once and reuse the new one.
        prompt.resize(prompt.size() + 2 * plan.chunk, 25);
        assert(run() == 0 && run() == int(prompt.size()) - 1);
        // A shorter private checkpoint remains usable if the longest one cannot grow.
        prompt.assign(512, 26);
        assert(run() == 0);
        prompt.resize(length, 27);
        assert(run() == 511);
        prompt.resize(length + 2 * plan.chunk, 28);
        assert(run() == 511);
    } else if (turns) {
        // With free slots a long first message also keeps a complete block
        // before the editable tail. Under pressure the endpoint takes priority.
        prompt.assign(plan.chunk + 300, 22);
        prompt.back() = marker;
        assert(run() == 0);
        prompt[plan.chunk + 10] = 23;
        assert(run() == plan.chunk);
        // Turn cuts must work even with reasoning masks disabled. Only a
        // completed span may be reused, never the generated continuation.
        s.top_k = 20;
        prompt.assign(300, 27);
        prompt[31] = marker;
        prompt.back() = marker;
        assert(run() == 0);
        prompt.push_back(17);
        assert(run() == 300);
        prompt.resize(431, 18);
        prompt.back() = marker;
        assert(run() == 300);
        prompt.push_back(19);
        assert(run() == 431);
        s.top_k = 1;
        prompt[299] = 20;
        assert(run() == 0);
        prompt.resize(431 + plan.chunk + 9, 21);
        assert(run() == 431 && run() == 431 + plan.chunk);
    } else if (aligned) {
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
    } else if (mode == "shared") {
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
