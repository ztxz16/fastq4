#include "engine.h"
#include "memory.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <unistd.h>

size_t fastq4ExternalBorrows();

int main(int argc, char **argv) {
    assert(argc == 2 || argc == 3);
    fastq4::Plan plan;
    plan.model = plan.tokenizer = argv[1];
    plan.batch = 2;
    plan.context = 8192;
    plan.prefillRows = plan.chunk = 256;
    plan.automatic = plan.prefix = true;
    if (argc == 3) {
        plan.min_p = "auto";
        if (std::string(argv[2]) == "mtp") plan.mtp = 3;
        else { plan.draft = argv[2]; plan.block = 8; }
    }
    fastq4::Sample s;
    s.force = true;
    s.limit = 16;
    std::vector<int> a(256, 220), b(256, 1);
    std::vector<int> suffix(a);
    suffix.push_back(11);
    auto *engine = new fastq4::Engine(plan);
    engine->warm();
    assert(fastq4::memory::sealed() && fastq4::memory::strict());
    int out[2][16]{}, stats[3]{}, tmp[16]{};
    int x = engine->launch(a, s);
    int y = engine->launch(b, s);
    assert(x >= 0 && y >= 0 && x != y);
    assert(engine->launch(a, s) < 0);
    int done[2]{};
    while (done[0]<16 || done[1]<16) {
        for (int i=0; i<2; ++i) if (done[i]<16) {
            int room = 16-done[i];
            int n = engine->fetch(i ? y : x, out[i]+done[i], room, stats);
            assert(n > 0 && n <= room && stats[0] == 0);
            done[i] += n;
        }
    }
    assert(!std::equal(out[0], out[0]+16, out[1]));
    assert(engine->fetch(x, tmp, 1, stats) == -1);
    assert(engine->fetch(y, tmp, 1, stats) == -1);
    // Reverse order to exercise slot selection and check the cached logits.
    int z = engine->launch(b, s);
    assert(z >= 0 && engine->fetch(z, tmp, 1, stats)==1 && stats[0]==256 && tmp[0]==out[1][0]);
    engine->cancel(z);
    x = engine->launch(a, s);
    assert(x >= 0 && engine->replayedPrefillRows() == 0);
    assert(engine->fetch(z, tmp, 1, stats) == -1);
    assert(engine->fetch(x, tmp, 1, stats)==1 && stats[0]==256 && tmp[0]==out[0][0]);
    // A second request copies a live prompt and extends it independently.
    int forked = engine->launch(a, s);
    assert(forked >= 0 && engine->replayedPrefillRows()==0);
    assert(engine->fetch(forked, tmp, 1, stats)==1 && stats[0]==256 && tmp[0]==out[0][0]);
    engine->cancel(x);
    x = engine->launch(b, s);
    assert(x >= 0 && engine->fetch(x, tmp, 1, stats)==1 && stats[0]==0 && tmp[0]==out[1][0]);
    assert(engine->fetch(forked, tmp, 1, stats)==1 && stats[0]==256 && tmp[0]==out[0][1]);
    engine->cancel(x);
    engine->cancel(forked);
    s.top_k = 20;
    s.repetition = 1.05f;
    x = engine->launch(suffix, s);
    assert(x >= 0 && engine->fetch(x, tmp, 1, stats)==1 && stats[0]==256);
    assert(engine->fetch(x, tmp, 8, stats)>0);
    engine->cancel(x);
    if (!plan.draft.empty()) {
        // Exercise the compact verifier, its two boundaries and the causal
        // fallback on the same sealed slot, varying the output capacity.
        s.repetition = 1.f;
        s.temperature = .7f;
        for (int k : {2,20,64,65}) {
            s.top_k = k;
            s.limit = 47;
            x = engine->launch(suffix,s);
            assert(x >= 0);
            for (int i=0; i<s.limit;) {
                const int room = std::min(i%8+1,s.limit-i);
                const int got = engine->fetch(x,tmp,room,stats);
                assert(got > 0 && got <= room);
                for (int j=0; j<got; ++j) assert(tmp[j] >= 0 && tmp[j] < 248320);
                i += got;
            }
            assert(engine->fetch(x,tmp,8,stats) == -1);
        }
    }
    auto m = fastq4::memory::stats();
    assert(!m.capacity && !m.committed && !m.borrows && !m.denied && !fastq4ExternalBorrows());
    std::fprintf(stderr, "strict slots, prefix extension and cancellation OK\n");
    _exit(0);
}
