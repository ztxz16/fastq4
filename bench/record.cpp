#include "record.h"
#include "engine.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace fastq4::bench {
Record *slots = nullptr;
static uint8_t packed[gateBytes];

static void writeAll(int fd, const void *data, size_t n) {
    auto *p = static_cast<const char *>(data);
    while (n) {
        const ssize_t done = write(fd, p, n);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) _exit(2);
        p += done;
        n -= done;
    }
}

static void dump(int rows, const Record &r) {
    const int count = r.meta.numUnique;
    if (count < 8 || count > rows*8 || r.meta.uniqueOffsets[count] != rows*8) _exit(2);
    char path[] = "w13-0.bin";
    path[4] += rows;
    int fd = open(path, O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "Cannot create %s. Use an empty output directory.\n", path);
        _exit(2);
    }
    // Only active rows and routing fields are needed. The other areas
    // of the router workspace may have been used by earlier operations.
    Meta data{};
    data.numUnique = count;
    std::copy_n(r.meta.uniqueExperts, count, data.uniqueExperts);
    std::copy_n(r.meta.uniqueOffsets, count+1, data.uniqueOffsets);
    std::copy_n(r.meta.routeTokens, rows*8, data.routeTokens);
    std::memcpy(data.inputHalf, r.meta.inputHalf, rows*sizeof(data.inputHalf[0]));
    writeAll(fd, &data, sizeof(data));
    writeAll(fd, r.output, rows * 8 * 512 * sizeof(half));
    for (int i=0; i<count; ++i) {
        const int expert = data.uniqueExperts[i];
        if (expert < 0 || expert >= 256 ||
            cudaMemcpy(packed, r.weights[expert], gateBytes, cudaMemcpyDeviceToHost) != cudaSuccess) _exit(2);
        writeAll(fd, packed, sizeof(packed));
    }
    if (close(fd)) _exit(2);
    std::fprintf(stderr, "Recorded %s with %d experts\n", path, count);
}

static void run(int argc, char **argv) {
    if (argc != 4) throw std::runtime_error("usage: gate_record MODEL DFLASH2 INPUT.i32");
    std::ifstream file(argv[3], std::ios::binary | std::ios::ate);
    const auto n = file.tellg();
    if (n <= 0 || n % 4 || n > 8192*4) throw std::runtime_error("expected 1..8192 int32 token IDs");
    std::vector<int> ids(n/4);
    if (!file.seekg(0).read(reinterpret_cast<char *>(ids.data()), n))
        throw std::runtime_error("short read");
    Plan plan;
    plan.model = plan.tokenizer = argv[1];
    plan.draft = argv[2];
    plan.min_p = "auto";
    plan.block = 8;
    plan.projection = "fp8";
    plan.ngram = "cpu";
    plan.context = 9216;
    plan.chunk = 8192;
    plan.prefillRows = int(ids.size());
    // All weights must retain stable addresses until dump completes.
    // Never take samples from eviction or remapping caches.
    plan.automatic = false;
    Sample sample;
    sample.force = true;
    sample.limit = 256;
    sample.top_k = 20;
    sample.temperature = .7f;
    if (cudaMallocHost(&slots, 8*sizeof(Record)) != cudaSuccess)
        throw std::runtime_error("cannot allocate trace slots");
    auto *engine = new Engine(plan);
    engine->warm();
    if (cudaDeviceSynchronize() != cudaSuccess) _exit(2);
    for (int i=0; i<8; ++i) slots[i].meta.numUnique = 0;
    int idsOut[64], stats[3];
    const int request = engine->launch(ids, sample);
    if (request < 0) _exit(2);
    int total = 0;
    for (;;) {
        int got = engine->fetch(request, idsOut, 64, stats);
        if (got == -1) break;
        if (got < 0) _exit(2);
        total += got;
    }
    if (total != sample.limit || cudaDeviceSynchronize() != cudaSuccess) _exit(2);
    int saved = 0;
    for (int i=0; i<8; ++i) if (slots[i].meta.numUnique) {
        dump(i+1, slots[i]);
        ++saved;
    }
    if (!saved) _exit(3);
}
}
int main(int argc, char **argv) try {
    fastq4::bench::run(argc, argv);
    _exit(0);
} catch (const std::exception &e) {
    std::fprintf(stderr, "gate_record: %s\n", e.what());
    _exit(1);
}
