#include "devices/disk/diskdevice.h"
#include "../app/memory.h"
#include <cassert>
#include <cstring>
#include <unistd.h>

using namespace q4core;

int main() {
    constexpr int stride = 128, count = 1501, split = 701;
    // Two non-contiguous shards with unaligned starts. The last row is
    // deliberately short, so a failed batch must not poison the next one.
    constexpr int first = 13, second = first + split * stride + 31;
    std::vector<uint8_t> disk(second + (count - split) * stride - 1);
    for (size_t i = 0; i < disk.size(); ++i) disk[i] = (i * 17 + i / 131) & 255;
    char path[] = "/tmp/fastq4-ple-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0 && write(fd, disk.data(), disk.size()) == ssize_t(disk.size()));
    close(fd);
    Data table(FP8_E4M3, {count, stride});
    table.isDiskWeight = true;
    table.diskWeightParts = {
        {path, first, split * stride, FP8_E4M3, {split, stride}},
        {path, second, (count - split) * stride, FP8_E4M3, {count - split, stride}}
    };
    DiskEmbeddingRowReader reader(table, 17 * (stride + sizeof(int32_t)), 8);
    DiskEmbeddingRowReader uncached(table, 0, 1);
    assert(!unlink(path));
    constexpr size_t capacity = 2048;
    reader.ReserveRows(64);
    reader.ReserveRows(capacity);
    uncached.ReserveRows(capacity);
    std::vector<int32_t> ids{0, split - 1, split, count - 3, split};
    ids.reserve(capacity + 1);
    auto check = [&](const uint8_t *result) {
        assert(result);
        for (auto row : ids) {
            auto off = row < split ? first + row * stride : second + (row - split) * stride;
            assert(!std::memcmp(result, disk.data() + off, stride));
            result += stride;
        }
    };
    check(reader.ReadAsync(ids).values.get().data());
    auto prev = reader.GetStats();
    assert(prev.reads == 4);
    check(reader.ReadReserved(ids));
    assert(reader.GetStats().hits == 4 && reader.GetStats().reads == prev.reads);
    ids.resize(capacity);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (i * 101) % (count - 1);
    auto ticket = reader.ReadAsync(ids);
    check(reader.ReadReserved(ids));
    check(ticket.values.get().data());

    fastq4::memory::sealStrict();
    ids.resize(capacity + 1);
    assert(!reader.ReadReserved(ids));
    ids.resize(1);
    for (int row : {-1, count, count - 1}) {
        ids[0] = row;
        assert(!reader.ReadReserved(ids));
    }
    for (int round = 0; round < 50; ++round) {
        for (size_t n : {1, 16, 64, 1025, 2048, 3}) {
            ids.resize(n);
            for (size_t i = 0; i < n; ++i) ids[i] = (i * 101 + round) % (count - 1);
            check(reader.ReadReserved(ids));
            check(uncached.ReadReserved(ids));
        }
    }
    _exit(0);
}
