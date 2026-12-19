#include "weights/reader.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

int main() {
    char path[] = "/tmp/fastq4-reader-XXXXXX";
    const auto fd = mkstemp(path);
    assert(fd >= 0);
    std::vector<unsigned char> data((13 << 20) + 17);
    for (size_t i=0; i<data.size(); ++i) data[i] = (i * 47 + i / 233) & 255;
    assert(write(fd, data.data(), data.size()) == ssize_t(data.size()));
    close(fd);
    std::vector<unsigned char> a(data.size()-12), b(12);
    std::vector<fastq4::io::Slice> parts{{path,12,a.size(),a.data(),false},
                                      {path,0,b.size(),b.data(),false}};
    fastq4::io::read(parts, 8, -1);
    assert(std::equal(a.begin(), a.end(), data.begin()+12));
    assert(std::equal(b.begin(), b.end(), data.begin()));
    auto bad = [&](fastq4::io::Slice s) {
        std::vector<fastq4::io::Slice> invalid{s};
        try { fastq4::io::read(invalid, 4, -1); }
        catch (const std::exception &) { return; }
        assert(false);
    };
    bad({path,data.size(),1,a.data(),false});
    bad({path,UINT64_MAX,2,a.data(),false});
    bad({path,0,1,nullptr,false});
    assert(!unlink(path));
    bad({path,0,1,a.data(),false});
}
