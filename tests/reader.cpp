#include "weights/reader.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#ifdef _WIN32
#include <filesystem>
#include <fstream>
#include <windows.h>
#else
#include <unistd.h>
#endif

int main() {
    std::vector<unsigned char> data((13 << 20) + 17);
    for (size_t i=0; i<data.size(); ++i) data[i] = (i * 47 + i / 233) & 255;
#ifdef _WIN32
    wchar_t tmp[MAX_PATH];
    assert(GetTempFileNameW(std::filesystem::temp_directory_path().c_str(), L"fq4", 0, tmp));
    const auto path = std::filesystem::path(tmp).u8string();
    std::ofstream file(tmp, std::ios::binary);
    file.write(reinterpret_cast<const char *>(data.data()), data.size());
    file.close();
    assert(file);
#else
    char path[] = "/tmp/fastq4-reader-XXXXXX";
    const auto fd = mkstemp(path);
    assert(fd >= 0);
    assert(write(fd, data.data(), data.size()) == ssize_t(data.size()));
    close(fd);
#endif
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
#ifdef _WIN32
    assert(DeleteFileW(tmp));
#else
    assert(!unlink(path));
#endif
    bad({path,0,1,a.data(),false});
}
