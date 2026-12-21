#include "weights/e4m3.h"
#include "weights/pack.h"
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

float value(int b) {
    return b < 8 ? float(b)/512 : std::ldexp(1+(b%8)/8.f, b/8 - 7);
}
void rounding() {
    for (int s : {0,128}) {
        for (int b = 0; b < 126; ++b) {
            auto check = [s](float x, int code) {
                assert(fastq4::e4m3(s ? -x : x) == s+code);
            };
            float a=value(b), c=value(b+1), m=(a+c)/2;
            check(a,b);
            check(std::nextafter(m,a),b);
            check(m,b+(b%2));
            check(std::nextafter(m,c),b+1);
            check(c,b+1);
            check(1.e20f,126);
        }
    }
}
void bfloatBlocks() {
    // Exercise every finite BF16 word at several block scales, including
    // subnormals, clipping, negative zero and an incomplete vector.
    std::vector<uint16_t> input;
    for (unsigned i = 0; i < 65536; ++i)
        if ((i & 0x7fff) < 0x7f80) input.push_back(uint16_t(i));
    input.push_back(0xbc20);
    std::vector<uint8_t> output(input.size());
    for (float scale : {0.f, 1.f, 0.001f, 1.f / 448, 7.5e35f}) {
        fastq4::packBfloatE4M3(output.data(), input.data(), int(input.size()), scale);
        for (size_t i = 0; i < input.size(); ++i) {
            const uint32_t word = uint32_t(input[i]) << 16;
            float x;
            std::memcpy(&x, &word, sizeof(x));
            assert(output[i] == fastq4::e4m3(scale ? x / scale : 0.f));
        }
    }
}
void pack(int rows, int cols) {
    using Byte = unsigned char;
    const size_t code = rows*cols/2, scale = rows*cols/16;
    const size_t size = code + scale + sizeof(float)*rows/32;
    std::vector<Byte> input(size), expected(size), actual(size);
    std::mt19937 rng(21);
    for (size_t i=0; i<code+scale; ++i)
        input[i] = rng() % (i<code ? 256 : 127);
    // Scalar scatter in logical row/column order, one nibble at a time.
    float g=0.001f, u=0.00005f;
    for (int r=0; r<rows; ++r) {
        if (r%32 == 0)
            std::memcpy(&expected[code+scale+r/32*4], r<rows/2 ? &g : &u, 4);
        for (int c=0; c<cols; ++c) {
            int tile=(r/32)*(cols/32) + c/32;
            int word=tile*128+(r%8)*16+(c%32/8)*4+(r%32)/8;
            int pos=(c%2)*4+(c%8)/2;
            int nibble=(input[(r*cols+c)/2]>>(c%2*4))&15;
            expected[word*4+pos/2] |= nibble<<(pos%2*4);
            if (c%16 == 0)
                expected[code+tile*64+(r%8)*8+(c/16%2)*4+r%32/8] = input[code+(r*cols+c)/16];
        }
    }
    Byte *dst;
    assert(cudaMalloc(&dst,size)==cudaSuccess);
    auto verify = [&](bool ok) {
        assert(cudaMemcpy(dst,input.data(),size,cudaMemcpyHostToDevice)==cudaSuccess);
        assert(fastq4::io::packExperts({{dst,rows,cols,g,u}})==ok);
        assert(cudaMemcpy(actual.data(),dst,size,cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(actual == (ok ? expected : input));
    };
    verify(true);
    Byte *host, *mapped;
    assert(cudaHostAlloc(&host, size, cudaHostAllocMapped)==cudaSuccess);
    assert(cudaHostGetDevicePointer(&mapped,host,0)==cudaSuccess);
    std::memcpy(host,input.data(),size);
    assert(fastq4::io::packExperts({{mapped,rows,cols,g,u,host}}));
    assert(!std::memcmp(host,expected.data(),size));
    assert(cudaFreeHost(host)==cudaSuccess);
    if (rows == 1024 && cols == 2048) {
        // Three DMA groups and a GPU matrix exercise both streams, reuse
        // of the first slot, and all-or-nothing validation across the plan.
        const size_t stride = (size + 255) & ~size_t(255);
        constexpr size_t count = 61;
        assert(cudaHostAlloc(&host, count*stride, cudaHostAllocMapped)==cudaSuccess);
        assert(cudaHostGetDevicePointer(&mapped,host,0)==cudaSuccess);
        std::vector<fastq4::io::Planar> jobs;
        for (size_t i=0; i<count; ++i) {
            std::memcpy(host+i*stride, input.data(), size);
            jobs.push_back({mapped+i*stride, rows,cols,g,u,host+i*stride});
        }
        assert(cudaMemcpy(dst,input.data(),size,cudaMemcpyHostToDevice)==cudaSuccess);
        jobs.push_back({dst,rows,cols,g,u});
        auto &last = host[(count-1)*stride + code];
        last = 127;
        assert(!fastq4::io::packExperts(jobs));
        assert(!std::memcmp(host,input.data(),size));
        last = input[code];
        assert(fastq4::io::packExperts(jobs));
        for (size_t i=0; i<count; ++i) assert(!std::memcmp(host+i*stride,expected.data(),size));
        assert(cudaMemcpy(actual.data(),dst,size,cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(actual == expected);
        assert(cudaFreeHost(host)==cudaSuccess);
    }
    input[code] = 127;
    verify(false);
    input[code] = 126;
    g = 1;
    verify(false);
    assert(cudaFree(dst)==cudaSuccess);
}
int main() {
    rounding();
    bfloatBlocks();
    int n=0;
    if (cudaGetDeviceCount(&n)!=cudaSuccess || n==0) return 77;
    pack(64,32);
    pack(1024,2048);
    pack(2048,512);
    pack(128,2560);
    puts("FP8 midpoint and NVFP4 byte comparisons passed");
}
