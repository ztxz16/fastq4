#include "image.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
void *growPixels(void *src, size_t old, size_t n) {
    auto p = ::operator new(n);
    if (src) {
        std::memcpy(p, src, std::min(old,n));
        ::operator delete(src);
    }
    return p;
}
}
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_PNM
#define STBI_MAX_DIMENSIONS 16384
#define STBI_MALLOC(n) ::operator new(n)
#define STBI_REALLOC_SIZED(p,a,b) growPixels(p,a,b)
#define STBI_FREE(p) ::operator delete(p)
#include "../third_party/stb/stb_image.h"

namespace fastq4 {
Image decodeImage(std::string_view bytes, int maxPatches) {
    if (maxPatches < 256) throw std::invalid_argument("enable image input with --image-patches");
    auto src = reinterpret_cast<const stbi_uc *>(bytes.data());
    int w, h, c;
    if (bytes.size() > (64ull<<20) || !stbi_info_from_memory(src, int(bytes.size()), &w, &h, &c)
        || w <= 0 || h <= 0 || int64_t(w)*h > 16777216 || std::max(w,h) > 200LL*std::min(w,h))
        throw std::invalid_argument("invalid image dimensions or format");
    Image image;
    image.width=w;
    image.height=h;
    // Qwen4 uses 16px patches merged spatially in groups of 2x2.
    const int step=32;
    auto scaled = [&](double factor, double (*rounder)(double)) {
        image.gridW = 2*std::max(1,int(rounder(w*factor/step)));
        image.gridH = 2*std::max(1,int(rounder(h*factor/step)));
    };
    scaled(1,std::nearbyint);
    if (image.patches() > maxPatches)
        scaled(std::sqrt(256.*maxPatches/(double(w)*h)),std::floor);
    else if (image.patches() < 256)
        scaled(std::sqrt(65536./(double(w)*h)),std::ceil);
    if (image.patches() > maxPatches) throw std::invalid_argument("image exceeds patch budget");
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(src,int(bytes.size()),&w,&h,&c,3),stbi_image_free);
    if (!pixels || w != image.width || h != image.height)
        throw std::invalid_argument("image decoding failed");
    image.rgb.assign(pixels.get(), pixels.get()+size_t(w)*h*3);
    return image;
}
Image inlineImage(std::string_view uri, int maxPatches) {
    constexpr std::string_view alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t comma=uri.find(',');
    if (comma==uri.npos || (uri.substr(0,comma)!="data:image/png;base64" &&
        uri.substr(0,comma)!="data:image/jpeg;base64"))
        throw std::invalid_argument("use a PNG or JPEG data URI");
    std::string bytes;
    bytes.reserve(uri.size()*3/4);
    unsigned bits=0, word=0;
    for (auto c : uri.substr(comma+1)) {
        if (c=='=') break;
        auto digit=alphabet.find(c);
        if (digit==alphabet.npos) throw std::invalid_argument("invalid base64 image");
        word = (word<<6) | unsigned(digit);
        bits+=6;
        if (bits >= 8) {
            bits -= 8;
            bytes += char((word>>bits)&255);
        }
    }
    return decodeImage(bytes,maxPatches);
}
}
