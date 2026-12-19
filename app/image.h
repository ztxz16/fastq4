#pragma once
#include <string_view>
#include <vector>

namespace q4 {
struct Image {
    int width = 0, height = 0;
    int gridW = 0, gridH = 0;
    std::vector<unsigned char> rgb;
    int patches() const { return gridW * gridH; }
};
using Images = std::vector<Image>;
Image decodeImage(std::string_view bytes, int maxPatches);
Image inlineImage(std::string_view uri, int maxPatches);
}
