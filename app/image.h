#pragma once
#include <string_view>
#include <string>
#include <vector>

namespace fastq4 {
struct Image {
    int width = 0, height = 0;
    int gridW = 0, gridH = 0;
    std::vector<unsigned char> rgb;
    int frames = 0; // Zero denotes a still image.
    std::vector<double> times;
    int patches() const { return gridW * gridH * (frames ? (frames+1)/2 : 1); }
};
using Images = std::vector<Image>;
// Limit resident RGB across the entire request, including multi-turn media.
// Engine::launch expands it to FP32 and the vision encoder takes a CPU copy.
inline constexpr size_t maxRgbBytes = 48u << 20;
inline bool fitsMediaBudget(const Images &images) {
    size_t available = maxRgbBytes;
    for (const auto &item : images) {
        if (item.rgb.size() > available) return false;
        available -= item.rgb.size();
    }
    return true;
}
Image decodeImage(std::string_view bytes, int maxPatches);
Image decodeVideo(const std::string &path, int maxPatches);
Image videoFrames(const Images &frames, double fps, int maxPatches);
Image inlineImage(std::string_view uri, int maxPatches);
}
