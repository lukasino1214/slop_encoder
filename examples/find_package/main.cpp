// Encodes a generated 64x64 image to every format with the installed slop_encoder.

#include <slop/slop.hpp>

#include <cstdio>
#include <vector>

int main() {
    constexpr std::uint32_t size = 64;
    std::vector<std::uint8_t> ldr(size * size * 4);
    std::vector<float> hdr(size * size * 4);
    for(std::size_t i = 0; i < ldr.size(); ++i) {
        ldr[i] = static_cast<std::uint8_t>((i * 37) ^ (i >> 7));
        hdr[i] = static_cast<float>(ldr[i]) / 16.0f;
    }
    for(const slop::Format format : slop::all_formats) {
        slop::ImageView image{.pixels = ldr.data(), .width = size, .height = size};
        if(slop::accepts(format, slop::PixelType::RGBA8_SNORM)) { image.type = slop::PixelType::RGBA8_SNORM; }
        if(slop::accepts(format, slop::PixelType::RGBA32_FLOAT)) { image = {.pixels = hdr.data(), .width = size, .height = size, .type = slop::PixelType::RGBA32_FLOAT}; }
        std::vector<std::uint8_t> blocks(slop::compressed_size(format, size, size));
        const slop::Status status = slop::encode(format, image, blocks, {.quality = slop::Quality::Fast});
        std::printf("%-10s %s\n", slop::to_string(format), slop::to_string(status));
        if(status != slop::Status::Ok) { return 1; }
    }
    std::printf("slop_encoder %s, %s kernels\n", slop::version(), slop::cpu_kernel());
    return 0;
}
