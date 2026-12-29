// Encodes an image file (PNG, JPEG, TGA, BMP, ...) to BC7 on every core, and writes it as a .dds file.
//
//   slop_encode_image <input> <output.dds> [realtime|fast|balanced|high|production]
//
// The image is cut into bands of block rows, one task each: a band whose first row is a multiple of 4 gives exactly its
// slice of the whole image's blocks, so the bands join with no seams.

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#include <stb_image.h>

#include <slop/slop.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

namespace {
    // A .dds file with the DX10 header: DXGI_FORMAT_BC7_UNORM, or BC7_UNORM_SRGB for a colour texture.
    auto write_dds(const char* path, std::uint32_t width, std::uint32_t height, bool srgb, std::span<const std::uint8_t> blocks) -> bool {
        std::array<std::uint32_t, 32> header = {};
        header[0] = 0x20534444u;  // "DDS "
        header[1] = 124;          // header size
        header[2] = 0x1u | 0x2u | 0x4u | 0x1000u | 0x80000u;  // caps, height, width, pixel format, linear size
        header[3] = height;
        header[4] = width;
        header[5] = static_cast<std::uint32_t>(blocks.size());
        header[19] = 32;           // pixel format size
        header[20] = 0x4u;         // four-CC
        header[21] = 0x30315844u;  // "DX10"
        header[27] = 0x1000u;      // texture
        const std::array<std::uint32_t, 5> dx10 = {srgb ? 99u : 98u, 3u /* 2D */, 0u, 1u /* array size */, 0u};
        std::FILE* file = std::fopen(path, "wb");
        if(file == nullptr) { return false; }
        const bool ok = std::fwrite(header.data(), sizeof header, 1, file) == 1 && std::fwrite(dx10.data(), sizeof dx10, 1, file) == 1 &&
                        std::fwrite(blocks.data(), 1, blocks.size(), file) == blocks.size();
        return std::fclose(file) == 0 && ok;
    }

    auto parse_quality(std::string_view text, slop::Quality& quality) -> bool {
        for(const slop::Quality q : slop::all_qualities) {
            if(text == slop::to_string(q)) {
                quality = q;
                return true;
            }
        }
        return false;
    }
}

int main(int argc, char** argv) {
    slop::Quality quality = slop::Quality::Balanced;
    if(argc < 3 || argc > 4 || (argc == 4 && !parse_quality(argv[3], quality))) {
        std::fprintf(stderr, "usage: %s <input> <output.dds> [realtime|fast|balanced|high|production]\n", argv[0]);
        return 2;
    }

    int width = 0;
    int height = 0;
    int channels = 0;
    const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(stbi_load(argv[1], &width, &height, &channels, 4), &stbi_image_free);
    if(pixels == nullptr) {
        std::fprintf(stderr, "%s: %s\n", argv[1], stbi_failure_reason());
        return 1;
    }

    const slop::Format format = slop::Format::BC7;
    const slop::ImageView image{.pixels = pixels.get(), .width = static_cast<std::uint32_t>(width), .height = static_cast<std::uint32_t>(height)};
    // An image without alpha: its alpha bytes are read as 255, and BC7 spends all its bits on colour.
    const bool opaque = channels < 4;
    const slop::EncodeOptions options{.quality = quality, .metric = slop::ErrorMetric::Perceptual, .alpha = opaque ? slop::AlphaMode::Opaque : slop::AlphaMode::Blend};

    std::vector<std::uint8_t> blocks(slop::compressed_size(format, image.width, image.height));
    const std::size_t pitch = std::size_t{image.width} * 4;
    const std::size_t row_bytes = slop::compressed_size(format, image.width, 4);  // one row of blocks
    constexpr std::uint32_t band = 16;                                             // pixel rows per task: a multiple of 4
    std::atomic<std::uint32_t> next = 0;
    std::atomic<bool> failed = false;
    const auto start = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> threads;
        for(unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t) {
            threads.emplace_back([&] {
                for(std::uint32_t y = next.fetch_add(band); y < image.height; y = next.fetch_add(band)) {
                    const std::uint32_t rows = std::min(band, image.height - y);
                    slop::ImageView part = image;
                    part.pixels = pixels.get() + (y * pitch);
                    part.height = rows;
                    const auto out = std::span(blocks).subspan(y / 4 * row_bytes, slop::compressed_size(format, image.width, rows));
                    if(const slop::Status status = slop::encode(format, part, out, options); status != slop::Status::Ok) {
                        std::fprintf(stderr, "slop: %s\n", slop::to_string(status));
                        failed = true;
                    }
                }
            });
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if(failed) { return 1; }

    if(!write_dds(argv[2], image.width, image.height, true, blocks)) {
        std::fprintf(stderr, "%s: cannot write\n", argv[2]);
        return 1;
    }
    std::printf("%s: %dx%d, BC7 %s, %.1f Mpix/s on %u threads (%s kernels)\n", argv[2], width, height, slop::to_string(quality),
        static_cast<double>(width) * height / seconds / 1e6, std::max(1u, std::thread::hardware_concurrency()), slop::cpu_kernel());
    return 0;
}
