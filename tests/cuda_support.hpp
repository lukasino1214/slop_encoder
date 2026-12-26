#pragma once

// What the tests of the CUDA encoders share (cuda_tests.cpp, cuda_bc23_tests.cpp, cuda_bc45_tests.cpp, cuda_bc6h_tests.cpp,
// cuda_bc7_tests.cpp): images of test blocks, the CPU encoder's blocks to compare with, and encodes on the host and the
// device path. The formats' default is BC1.

#include <doctest/doctest.h>

#include "color_blocks.hpp"

#include <slop/bc1_cuda.hpp>
#include <slop/bc23_cuda.hpp>
#include <slop/bc45_cuda.hpp>
#include <slop/bc6h_cuda.hpp>
#include <slop/bc7_cuda.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <span>
#include <thread>

namespace slop_test {
    // Pixels with a row pitch.
    struct Image {
        std::vector<u8> bytes;
        u32 width = 0;
        u32 height = 0;
        std::size_t pitch = 0;
        slop::PixelType type = slop::PixelType::RGBA8_UNORM;

        [[nodiscard]] auto surface() const -> slop::Surface { return {.pixels = bytes.data(), .width = width, .height = height, .row_pitch = pitch, .type = type}; }
    };

    // Blocks of 16 pixels as an image of `columns` blocks per row, cropped to width x height (0: every block; repeated where there
    // are too few), rows pitch bytes apart (0: packed). The padding holds 0xEE, and there is none after the last row.
    template<typename Pixel>
    auto image_of(const std::vector<Pixel>& blocks, slop::PixelType type, u32 columns, u32 width = 0, u32 height = 0, std::size_t pitch = 0) -> Image {
        REQUIRE(pixel_bytes(type) == sizeof(Pixel));
        const u32 count = static_cast<u32>(blocks.size() / 16);
        Image image;
        image.type = type;
        image.width = width != 0 ? width : columns * 4;
        image.height = height != 0 ? height : count / columns * 4;
        image.pitch = pitch != 0 ? pitch : image.width * sizeof(Pixel);
        image.bytes.assign(image.pitch * (image.height - 1) + image.width * sizeof(Pixel), 0xEE);
        for(u32 y = 0; y < image.height; ++y) {
            for(u32 x = 0; x < image.width; ++x) {
                const std::size_t block = (static_cast<std::size_t>(y / 4) * columns + x / 4) % count;
                std::memcpy(&image.bytes[y * image.pitch + x * sizeof(Pixel)], &blocks[block * 16 + (y % 4) * 4 + x % 4], sizeof(Pixel));
            }
        }
        return image;
    }
    inline auto image_of(const std::vector<u32>& blocks, u32 columns, u32 width = 0, u32 height = 0, std::size_t pitch = 0) -> Image {
        return image_of(blocks, slop::PixelType::RGBA8_UNORM, columns, width, height, pitch);
    }

    // A configuration's options, for the public interface.
    inline auto options_of(const Config& c) -> slop::EncodeOptions {
        slop::EncodeOptions o;
        o.tier = c.tier;
        o.bc1_allow_three_color = c.allow_three_color;
        o.bc1_alpha_threshold = c.alpha_threshold;
        switch(c.weighting) {
        case Weighting::Uniform: break;
        case Weighting::Perceptual: o.metric = slop::ErrorMetric::Perceptual; break;
        case Weighting::Int121: o.channel_weights = {1, 2, 1, 1}; break;
        case Weighting::Int565: o.channel_weights = {5, 6, 5, 1}; break;
        case Weighting::Int888: o.channel_weights = {8, 8, 8, 1}; break;
        }
        return o;
    }

    // The CPU encoder's blocks, on as many threads as there are.
    inline auto cpu_encode(const slop::Surface& surface, const slop::EncodeOptions& options, slop::Format format = slop::Format::BC1) -> std::vector<u8> {
        std::vector<u8> out(slop::compressed_size(format, surface.width, surface.height));
        const u32 rows = slop::blocks_for(surface.height);
        const std::size_t row_bytes = out.size() / rows;
        const u32 step = 16;
        std::atomic<u32> next = 0;
        std::atomic<bool> good = true;
        const auto work = [&] {
            for(u32 row = next.fetch_add(step); row < rows; row = next.fetch_add(step)) {
                const u32 count = std::min(step, rows - row);
                if(slop::encode_rows(format, surface, row, count, std::span(out).subspan(row * row_bytes, count * row_bytes), options) != slop::Status::Ok) { good = false; }
            }
        };
        std::vector<std::jthread> threads;
        for(u32 i = 1; i < std::min(std::thread::hardware_concurrency(), (rows + step - 1) / step); ++i) { threads.emplace_back(work); }
        work();
        threads.clear();
        REQUIRE(good);
        return out;
    }

    // Both encoders with the same arguments.
    inline auto host_path(slop::gpu::Bc1Encoder& encoder, slop::Format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode(surface, out, options);
    }
    inline auto host_path(slop::gpu::Bc23Encoder& encoder, slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode(format, surface, out, options);
    }
    inline auto host_path(slop::gpu::Bc45Encoder& encoder, slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode(format, surface, out, options);
    }
    inline auto device_path(slop::gpu::Bc1Encoder& encoder, slop::Format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode_device(surface, out, options);
    }
    inline auto device_path(slop::gpu::Bc23Encoder& encoder, slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode_device(format, surface, out, options);
    }
    inline auto device_path(slop::gpu::Bc45Encoder& encoder, slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode_device(format, surface, out, options);
    }

    inline auto host_path(slop::gpu::Bc6hEncoder& encoder, slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode(format, surface, out, options);
    }
    inline auto device_path(slop::gpu::Bc6hEncoder& encoder, slop::Format format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode_device(format, surface, out, options);
    }

    inline auto host_path(slop::gpu::Bc7Encoder& encoder, slop::Format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode(surface, out, options);
    }
    inline auto device_path(slop::gpu::Bc7Encoder& encoder, slop::Format, const slop::Surface& surface, std::span<u8> out, const slop::EncodeOptions& options) -> slop::Status {
        return encoder.encode_device(surface, out, options);
    }

    template<typename Encoder>
    auto gpu_encode(Encoder& encoder, const slop::Surface& surface, const slop::EncodeOptions& options, slop::Format format = slop::Format::BC1) -> std::vector<u8> {
        std::vector<u8> out(slop::compressed_size(format, surface.width, surface.height), 0xCD);
        const slop::Status status = host_path(encoder, format, surface, out, options);
        INFO("CUDA: " << std::string{encoder.last_error_text()});
        REQUIRE(status == slop::Status::Ok);
        return out;
    }

    inline auto hex(const u8* block, std::size_t bytes) -> std::string {
        std::string text;
        for(std::size_t i = 0; i < bytes; ++i) {
            char byte[4];
            std::snprintf(byte, sizeof byte, "%02x ", block[i]);
            text += byte;
        }
        return text;
    }

    // Compares by block (of BC2 and BC3: by half, of BC5: by channel).
    inline void check_same(const std::vector<u8>& gpu, const std::vector<u8>& cpu, std::size_t block_bytes = 8) {
        REQUIRE(gpu.size() == cpu.size());
        std::size_t first = cpu.size();
        std::size_t differing = 0;
        for(std::size_t i = 0; i < cpu.size(); i += block_bytes) {
            if(std::memcmp(&gpu[i], &cpu[i], block_bytes) == 0) { continue; }
            if(differing++ == 0) { first = i; }
        }
        INFO(differing << " of " << cpu.size() / block_bytes << " blocks differ; the first: block " << first / block_bytes << ", GPU " << (differing == 0 ? std::string{} : hex(&gpu[first], block_bytes))
                       << "CPU " << (differing == 0 ? std::string{} : hex(&cpu[first], block_bytes)));
        CHECK(differing == 0);
    }

    // The bytes past the end of the output, which must stay as they were.
    inline constexpr std::size_t guard = 32;

    struct DeviceBuffer {
        explicit DeviceBuffer(std::size_t size) { REQUIRE(cudaMalloc(&data, size) == cudaSuccess); }
        ~DeviceBuffer() { (void)cudaFree(data); }
        DeviceBuffer(const DeviceBuffer&) = delete;
        auto operator=(const DeviceBuffer&) -> DeviceBuffer& = delete;
        [[nodiscard]] auto bytes() const -> u8* { return static_cast<u8*>(data); }
        void* data = nullptr;
    };

    // The device path: the image `pixel_offset` bytes and the blocks `block_offset` bytes into device allocations.
    template<typename Encoder>
    auto device_encode(Encoder& encoder, const Image& image, const slop::EncodeOptions& options, std::size_t pixel_offset = 0, std::size_t block_offset = 0, slop::Format format = slop::Format::BC1)
        -> std::vector<u8> {
        const std::size_t size = slop::compressed_size(format, image.width, image.height);
        const DeviceBuffer pixels(pixel_offset + image.bytes.size());
        const DeviceBuffer blocks(block_offset + size + guard);
        REQUIRE(cudaMemcpy(pixels.bytes() + pixel_offset, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemset(blocks.data, 0xCD, block_offset + size + guard) == cudaSuccess);
        slop::Surface surface = image.surface();
        surface.pixels = pixels.bytes() + pixel_offset;
        const slop::Status status = device_path(encoder, format, surface, {blocks.bytes() + block_offset, size}, options);
        INFO("CUDA: " << std::string{encoder.last_error_text()});
        REQUIRE(status == slop::Status::Ok);
        std::vector<u8> out(block_offset + size + guard);
        REQUIRE(cudaMemcpy(out.data(), blocks.data, out.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        const auto untouched = [](u8 v) { return v == 0xCD; };
        CHECK(std::all_of(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(block_offset), untouched));
        CHECK(std::all_of(out.end() - static_cast<std::ptrdiff_t>(guard), out.end(), untouched));
        return {out.begin() + static_cast<std::ptrdiff_t>(block_offset), out.end() - static_cast<std::ptrdiff_t>(guard)};
    }
}
