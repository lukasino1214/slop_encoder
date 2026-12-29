// Tests of the CUDA encoder (include/slop/gpu.hpp) on BC1: the bytes are those of the CPU encoder, for every BC1 option set
// (locked by the CPU kernels' golden hashes too), every size, pitch and alignment, and for the host and the device path; and
// one encoder for every format. BC2 and BC3: cuda_bc23_tests.cpp, BC4 and BC5: cuda_bc45_tests.cpp, BC6H:
// cuda_bc6h_tests.cpp, BC7: cuda_bc7_tests.cpp. Exits with 77 (skipped, see CMakeLists.txt) on a machine without a CUDA
// device.

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "color_blocks.hpp"
#include "cuda_support.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <span>

namespace {
    using namespace slop_test;

    // Every configuration of BC1 (the others are the colour half of BC2 and BC3).
    auto bc1_configs() -> std::vector<Config> {
        std::vector<Config> configs = all_configs();
        std::erase_if(configs, [](const Config& c) { return c.four_color_only; });
        return configs;
    }
}

TEST_CASE("BC1: the golden hashes of the CPU kernels") {
    const Image image = image_of(make_blocks(700, 7), 35);
    slop::gpu::Encoder encoder;
    for(const Config& config : bc1_configs()) {
        const std::string name = describe(config);
        INFO(name);
        const auto found = std::find_if(std::begin(golden), std::end(golden), [&](const Golden& g) { return name == g.config; });
        REQUIRE(found != std::end(golden));
        CHECK(hash_of(gpu_encode(encoder, image.view(), options_of(config))) == found->hash);
    }
}

TEST_CASE("BC1: the bytes of the CPU encoder on many blocks") {
    const Image image = image_of(make_blocks(256 * 128, 1234), 256);
    slop::gpu::Encoder encoder;
    for(const Config& config : bc1_configs()) {
        INFO(describe(config));
        check_same(gpu_encode(encoder, image.view(), options_of(config)), cpu_encode(image.view(), options_of(config)));
    }
}

TEST_CASE("BC1: every size, pitch and alignment, on the host and the device path") {
    struct Size {
        u32 width;
        u32 height;
    };
    const std::vector<u32> blocks = make_blocks(64 * 64, 99);
    slop::gpu::Encoder encoder;
    for(const Size size : {Size{1, 1}, Size{2, 3}, Size{4, 4}, Size{5, 4}, Size{3, 17}, Size{127, 1}, Size{1, 130}, Size{34, 63}, Size{129, 130}, Size{256, 255}}) {
        for(const u32 padding : {0u, 1u, 4u, 12u, 100u}) {
            const std::size_t pitch = static_cast<std::size_t>(size.width) * 4 + padding;
            const Image image = image_of(blocks, 64, size.width, size.height, pitch);
            const slop::Quality tier = padding == 1 ? slop::Quality::Fast : slop::Quality::Production;
            const slop::EncodeOptions options{.quality = tier, .alpha = slop::AlphaMode::Cutout, .alpha_cutoff = 128};
            INFO(size.width << " x " << size.height << ", pitch " << pitch);
            const std::vector<u8> cpu = cpu_encode(image.view(), options);
            check_same(gpu_encode(encoder, image.view(), options), cpu);
            check_same(device_encode(encoder, image, options), cpu);
            check_same(device_encode(encoder, image, options, 4, 8), cpu);
            check_same(device_encode(encoder, image, options, 3, 1), cpu);
        }
        // Rows of a multiple of 16 bytes: the fast loads.
        const Image image = image_of(blocks, 64, size.width, size.height, (static_cast<std::size_t>(size.width) * 4 + 31) / 16 * 16);
        check_same(device_encode(encoder, image, {.quality = slop::Quality::High}), cpu_encode(image.view(), {.quality = slop::Quality::High}));
    }
}

TEST_CASE("BC1: surfaces of more than one run of blocks") {
    // The working memory is for 2^20 blocks at a time (src/cuda/common.cuh): runs that end inside a block row, and a block
    // row longer than a run. The surface repeats a few blocks, and so must the output: the CPU encodes them once.
    const std::vector<u32> blocks = make_blocks(9973, 5);
    const Image once = image_of(blocks, 9973);
    slop::gpu::Encoder encoder;
    const auto check = [&](u32 columns, u32 rows, slop::Quality tier) {
        INFO(columns << " x " << rows << " blocks, " << std::string{slop::to_string(tier)});
        const Image image = image_of(blocks, columns, columns * 4, rows * 4);
        const std::vector<u8> cpu = cpu_encode(once.view(), {.quality = tier});
        std::vector<u8> expected(static_cast<std::size_t>(columns) * rows * 8);
        for(std::size_t i = 0; i < expected.size(); ++i) { expected[i] = cpu[i % cpu.size()]; }
        check_same(gpu_encode(encoder, image.view(), {.quality = tier}), expected);
    };
    check(1025, 1125, slop::Quality::Realtime);
    check(1025, 1125, slop::Quality::Balanced);
    check(1025, 1125, slop::Quality::High);
    check(1025, 1125, slop::Quality::Production);
    check((1u << 20) + 1001, 2, slop::Quality::High);
}

TEST_CASE("BC1: any channel weights") {
    const Image image = image_of(make_blocks(32 * 32, 77), 32);
    slop::gpu::Encoder encoder;
    const slop::array<float, 4> weights[] = {{0, 0, 0, 0}, {1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {0.5f, 0.5f, 0.5f, 1}, {16, 0, 0, 1}, {17, 1, 1, 1}, {1000, 1, 0.001f, 1}, {0.3f, 0, 0.7f, 1},
        {1e-20f, 1e-20f, 1e-20f, 1}, {1e20f, 1e20f, 1e20f, 1}, {1e-30f, 1, 1e30f, 1}, {1e-41f, 3e-41f, 1e-41f, 1}, {1e30f, 1e30f, 1e30f, 1}, {-1, 2, std::numeric_limits<float>::infinity(), 1},
        {std::numeric_limits<float>::quiet_NaN(), 1, 1, 1}};
    for(const slop::array<float, 4>& w : weights) {
        for(const slop::Quality tier : all_qualities) {
            for(const slop::ErrorMetric metric : {slop::ErrorMetric::Uniform, slop::ErrorMetric::Perceptual}) {
                for(const u32 threshold : {0u, 128u}) {
                    const slop::EncodeOptions options{.quality = tier, .metric = metric, .channel_weights = w, .alpha = threshold > 0 ? slop::AlphaMode::Cutout : slop::AlphaMode::Blend, .alpha_cutoff = static_cast<u8>(threshold)};
                    INFO(std::string{slop::to_string(tier)} << ", weights " << w[0] << " " << w[1] << " " << w[2] << std::string{metric == slop::ErrorMetric::Perceptual ? " perceptual" : ""} << ", alpha " << threshold);
                    check_same(gpu_encode(encoder, image.view(), options), cpu_encode(image.view(), options));
                }
            }
        }
    }
}

TEST_CASE("BC1: the same bytes every time, from one encoder at changing sizes and tiers") {
    const Image large = image_of(make_blocks(128 * 128, 11), 128);
    const Image small = image_of(make_blocks(20, 12), 5);
    slop::gpu::Encoder encoder;
    for(const slop::Quality tier : all_qualities) {
        const slop::EncodeOptions options{.quality = tier};
        const std::vector<u8> cpu_small = cpu_encode(small.view(), options);
        const std::vector<u8> cpu_large = cpu_encode(large.view(), options);
        for(u32 repeat = 0; repeat < 10; ++repeat) {
            check_same(gpu_encode(encoder, small.view(), options), cpu_small);
            check_same(gpu_encode(encoder, large.view(), options), cpu_large);
        }
    }

    // Moved from: empty, and usable again.
    slop::gpu::Encoder other = std::move(encoder);
    check_same(gpu_encode(other, large.view(), {}), cpu_encode(large.view(), {}));
    check_same(gpu_encode(encoder, small.view(), {}), cpu_encode(small.view(), {}));
    other = std::move(encoder);
    check_same(gpu_encode(other, small.view(), {}), cpu_encode(small.view(), {}));
}

TEST_CASE("BC1: work queued on streams") {
    // Encodes queued behind each other on a stream (one encoder, so one working memory), on two streams at once.
    const Image image = image_of(make_blocks(256 * 64, 21), 256);
    const std::size_t size = slop::compressed_size(slop::Format::BC1, image.width, image.height);
    const DeviceBuffer pixels(image.bytes.size());
    REQUIRE(cudaMemcpy(pixels.data, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    slop::ImageView surface = image.view();
    surface.pixels = pixels.data;
    const DeviceBuffer blocks(size * all_qualities.size() * 2);
    std::array<slop::gpu::Encoder, 2> encoders;
    std::array<cudaStream_t, 2> streams = {};
    for(u32 s = 0; s < 2; ++s) {
        REQUIRE(cudaStreamCreate(&streams[s]) == cudaSuccess);
        REQUIRE(encoders[s].reserve(slop::Format::BC1, slop::PixelType::RGBA8_UNORM, image.width, image.height) == slop::Status::Ok);
    }
    for(std::size_t i = 0; i < all_qualities.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            const slop::EncodeOptions options{.quality = all_qualities[s == 0 ? i : all_qualities.size() - 1 - i]};
            REQUIRE(encoders[s].encode_async(slop::Format::BC1, device_view(surface), {blocks.bytes() + (i * 2 + s) * size, size}, options, streams[s]) == slop::Status::Ok);
        }
    }
    for(const cudaStream_t stream : streams) {
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    }
    std::vector<u8> out(size);
    for(std::size_t i = 0; i < all_qualities.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            REQUIRE(cudaMemcpy(out.data(), blocks.bytes() + (i * 2 + s) * size, size, cudaMemcpyDeviceToHost) == cudaSuccess);
            check_same(out, cpu_encode(image.view(), {.quality = all_qualities[s == 0 ? i : all_qualities.size() - 1 - i]}));
        }
    }
}

TEST_CASE("BC1: bad arguments give the status of slop::encode") {
    slop::gpu::Encoder encoder;
    const std::vector<u8> pixels(64 * 64 * 16);
    std::vector<u8> out(64 * 64, 0xCD);
    const slop::ImageView good{.pixels = pixels.data(), .width = 64, .height = 64};
    const auto check = [&](slop::ImageView surface, std::size_t out_bytes, slop::Status expected) {
        const std::span<u8> blocks(out.data(), out_bytes);
        CHECK(slop::encode(slop::Format::BC1, surface, blocks) == expected);
        CHECK(encoder.encode(slop::Format::BC1, surface, blocks) == expected);
        CHECK(encoder.encode_async(slop::Format::BC1, device_view(surface), device_buffer(blocks)) == expected);
        CHECK(std::all_of(out.begin(), out.end(), [](u8 v) { return v == 0xCD; }));
    };
    const auto changed = [&](auto change) {
        slop::ImageView surface = good;
        change(surface);
        return surface;
    };
    using slop::Status;
    check(changed([](slop::ImageView& s) { s.pixels = nullptr; }), 2048, Status::InvalidImage);
    check(changed([](slop::ImageView& s) { s.width = 0; }), 2048, Status::InvalidImage);
    check(changed([](slop::ImageView& s) { s.height = 0; }), 2048, Status::InvalidImage);
    check(changed([](slop::ImageView& s) { s.row_pitch = 255; }), 2048, Status::InvalidImage);
    check(good, 2047, Status::OutputTooSmall);
    check(good, 0, Status::OutputTooSmall);
    check(changed([](slop::ImageView& s) { s.type = slop::PixelType::RGBA8_SNORM; }), 2048, Status::UnsupportedPixelType);
    check(changed([](slop::ImageView& s) { s.type = slop::PixelType::RGBA16_FLOAT; }), 2048, Status::UnsupportedPixelType);
    check(changed([](slop::ImageView& s) { s.type = static_cast<slop::PixelType>(77); }), 2048, Status::UnsupportedPixelType);
    check(changed([](slop::ImageView& s) { s.width = s.height = 0xFFFFFFFFu; }), 2048, Status::OutputTooSmall);
    CHECK(encoder.last_error() == 0);

    // More than the device has: an error, and the encoder still works.
    CHECK(encoder.reserve(slop::Format::BC1, slop::PixelType::RGBA8_UNORM, 0, 0) == Status::Ok);
    CHECK(encoder.reserve(slop::Format::BC1, slop::PixelType::RGBA8_UNORM, 1u << 20, 1u << 20, slop::Quality::Production, true) == Status::GpuError);
    CHECK(encoder.last_error() == cudaErrorMemoryAllocation);
    CHECK(encoder.reserve(slop::Format::BC1, slop::PixelType::RGBA8_UNORM, 0xFFFFFFFFu, 0xFFFFFFFFu, slop::Quality::Realtime, true) == Status::GpuError);
    CHECK(encoder.reserve(slop::Format::BC1, slop::PixelType::RGBA8_UNORM, 64, 64, slop::Quality::Production, true) == Status::Ok);
    check_same(gpu_encode(encoder, good, {}), cpu_encode(good, {}));
}

TEST_CASE("BC1 to BC7: one encoder for every format") {
    // One slop::gpu::Encoder takes every format, one after the other, with one working memory for all of them.
    const Image ldr = image_of(make_blocks(64 * 32, 77), 64);
    Image snorm = ldr;
    snorm.type = slop::PixelType::RGBA8_SNORM;
    Image hdr;
    hdr.width = 64;
    hdr.height = 32;
    hdr.pitch = hdr.width * 16;
    hdr.type = slop::PixelType::RGBA32_FLOAT;
    hdr.bytes.resize(hdr.pitch * hdr.height);
    for(std::size_t i = 0; i < hdr.bytes.size() / 4; ++i) {
        const float value = static_cast<float>((i * 2654435761u) % 4096u) / 512.0f;  // 0 to 8
        std::memcpy(&hdr.bytes[i * 4], &value, 4);
    }
    slop::gpu::Encoder encoder;
    for(const slop::Quality quality : {slop::Quality::Fast, slop::Quality::Production, slop::Quality::Realtime}) {
        for(const slop::Format format : slop::all_formats) {
            const Image& image = slop::accepts(format, slop::PixelType::RGBA8_UNORM) ? ldr : (slop::accepts(format, slop::PixelType::RGBA8_SNORM) ? snorm : hdr);
            const slop::EncodeOptions options{.quality = quality};
            INFO(slop::to_string(format) << " " << slop::to_string(quality));
            check_same(gpu_encode(encoder, image.view(), options, format), cpu_encode(image.view(), options, format));
            // AlphaMode::Opaque reads every alpha as 255 on both sides (make_blocks' alpha varies).
            const slop::EncodeOptions opaque{.quality = quality, .alpha = slop::AlphaMode::Opaque};
            check_same(gpu_encode(encoder, image.view(), opaque, format), cpu_encode(image.view(), opaque, format));
        }
    }

    using slop::Format;
    using slop::PixelType;
    using slop::Status;
    for(const Format format : slop::all_formats) {
        const Image& image = slop::accepts(format, PixelType::RGBA8_UNORM) ? ldr : (slop::accepts(format, PixelType::RGBA8_SNORM) ? snorm : hdr);
        CHECK(encoder.reserve(format, image.type, 256, 256, slop::Quality::Production, true) == Status::Ok);
        CHECK(encoder.reserve(format, static_cast<PixelType>(77), 64, 64) == Status::UnsupportedPixelType);
    }
    CHECK(encoder.reserve(Format::BC7, PixelType::RGBA16_FLOAT, 64, 64) == Status::UnsupportedPixelType);
    CHECK(encoder.reserve(Format::BC6H_UF16, PixelType::RGBA8_UNORM, 64, 64) == Status::UnsupportedPixelType);
    CHECK(encoder.reserve(static_cast<Format>(99), PixelType::RGBA8_UNORM, 64, 64) == Status::InvalidFormat);
    std::vector<u8> out(slop::compressed_size(Format::BC7, ldr.width, ldr.height));
    CHECK(encoder.encode(static_cast<Format>(99), ldr.view(), out) == Status::InvalidFormat);
    CHECK(encoder.encode_async(static_cast<Format>(99), device_view(ldr.view()), device_buffer(out)) == Status::InvalidFormat);
    CHECK(encoder.last_error() == 0);

    // release() frees the device memory; the encoder still works.
    encoder.release();
    check_same(gpu_encode(encoder, ldr.view(), {.quality = slop::Quality::High}, Format::BC7), cpu_encode(ldr.view(), {.quality = slop::Quality::High}, Format::BC7));
}

auto main(int argc, char** argv) -> int {
    if(!slop::gpu::available()) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    doctest::Context context(argc, argv);
    return context.run();
}
