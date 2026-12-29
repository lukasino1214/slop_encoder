// Tests of the CUDA BC7 encoder (include/slop/gpu.hpp): the bytes are those of the CPU encoder at every tier, with every
// weighting and mode mask (locked by the CPU encoder's golden hashes too), for blocks of many kinds, for every size, pitch and
// alignment, and on the host and the device path. The main function is in cuda_tests.cpp.

#include <doctest/doctest.h>

#include "bc7_blocks.hpp"
#include "cuda_support.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace {
    using namespace slop_test;
    using slop::Format;
    using rgba_blocks::flatten;
    using rgba_blocks::golden_weightings;

    auto name_of(const slop::EncodeOptions& options) -> std::string {
        char text[128];
        const auto& w = options.channel_weights;
        std::snprintf(text, sizeof text, "%s%s, weights %g %g %g %g, modes %02x", slop::to_string(options.quality), options.metric == slop::ErrorMetric::Perceptual ? " perceptual" : "", static_cast<double>(w[0]),
            static_cast<double>(w[1]), static_cast<double>(w[2]), static_cast<double>(w[3]), static_cast<unsigned>(options.bc7.mode_mask));
        return text;
    }

    // Host path against the CPU encoder, at every tier.
    void check_all(slop::gpu::Encoder& encoder, const Image& image, slop::EncodeOptions options) {
        for(const Quality tier : all_qualities) {
            options.quality = tier;
            INFO(name_of(options));
            check_same(gpu_encode(encoder, image.view(), options, Format::BC7), cpu_encode(image.view(), options, Format::BC7), 16);
        }
    }
    // With exact errors with and without alpha, and with rounded ones.
    void check_weightings(const Image& image) {
        slop::gpu::Encoder encoder;
        for(const auto& weighting : golden_weightings) { check_all(encoder, image, {.channel_weights = rgba_blocks::channel_weights(weighting.w)}); }
        check_all(encoder, image, {.metric = slop::ErrorMetric::Perceptual});
    }
    auto test_image(u32 seed, u32 columns, u32 rows) -> Image { return image_of(flatten(rgba_blocks::make_blocks(seed, columns * rows)), columns); }
}

TEST_CASE("BC7: the golden hashes of the CPU encoder") {
    slop::gpu::Encoder encoder;
    const Image image = image_of(rgba_blocks::golden_pixels(), 35);
    for(const rgba_blocks::GoldenConfig& config : rgba_blocks::golden_configs()) {
        const std::string name = config.name();
        INFO(name);
        const rgba_blocks::Golden* found = rgba_blocks::golden_hash(name);
        REQUIRE(found != nullptr);
        const slop::EncodeOptions options{.quality = config.tier, .channel_weights = rgba_blocks::channel_weights(config.weighting->w), .bc7 = {.mode_mask = config.mask}};
        CHECK(hash_of(gpu_encode(encoder, image.view(), options, Format::BC7)) == found->hash);
    }
}

TEST_CASE("BC7: the bytes of the CPU encoder on many blocks") { check_weightings(test_image(1234, 256, 64)); }

TEST_CASE("BC7: blocks of one colour, and nearly") {
    // Every value in every channel, opaque and not; then the same with one pixel a step off.
    std::vector<u32> pixels;
    Lcg rng{31};
    for(const bool off : {false, true}) {
        for(int v = 0; v < 256; ++v) {
            for(const u32 colour : {rgba(v, v, v, 255), rgba(v, 255 - v, v / 2, 255), rgba(rng.range(0, 255), v, rng.range(0, 255), 255), rgba(v, v, v, v), rgba(12, 200, 90, v), rgba(v, 3, 250, 254)}) {
                const u32 at = off ? rng.next() % 16 : 16;
                for(u32 i = 0; i < 16; ++i) { pixels.push_back(i == at ? colour ^ (1u << (8 * (rng.next() % 4))) : colour); }
            }
        }
    }
    check_weightings(image_of(pixels, 64));
}

TEST_CASE("BC7: ramps and cut-outs in alpha, and blocks of extremes") {
    std::vector<u32> pixels;
    Lcg rng{32};
    const auto noise = [&rng](int v, int by) { return std::clamp(v + rng.range(-by, by), 0, 255); };
    // Alpha as a ramp over colours of its own or over one colour; from a wide range to the last few steps below opaque.
    for(u32 b = 0; b < 1024; ++b) {
        const int from = b % 4 == 0 ? rng.range(248, 255) : rng.range(0, 255);
        const int step = rng.range(-20, 20);
        const int base = rng.range(0, 255);
        const int spread = b % 3 == 0 ? 0 : rng.range(1, 40);
        for(int i = 0; i < 16; ++i) {
            const int along = b % 2 == 0 ? i % 4 : i / 4;
            pixels.push_back(rgba(noise(base, spread), noise(255 - base, spread), noise(base / 2, spread), b % 4 == 0 ? noise(from, 2) : std::clamp(from + along * step, 0, 255)));
        }
    }
    // Alpha of 0 and 255 only, along an edge.
    for(u32 b = 0; b < 1024; ++b) {
        const int nx = rng.range(-4, 4);
        const int ny = rng.range(-4, 4);
        const int d = rng.range(-12, 12);
        const int base = rng.range(20, 235);
        for(int i = 0; i < 16; ++i) { pixels.push_back(rgba(noise(base, 15), noise(base, 15), noise(255 - base, 15), nx * (i % 4) + ny * (i / 4) > d ? 255 : 0)); }
    }
    // Only 0 and 255 in every channel: the largest errors there are.
    for(u32 b = 0; b < 2048; ++b) {
        const u32 opaque = b % 2 == 0 ? 0xFF000000u : 0u;
        for(u32 i = 0; i < 16; ++i) {
            const u32 bits = rng.next();
            pixels.push_back(opaque | ((bits & 1u) * 0xFFu) | ((bits >> 1 & 1u) * 0xFF00u) | ((bits >> 2 & 1u) * 0xFF0000u) | ((bits >> 3 & 1u) * 0xFF000000u));
        }
    }
    check_weightings(image_of(pixels, 64));
}

TEST_CASE("BC7: every mode by itself, and other masks") {
    const Image image = test_image(55, 64, 24);
    slop::gpu::Encoder encoder;
    std::vector<u8> masks;
    for(u32 m = 0; m < 8; ++m) {
        masks.push_back(static_cast<u8>(1u << m));
        masks.push_back(static_cast<u8>(~(1u << m)));
    }
    // 0: every mode. Then: the opaque ones; pairs whose first step is a fallback; what is left without the modes Realtime tries.
    for(const u8 mask : {u8{0x00}, u8{0x0F}, u8{0x05}, u8{0x30}, u8{0x0C}, u8{0x84}, u8{0x0D}, u8{0x8D}, u8{0x28}}) { masks.push_back(mask); }
    for(const u8 mask : masks) {
        for(const auto* weighting : {&golden_weightings[0], &golden_weightings[1], &golden_weightings[2]}) { check_all(encoder, image, {.channel_weights = rgba_blocks::channel_weights(weighting->w), .bc7 = {.mode_mask = mask}}); }
    }
}

TEST_CASE("BC7: any channel weights") {
    // Some that add up to 16 or just above, where the CPU encoder's integer totals end; very small and very large ones, also
    // together; and those that both encoders replace.
    const slop::array<float, 4> weights[] = {{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 1}, {0, 1, 0, 1}, {1, 0, 1, 1}, {4, 4, 4, 4}, {13, 1, 1, 1}, {5, 5, 5, 2}, {16, 0, 0, 0}, {16, 0, 0, 1}, {4, 4, 4, 4.0001f},
        {0.5f, 0.5f, 0.5f, 0.5f}, {1000, 1, 0.001f, 1}, {0.3f, 0, 0.7f, 2}, {0.001f, 0.001f, 0.001f, 0.001f}, {0.001f, 0.003f, 0.01f, 0.001f}, {1e13f, 1e13f, 1e13f, 1e13f}, {1e13f, 1, 0.001f, 1}, {1, 0.001f, 1, 1e13f}, {1e-37f, 1e-37f, 1e-37f, 1e-37f},
        {1e-20f, 3e-20f, 1e-19f, 1e-20f}, {1e25f, 1, 1e-25f, 1},
        {7e28f, 7e28f, 7e28f, 7e28f}, {1e38f, 1, 1, 1e38f}, {-1, 1, 1, 1}, {NAN, 1, INFINITY, 1}, {1, 1, 1, -INFINITY}, {1, 1, 1, 1000}};
    const Image image = test_image(77, 32, 24);
    slop::gpu::Encoder encoder;
    for(const slop::array<float, 4>& w : weights) {
        for(const slop::ErrorMetric metric : {slop::ErrorMetric::Uniform, slop::ErrorMetric::Perceptual}) { check_all(encoder, image, {.metric = metric, .channel_weights = w}); }
    }
}

TEST_CASE("BC7: a valid block whatever the weights") {
    // Weights and masks for which bc7_cuda.hpp does not promise the CPU encoder's bytes: the encoder may find no candidate for a
    // block, but never leaves one out or writes one without a mode.
    const Image image = test_image(78, 64, 24);
    slop::gpu::Encoder encoder;
    for(const slop::array<float, 4>& w : {slop::array<float, 4>{1e-20f, 1e-20f, 1e-20f, 1e-20f}, {1e-38f, 1e-38f, 1e-38f, 1e-38f}, {1e-38f, 1e-40f, 1e-42f, 1e-41f}, {1, 1e-30f, 1e-38f, 1e-44f}, {1e-8f, 0, 1e-8f, 7e28f}, {1e25f, 1, 1e-25f, 1}}) {
        for(const slop::Quality tier : all_qualities) {
            for(const u32 mask : {0xFFu, 0x0Fu, 0x02u, 0x04u, 0x80u, 0xBFu}) {
                const slop::EncodeOptions options{.quality = tier, .channel_weights = w, .bc7 = {.mode_mask = static_cast<u8>(mask)}};
                INFO(name_of(options) << ", mask " << mask);
                const std::vector<u8> out = gpu_encode(encoder, image.view(), options, Format::BC7);
                u32 without = 0;
                for(std::size_t at = 0; at < out.size(); at += 16) { without += out[at] == 0 ? 1u : 0u; }
                CHECK(without == 0);
            }
        }
    }
}

TEST_CASE("BC7: every size, pitch and alignment, on the host and the device path") {
    struct Size {
        u32 width;
        u32 height;
    };
    const std::vector<u32> pixels = flatten(rgba_blocks::make_blocks(99, 64 * 64));
    slop::gpu::Encoder encoder;
    u32 turn = 0;
    for(const Size size : {Size{1, 1}, Size{2, 3}, Size{4, 4}, Size{5, 4}, Size{3, 17}, Size{127, 1}, Size{1, 130}, Size{34, 63}, Size{129, 130}, Size{256, 255}}) {
        const std::size_t row = static_cast<std::size_t>(size.width) * 4;
        for(const std::size_t pitch : {row, row + 1, row + 4, row + 12, row + 100, (row + 31) / 16 * 16}) {
            const slop::EncodeOptions options{.quality = all_qualities[turn % all_qualities.size()], .channel_weights = rgba_blocks::channel_weights(golden_weightings[turn / 5 % 2].w)};
            ++turn;
            const Image image = image_of(pixels, 64, size.width, size.height, pitch);
            INFO(size.width << " x " << size.height << ", pitch " << pitch << ", " << name_of(options));
            const std::vector<u8> cpu = cpu_encode(image.view(), options, Format::BC7);
            check_same(gpu_encode(encoder, image.view(), options, Format::BC7), cpu, 16);
            check_same(device_encode(encoder, image, options, 0, 0, Format::BC7), cpu, 16);
            check_same(device_encode(encoder, image, options, 4, 8, Format::BC7), cpu, 16);
            check_same(device_encode(encoder, image, options, 3, 1, Format::BC7), cpu, 16);
        }
    }
}

TEST_CASE("BC7: surfaces of more than one run of blocks") {
    // As in cuda_tests.cpp: runs of 2^20 blocks in Realtime and of 2^18 in the other tiers, which end inside a block row, and a
    // block row longer than a run. The surface repeats a few blocks, and so must the output.
    const std::vector<u32> blocks = flatten(rgba_blocks::make_blocks(5, 9973));
    const Image once = image_of(blocks, 9973);
    slop::gpu::Encoder encoder;
    const auto check = [&](u32 columns, u32 rows, const slop::EncodeOptions& options) {
        INFO(columns << " x " << rows << " blocks, " << name_of(options));
        const Image image = image_of(blocks, columns, columns * 4, rows * 4);
        const std::vector<u8> cpu = cpu_encode(once.view(), options, Format::BC7);
        std::vector<u8> expected(static_cast<std::size_t>(columns) * rows * 16);
        for(std::size_t i = 0; i < expected.size(); ++i) { expected[i] = cpu[i % cpu.size()]; }
        check_same(gpu_encode(encoder, image.view(), options, Format::BC7), expected, 16);
    };
    for(const Quality tier : all_qualities) { check(1025, tier == Quality::Realtime ? 1125 : 600, {.quality = tier}); }
    check((1u << 18) + 1001, 1, {.quality = Quality::High, .metric = slop::ErrorMetric::Perceptual});
}

TEST_CASE("BC7: the same bytes every time, from one encoder at changing sizes, tiers, weights and masks") {
    // (Whatever an encode leaves in the working memory, the next one must not see it.)
    const Image large = test_image(11, 128, 64);
    const Image small = test_image(12, 5, 4);
    slop::gpu::Encoder encoder;
    std::vector<slop::EncodeOptions> variants;
    for(const Quality tier : all_qualities) {
        for(const u8 mask : {u8{0xFF}, u8{0x5B}}) {
            variants.push_back({.quality = tier, .bc7 = {.mode_mask = mask}});
            variants.push_back({.quality = tier, .metric = slop::ErrorMetric::Perceptual, .bc7 = {.mode_mask = mask}});
        }
    }
    std::vector<std::vector<u8>> cpu_small;
    std::vector<std::vector<u8>> cpu_large;
    for(const slop::EncodeOptions& options : variants) {
        cpu_small.push_back(cpu_encode(small.view(), options, Format::BC7));
        cpu_large.push_back(cpu_encode(large.view(), options, Format::BC7));
    }
    Lcg rng{13};
    for(u32 repeat = 0; repeat < 300; ++repeat) {
        const std::size_t v = rng.next() % variants.size();
        const bool is_small = rng.next() % 3 == 0;
        INFO((is_small ? "small, " : "large, ") << name_of(variants[v]));
        check_same(gpu_encode(encoder, (is_small ? small : large).view(), variants[v], Format::BC7), is_small ? cpu_small[v] : cpu_large[v], 16);
    }

    // Moved from: empty, and usable again.
    slop::gpu::Encoder other = std::move(encoder);
    check_same(gpu_encode(other, large.view(), variants[8], Format::BC7), cpu_large[8], 16);
    check_same(gpu_encode(encoder, small.view(), variants[8], Format::BC7), cpu_small[8], 16);
    other = std::move(encoder);
    check_same(gpu_encode(other, small.view(), variants[8], Format::BC7), cpu_small[8], 16);
}

TEST_CASE("BC7: work queued on streams") {
    // Encodes queued behind each other on a stream (one encoder, so one working memory), on two streams at once.
    const Image image = test_image(21, 256, 32);
    const std::size_t size = slop::compressed_size(Format::BC7, image.width, image.height);
    const DeviceBuffer pixels(image.bytes.size());
    REQUIRE(cudaMemcpy(pixels.data, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    slop::ImageView surface = image.view();
    surface.pixels = pixels.data;
    const DeviceBuffer blocks(size * all_qualities.size() * 2);
    std::array<slop::gpu::Encoder, 2> encoders;
    std::array<cudaStream_t, 2> streams = {};
    for(u32 s = 0; s < 2; ++s) {
        REQUIRE(cudaStreamCreate(&streams[s]) == cudaSuccess);
        REQUIRE(encoders[s].reserve(Format::BC7, slop::PixelType::RGBA8_UNORM, image.width, image.height) == slop::Status::Ok);
    }
    const auto options_of = [](std::size_t i, u32 s) { return slop::EncodeOptions{.quality = all_qualities[s == 0 ? i : all_qualities.size() - 1 - i], .metric = s == 0 ? slop::ErrorMetric::Uniform : slop::ErrorMetric::Perceptual}; };
    for(std::size_t i = 0; i < all_qualities.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) { REQUIRE(encoders[s].encode_async(Format::BC7, device_view(surface), {blocks.bytes() + (i * 2 + s) * size, size}, options_of(i, s), streams[s]) == slop::Status::Ok); }
    }
    for(const cudaStream_t stream : streams) {
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    }
    std::vector<u8> out(size);
    for(std::size_t i = 0; i < all_qualities.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            REQUIRE(cudaMemcpy(out.data(), blocks.bytes() + (i * 2 + s) * size, size, cudaMemcpyDeviceToHost) == cudaSuccess);
            check_same(out, cpu_encode(image.view(), options_of(i, s), Format::BC7), 16);
        }
    }
}

TEST_CASE("BC7: bad arguments give the status of slop::encode") {
    slop::gpu::Encoder encoder;
    const std::vector<u8> pixels(64 * 64 * 16);
    std::vector<u8> out(64 * 64, 0xCD);
    const slop::ImageView good{.pixels = pixels.data(), .width = 64, .height = 64};
    const auto check = [&](slop::ImageView surface, std::size_t out_bytes, slop::Status expected) {
        const std::span<u8> blocks(out.data(), out_bytes);
        CHECK(slop::encode(Format::BC7, surface, blocks) == expected);
        CHECK(encoder.encode(Format::BC7, surface, blocks) == expected);
        CHECK(encoder.encode_async(Format::BC7, device_view(surface), device_buffer(blocks)) == expected);
        CHECK(std::all_of(out.begin(), out.end(), [](u8 v) { return v == 0xCD; }));
    };
    const auto changed = [&](auto change) {
        slop::ImageView surface = good;
        change(surface);
        return surface;
    };
    using slop::Status;
    check(changed([](slop::ImageView& s) { s.pixels = nullptr; }), 4096, Status::InvalidImage);
    check(changed([](slop::ImageView& s) { s.width = 0; }), 4096, Status::InvalidImage);
    check(changed([](slop::ImageView& s) { s.height = 0; }), 4096, Status::InvalidImage);
    check(changed([](slop::ImageView& s) { s.row_pitch = 255; }), 4096, Status::InvalidImage);
    check(good, 4095, Status::OutputTooSmall);
    check(good, 0, Status::OutputTooSmall);
    check(changed([](slop::ImageView& s) { s.type = slop::PixelType::RGBA8_SNORM; }), 4096, Status::UnsupportedPixelType);
    check(changed([](slop::ImageView& s) { s.type = slop::PixelType::RGBA16_FLOAT; }), 4096, Status::UnsupportedPixelType);
    check(changed([](slop::ImageView& s) { s.type = static_cast<slop::PixelType>(77); }), 4096, Status::UnsupportedPixelType);
    check(changed([](slop::ImageView& s) { s.width = s.height = 0xFFFFFFFFu; }), 4096, Status::OutputTooSmall);
    CHECK(encoder.last_error() == 0);

    // A tier past the last one is read as Production.
    const Image image = test_image(3, 32, 8);
    check_same(gpu_encode(encoder, image.view(), {.quality = static_cast<Quality>(200)}, Format::BC7), cpu_encode(image.view(), {.quality = Quality::Production}, Format::BC7), 16);

    // More than the device has: an error, and the encoder still works.
    CHECK(encoder.reserve(Format::BC7, slop::PixelType::RGBA8_UNORM, 0, 0) == Status::Ok);
    CHECK(encoder.reserve(Format::BC7, slop::PixelType::RGBA8_UNORM, 1u << 20, 1u << 20, Quality::Production, true) == Status::GpuError);
    CHECK(encoder.last_error() == cudaErrorMemoryAllocation);
    CHECK(encoder.reserve(Format::BC7, slop::PixelType::RGBA8_UNORM, 64, 64, Quality::Production, true) == Status::Ok);
    check_same(gpu_encode(encoder, good, {}, Format::BC7), cpu_encode(good, {}, Format::BC7), 16);
}
