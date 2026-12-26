// Tests of the CUDA BC6H encoder (include/slop/bc6h_cuda.hpp): the bytes are those of the CPU encoder, in both formats and at
// every tier (locked by the CPU encoder's golden hashes too), for blocks of many kinds, for both types of pixels and whatever
// values they have, for every size, pitch and alignment, and on the host and the device path. The main function is in
// cuda_tests.cpp.

#include <doctest/doctest.h>

#include "cuda_support.hpp"
#include "half.hpp"
#include "hdr_blocks.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <span>

namespace {
    using namespace slop_test;
    using slop::Format;
    using slop::PixelType;
    using hdr::Halves;

    constexpr std::array formats = {Format::BC6H_UF16, Format::BC6H_SF16};
    auto name_of(Format format, Tier tier) -> std::string { return std::string{slop::format_info(format).name} + " " + std::string{slop::tier_name(tier)}; }

    using Half4 = std::array<u16, 4>;
    using Float4 = std::array<f32, 4>;

    // The blocks as pixels, with something in the alpha channel that must not matter.
    auto pixels_of(const std::vector<Halves>& blocks) -> std::vector<Half4> {
        std::vector<Half4> pixels;
        pixels.reserve(blocks.size() * 16);
        Lcg rng{17};
        for(const Halves& h : blocks) {
            for(u32 i = 0; i < 16; ++i) { pixels.push_back({h[i * 3], h[i * 3 + 1], h[i * 3 + 2], static_cast<u16>(rng.next())}); }
        }
        return pixels;
    }
    auto to_floats(const std::vector<Half4>& pixels) -> std::vector<Float4> {
        std::vector<Float4> floats;
        floats.reserve(pixels.size());
        for(const Half4& p : pixels) { floats.push_back({half_to_float(p[0]), half_to_float(p[1]), half_to_float(p[2]), half_to_float(p[3])}); }
        return floats;
    }
    auto hdr_image(const std::vector<Halves>& blocks, u32 columns, u32 width = 0, u32 height = 0, std::size_t pitch = 0) -> Image {
        return image_of(pixels_of(blocks), PixelType::RGBA16_FLOAT, columns, width, height, pitch);
    }

    // The three ways the encoder judges errors: channel weights of 1, any, and whole ones.
    const std::array<slop::EncodeOptions, 3> weightings = {{{}, {.metric = slop::ErrorMetric::Perceptual}, {.channel_weights = {1, 2, 1, 1}}}};

    // Host path against the CPU encoder, at every tier.
    void check_all(const Image& image, Format format, std::span<const slop::EncodeOptions> variants = weightings) {
        slop::gpu::Bc6hEncoder encoder;
        for(const Tier tier : all_tiers) {
            for(slop::EncodeOptions options : variants) {
                options.tier = tier;
                INFO(name_of(format, tier) << ", weighting " << (options.metric == slop::ErrorMetric::Perceptual ? "perceptual" : (options.channel_weights[1] == 2.0f ? "w121" : "uniform")));
                check_same(gpu_encode(encoder, image.surface(), options, format), cpu_encode(image.surface(), options, format), 16);
            }
        }
    }
}

TEST_CASE("BC6H: the golden hashes of the CPU encoder") {
    slop::gpu::Bc6hEncoder encoder;
    for(const hdr::GoldenConfig& config : hdr::golden_configs()) {
        const std::string name = config.name();
        INFO(name);
        const hdr::Golden* found = hdr::golden_hash(name);
        REQUIRE(found != nullptr);
        const Image image = hdr_image(hdr::make_blocks(700, config.is_signed ? 71u : 70u, config.is_signed), 35);
        const auto weighting = static_cast<std::size_t>(config.weighting - hdr::golden_weightings.data());
        slop::EncodeOptions options = weightings[weighting];
        options.tier = config.tier;
        CHECK(hash_of(gpu_encode(encoder, image.surface(), options, config.is_signed ? Format::BC6H_SF16 : Format::BC6H_UF16)) == found->hash);
    }
}

TEST_CASE("BC6H: the bytes of the CPU encoder on many blocks") {
    for(const Format format : formats) { check_all(hdr_image(hdr::make_blocks(256 * 64, 1234, format == Format::BC6H_SF16), 256), format); }
}

TEST_CASE("BC6H: smooth blocks of every width and brightness") {
    // As photos have them: a gradient in a random direction with some noise, or two of them split along a shape. The widths
    // go from a few steps to most of the range, on both sides of what the encoder can judge with exact arithmetic.
    for(const Format format : formats) {
        const bool is_signed = format == Format::BC6H_SF16;
        std::vector<Halves> blocks(256 * 64);
        Lcg rng{is_signed ? 5u : 4u};
        for(Halves& h : blocks) {
            const u32 split = rng.next() % 2 == 0 ? 0u : u32{bc6h::shapes[rng.next() % 32]};
            const int width = 1 << rng.range(2, 14);
            const int noise = std::max(1, width >> rng.range(2, 7));
            std::array<std::array<int, 9>, 2> line{};
            for(auto& l : line) {
                for(u32 c = 0; c < 3; ++c) {
                    l[c] = rng.range(is_signed ? -0x7BFF : 0, 0x7BFF);
                    l[3 + c] = rng.range(-width, width);
                    l[6 + c] = rng.range(-width, width);
                }
            }
            for(u32 c = 0; c < 3; ++c) { line[1][c] = line[0][c] + rng.range(-width, width); }
            for(u32 i = 0; i < 48; ++i) {
                const auto& l = line[(split >> (i / 3)) & 1u];
                const u32 c = i % 3;
                h[i] = hdr::half_of(l[c] + (l[3 + c] * static_cast<int>(i / 3 % 4) + l[6 + c] * static_cast<int>(i / 12)) / 6 + rng.range(-noise, noise), is_signed);
            }
        }
        check_all(hdr_image(blocks, 256), format);
    }
}

TEST_CASE("BC6H: flat blocks, and one that no candidate of Realtime fits") {
    for(const Format format : formats) {
        const bool is_signed = format == Format::BC6H_SF16;
        std::vector<Halves> blocks;
        for(int v = is_signed ? -0x7BFF : 0; v <= 0x7BFF; v += 13) {
            Halves h{};
            for(u32 i = 0; i < 48; ++i) { h[i] = hdr::half_of(i % 3 == 0 ? v : (i % 3 == 1 ? v / 2 : 0x7BFF - std::abs(v)), is_signed); }
            blocks.push_back(h);
        }
        blocks.push_back(hdr::swap_block);
        check_all(hdr_image(blocks, static_cast<u32>(blocks.size())), format);
    }
}

TEST_CASE("BC6H: every value a pixel can have") {
    // Every half: NaN, infinities, negative and subnormal ones too. Then floats: of any bits, and near where halves round.
    std::vector<Half4> halves(1u << 16);
    for(u32 i = 0; i < halves.size(); ++i) { halves[i] = {static_cast<u16>(i), static_cast<u16>(i * 40503u), static_cast<u16>(~i), 0x7E00}; }
    Lcg rng{23};
    std::vector<Float4> any(1u << 16);
    std::vector<Float4> near(1u << 16);
    for(u32 i = 0; i < any.size(); ++i) {
        const f32 middle = half_to_float(static_cast<u16>(i));
        for(u32 c = 0; c < 4; ++c) {
            any[i][c] = std::bit_cast<f32>((rng.next() << 16) ^ rng.next());
            // Between the half and the next one, at the middle (which rounds to even), or a step of a float beside it.
            const u32 bits = std::bit_cast<u32>(middle) + 0x1000u + rng.next() % 3u - 1u;
            near[i][c] = c == 0 ? std::bit_cast<f32>(bits) : half_to_float(static_cast<u16>(i + c));
        }
    }
    for(const Format format : formats) {
        const std::span<const slop::EncodeOptions> uniform{weightings.data(), 1};
        check_all(image_of(halves, PixelType::RGBA16_FLOAT, 64), format, uniform);
        check_all(image_of(any, PixelType::RGBA32_FLOAT, 64), format, uniform);
        check_all(image_of(near, PixelType::RGBA32_FLOAT, 64), format, uniform);
    }
}

TEST_CASE("BC6H: halves as floats give the same blocks") {
    slop::gpu::Bc6hEncoder encoder;
    for(const Format format : formats) {
        const std::vector<Half4> pixels = pixels_of(hdr::make_blocks(64 * 16, 3, format == Format::BC6H_SF16));
        const Image half = image_of(pixels, PixelType::RGBA16_FLOAT, 64);
        const Image full = image_of(to_floats(pixels), PixelType::RGBA32_FLOAT, 64);
        for(const Tier tier : all_tiers) {
            INFO(name_of(format, tier));
            check_same(gpu_encode(encoder, full.surface(), {.tier = tier}, format), gpu_encode(encoder, half.surface(), {.tier = tier}, format), 16);
        }
    }
}

TEST_CASE("BC6H: any channel weights") {
    // (To 1e25, as the header says.)
    const std::array<float, 4> weights[] = {{0, 0, 0, 0}, {1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {0.5f, 0.5f, 0.5f, 1}, {16, 0, 0, 1}, {1000, 1, 0.001f, 1}, {0.3f, 0, 0.7f, 1},
        {1e-20f, 1e-20f, 1e-20f, 1}, {1e-38f, 1e-40f, 1e-42f, 1}, {1e25f, 1e25f, 1e25f, 1}, {1e25f, 1, 1e-25f, 1}, {-1, 1, 1, 1}, {NAN, 1, INFINITY, 1}, {1, 1, 1, 0}};
    slop::gpu::Bc6hEncoder encoder;
    for(const Format format : formats) {
        const Image image = hdr_image(hdr::make_blocks(32 * 32, 77, format == Format::BC6H_SF16), 32);
        for(const std::array<float, 4>& w : weights) {
            for(const slop::ErrorMetric metric : {slop::ErrorMetric::Uniform, slop::ErrorMetric::Perceptual}) {
                for(const Tier tier : all_tiers) {
                    INFO(name_of(format, tier) << ", weights " << w[0] << " " << w[1] << " " << w[2] << (metric == slop::ErrorMetric::Perceptual ? ", perceptual" : ""));
                    const slop::EncodeOptions options{.tier = tier, .metric = metric, .channel_weights = w};
                    check_same(gpu_encode(encoder, image.surface(), options, format), cpu_encode(image.surface(), options, format), 16);
                }
            }
        }
    }
}

TEST_CASE("BC6H: every size, pitch and alignment, on the host and the device path") {
    struct Size {
        u32 width;
        u32 height;
    };
    const std::vector<Half4> halves = pixels_of(hdr::make_blocks(64 * 64, 99, false));
    const std::vector<Float4> floats = to_floats(halves);
    slop::gpu::Bc6hEncoder encoder;
    u32 turn = 0;
    for(const Size size : {Size{1, 1}, Size{2, 3}, Size{4, 4}, Size{5, 4}, Size{3, 17}, Size{127, 1}, Size{1, 130}, Size{34, 63}, Size{129, 130}, Size{256, 255}}) {
        for(const PixelType type : {PixelType::RGBA16_FLOAT, PixelType::RGBA32_FLOAT}) {
            const std::size_t row = static_cast<std::size_t>(size.width) * pixel_bytes(type);
            for(const std::size_t pitch : {row, row + 1, row + 4, row + 12, row + 100, (row + 31) / 16 * 16}) {
                const Format format = formats[turn % 2];
                const slop::EncodeOptions options{.tier = all_tiers[turn++ % all_tiers.size()]};
                const Image image = type == PixelType::RGBA16_FLOAT ? image_of(halves, type, 64, size.width, size.height, pitch) : image_of(floats, type, 64, size.width, size.height, pitch);
                INFO(size.width << " x " << size.height << ", " << pixel_bytes(type) << " bytes, pitch " << pitch << ", " << name_of(format, options.tier));
                const std::vector<u8> cpu = cpu_encode(image.surface(), options, format);
                check_same(gpu_encode(encoder, image.surface(), options, format), cpu, 16);
                check_same(device_encode(encoder, image, options, 0, 0, format), cpu, 16);
                check_same(device_encode(encoder, image, options, 4, 8, format), cpu, 16);
                check_same(device_encode(encoder, image, options, 3, 1, format), cpu, 16);
            }
        }
    }
}

TEST_CASE("BC6H: surfaces of more than one run of blocks") {
    // As in cuda_tests.cpp: runs of 2^20 blocks (Production: 2^18) that end inside a block row, and a block row longer than a
    // run. The surface repeats a few blocks, and so must the output.
    const std::vector<Half4> blocks = pixels_of(hdr::make_blocks(9973, 5, false));
    const Image once = image_of(blocks, PixelType::RGBA16_FLOAT, 9973);
    slop::gpu::Bc6hEncoder encoder;
    const auto check = [&](u32 columns, u32 rows, Tier tier) {
        INFO(columns << " x " << rows << " blocks, " << name_of(Format::BC6H_UF16, tier));
        const Image image = image_of(blocks, PixelType::RGBA16_FLOAT, columns, columns * 4, rows * 4);
        const std::vector<u8> cpu = cpu_encode(once.surface(), {.tier = tier}, Format::BC6H_UF16);
        std::vector<u8> expected(static_cast<std::size_t>(columns) * rows * 16);
        for(std::size_t i = 0; i < expected.size(); ++i) { expected[i] = cpu[i % cpu.size()]; }
        check_same(gpu_encode(encoder, image.surface(), {.tier = tier}, Format::BC6H_UF16), expected, 16);
    };
    for(const Tier tier : all_tiers) { check(1025, tier == Tier::Production ? 600 : 1125, tier); }
    check((1u << 20) + 1001, 1, Tier::High);
}

TEST_CASE("BC6H: the same bytes every time, from one encoder at changing sizes, formats and tiers") {
    const Image large = hdr_image(hdr::make_blocks(128 * 64, 11, true), 128);
    const Image small = hdr_image(hdr::make_blocks(20, 12, false), 5);
    slop::gpu::Bc6hEncoder encoder;
    for(const Tier tier : all_tiers) {
        const slop::EncodeOptions options{.tier = tier};
        const std::vector<u8> cpu_small = cpu_encode(small.surface(), options, Format::BC6H_UF16);
        const std::vector<u8> cpu_large = cpu_encode(large.surface(), options, Format::BC6H_SF16);
        for(u32 repeat = 0; repeat < 10; ++repeat) {
            check_same(gpu_encode(encoder, small.surface(), options, Format::BC6H_UF16), cpu_small, 16);
            check_same(gpu_encode(encoder, large.surface(), options, Format::BC6H_SF16), cpu_large, 16);
        }
    }

    // Moved from: empty, and usable again.
    slop::gpu::Bc6hEncoder other = std::move(encoder);
    check_same(gpu_encode(other, large.surface(), {}, Format::BC6H_SF16), cpu_encode(large.surface(), {}, Format::BC6H_SF16), 16);
    check_same(gpu_encode(encoder, small.surface(), {}, Format::BC6H_UF16), cpu_encode(small.surface(), {}, Format::BC6H_UF16), 16);
    other = std::move(encoder);
    check_same(gpu_encode(other, small.surface(), {}, Format::BC6H_UF16), cpu_encode(small.surface(), {}, Format::BC6H_UF16), 16);
}

TEST_CASE("BC6H: work queued on streams") {
    // Encodes queued behind each other on a stream (one encoder, so one working memory), on two streams at once: one of UF16,
    // one of SF16.
    const Image image = hdr_image(hdr::make_blocks(256 * 32, 21, true), 256);
    const std::size_t size = slop::compressed_size(Format::BC6H_UF16, image.width, image.height);
    const DeviceBuffer pixels(image.bytes.size());
    REQUIRE(cudaMemcpy(pixels.data, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    slop::Surface surface = image.surface();
    surface.pixels = pixels.data;
    const DeviceBuffer blocks(size * all_tiers.size() * 2);
    std::array<slop::gpu::Bc6hEncoder, 2> encoders;
    std::array<cudaStream_t, 2> streams = {};
    for(u32 s = 0; s < 2; ++s) {
        REQUIRE(cudaStreamCreate(&streams[s]) == cudaSuccess);
        REQUIRE(encoders[s].reserve(formats[s], image.type, image.width, image.height) == slop::Status::Ok);
    }
    const auto tier_of = [](std::size_t i, u32 s) { return all_tiers[s == 0 ? i : all_tiers.size() - 1 - i]; };
    for(std::size_t i = 0; i < all_tiers.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            REQUIRE(encoders[s].encode_device(formats[s], surface, {blocks.bytes() + (i * 2 + s) * size, size}, {.tier = tier_of(i, s)}, streams[s]) == slop::Status::Ok);
        }
    }
    for(const cudaStream_t stream : streams) {
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    }
    for(std::size_t i = 0; i < all_tiers.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            std::vector<u8> out(size);
            REQUIRE(cudaMemcpy(out.data(), blocks.bytes() + (i * 2 + s) * size, out.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            check_same(out, cpu_encode(image.surface(), {.tier = tier_of(i, s)}, formats[s]), 16);
        }
    }
}

TEST_CASE("BC6H: bad arguments give the status of slop::encode") {
    slop::gpu::Bc6hEncoder encoder;
    const std::vector<u8> pixels(64 * 64 * 16);
    std::vector<u8> out(64 * 64, 0xCD);
    const slop::Surface good{.pixels = pixels.data(), .width = 64, .height = 64, .type = PixelType::RGBA16_FLOAT};
    const auto check = [&](Format format, slop::Surface surface, std::size_t out_bytes, slop::Status expected) {
        const std::span<u8> blocks(out.data(), out_bytes);
        CHECK(slop::encode(format, surface, blocks) == expected);
        CHECK(encoder.encode(format, surface, blocks) == expected);
        CHECK(encoder.encode_device(format, surface, blocks) == expected);
        CHECK(std::all_of(out.begin(), out.end(), [](u8 v) { return v == 0xCD; }));
    };
    const auto changed = [&](auto change) {
        slop::Surface surface = good;
        change(surface);
        return surface;
    };
    using slop::Status;
    for(const Format format : formats) {
        check(format, changed([](slop::Surface& s) { s.pixels = nullptr; }), 4096, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.width = 0; }), 4096, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.height = 0; }), 4096, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.row_pitch = 511; }), 4096, Status::InvalidSurface);
        check(format, good, 4095, Status::OutputTooSmall);
        check(format, good, 0, Status::OutputTooSmall);
        check(format, changed([](slop::Surface& s) { s.type = PixelType::RGBA8_UNORM; }), 4096, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.type = static_cast<PixelType>(77); }), 4096, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.width = s.height = 0xFFFFFFFFu; }), 4096, Status::OutputTooSmall);
        CHECK(encoder.reserve(format, PixelType::RGBA8_UNORM, 64, 64) == Status::UnsupportedPixelType);
        CHECK(encoder.reserve(format, static_cast<PixelType>(77), 64, 64) == Status::UnsupportedPixelType);
    }
    check(static_cast<Format>(99), good, 4096, Status::InvalidFormat);
    // Formats of other encoders.
    for(const Format format : {Format::BC1, Format::BC5_UNORM, Format::BC7}) {
        CHECK(encoder.encode(format, good, out) == Status::InvalidFormat);
        CHECK(encoder.encode_device(format, good, out) == Status::InvalidFormat);
        CHECK(encoder.reserve(format, PixelType::RGBA16_FLOAT, 64, 64) == Status::InvalidFormat);
    }
    CHECK(encoder.last_error() == 0);

    // More than the device has: an error, and the encoder still works.
    CHECK(encoder.reserve(Format::BC6H_UF16, PixelType::RGBA32_FLOAT, 0, 0) == Status::Ok);
    CHECK(encoder.reserve(Format::BC6H_UF16, PixelType::RGBA32_FLOAT, 1u << 20, 1u << 20, Tier::Production, true) == Status::GpuError);
    CHECK(encoder.last_error() == cudaErrorMemoryAllocation);
    CHECK(encoder.reserve(Format::BC6H_UF16, PixelType::RGBA32_FLOAT, 64, 64, Tier::Production, true) == Status::Ok);
    check_same(gpu_encode(encoder, good, {}, Format::BC6H_UF16), cpu_encode(good, {}, Format::BC6H_UF16), 16);
}
