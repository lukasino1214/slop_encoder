// Tests of the CUDA BC4 and BC5 encoder (include/slop/bc45_cuda.hpp): the bytes are those of the CPU encoder, in every
// format and at every tier (locked by the CPU kernels' golden hashes too), for blocks of every range of values, for every
// size, pitch and alignment, and on the host and the device path. The main function is in cuda_tests.cpp.

#include <doctest/doctest.h>

#include "channel_blocks.hpp"
#include "cuda_support.hpp"

#include <algorithm>
#include <span>

namespace {
    using namespace slop_test;
    using slop::Format;

    constexpr std::array formats = {Format::BC4_UNORM, Format::BC4_SNORM, Format::BC5_UNORM, Format::BC5_SNORM};

    auto is_snorm(Format format) -> bool { return format == Format::BC4_SNORM || format == Format::BC5_SNORM; }
    auto with_type(Image image, Format format) -> Image {
        image.type = is_snorm(format) ? slop::PixelType::RGBA8_SNORM : slop::PixelType::RGBA8_UNORM;
        return image;
    }
    auto name_of(Format format, Tier tier) -> std::string { return std::string{slop::format_info(format).name} + " " + std::string{slop::tier_name(tier)}; }

    // Host path against the CPU encoder, in every format and at every tier.
    void check_all(const Image& image) {
        slop::gpu::Bc45Encoder encoder;
        for(const Format format : formats) {
            const Image typed = with_type(image, format);
            for(const Tier tier : all_tiers) {
                INFO(name_of(format, tier));
                check_same(gpu_encode(encoder, typed.surface(), {.tier = tier}, format), cpu_encode(typed.surface(), {.tier = tier}, format));
            }
        }
    }

    // One block for every range of values [low, high], with low and high in it and the other 14 values as `value` gives them
    // from the range and a random number. The second channel has the range the other way round (255 - high to 255 - low).
    template<typename Value>
    auto blocks_of_every_range(u32 seed, const Value& value) -> std::vector<u32> {
        std::vector<u32> pixels;
        pixels.reserve(256 * 257 / 2 * 16);
        Lcg rng{seed};
        for(int low = 0; low < 256; ++low) {
            for(int high = low; high < 256; ++high) {
                const u32 at_low = rng.next() % 16;
                const u32 at_high = (at_low + 1 + rng.next() % 15) % 16;
                for(u32 i = 0; i < 16; ++i) {
                    const int v = i == at_low ? low : (i == at_high ? high : value(low, high, i, rng));
                    const int w = i == at_high ? low : (i == at_low ? high : value(low, high, i, rng));
                    pixels.push_back(rgba(v, 255 - w, 0, 0));
                }
            }
        }
        return pixels;
    }
}

TEST_CASE("BC4 and BC5: the golden hashes of the CPU kernels") {
    // The channels with golden hashes, R and A, as R and G: BC4 has the first one's blocks, BC5 both.
    std::vector<u32> blocks = make_channel_blocks(700, 7);
    std::vector<u32> swapped = blocks;
    for(std::size_t i = 0; i < blocks.size(); ++i) {
        const u32 r = blocks[i] & 0xFFu;
        const u32 a = blocks[i] >> 24;
        blocks[i] = r | (a << 8);
        swapped[i] = a | (r << 8);
    }
    slop::gpu::Bc45Encoder encoder;
    for(const ChannelConfig& config : all_channel_configs()) {
        const std::string name = describe(config);
        INFO(name);
        const auto found = std::find_if(std::begin(channel_golden), std::end(channel_golden), [&](const Golden& g) { return name == g.config; });
        REQUIRE(found != std::end(channel_golden));
        const Format bc4 = config.snorm ? Format::BC4_SNORM : Format::BC4_UNORM;
        const Format bc5 = config.snorm ? Format::BC5_SNORM : Format::BC5_UNORM;
        CHECK(hash_of(gpu_encode(encoder, with_type(image_of(config.channel == 0 ? blocks : swapped, 35), bc4).surface(), {.tier = config.tier}, bc4)) == found->hash);
        const std::vector<u8> both = gpu_encode(encoder, with_type(image_of(blocks, 35), bc5).surface(), {.tier = config.tier}, bc5);
        std::vector<u8> half;
        for(std::size_t i = config.channel == 0 ? 0 : 8; i < both.size(); i += 16) { half.insert(half.end(), &both[i], &both[i] + 8); }
        CHECK(hash_of(half) == found->hash);
    }
}

TEST_CASE("BC4 and BC5: the bytes of the CPU encoder on many blocks") { check_all(image_of(make_channel_blocks(256 * 128, 1234), 256)); }

TEST_CASE("BC4 and BC5: every range of values") {
    // 257 * 128 blocks each. The ranges with 0 or 255 take the slow pass of the search, and with narrow ranges near them the
    // later stages do.
    SUBCASE("any values") {
        check_all(image_of(blocks_of_every_range(1, [](int low, int high, u32, Lcg& rng) { return rng.range(low, high); }), 257));
    }
    SUBCASE("a gradient") {
        check_all(image_of(blocks_of_every_range(2, [](int low, int high, u32 i, Lcg& rng) { return std::clamp(low + (high - low) * static_cast<int>(i) / 15 + rng.range(-2, 2), low, high); }), 257));
    }
    SUBCASE("two clusters") {
        check_all(image_of(blocks_of_every_range(3,
                               [](int low, int high, u32 i, Lcg& rng) {
                                   const int off = rng.range(0, (high - low) / 6);
                                   return i % 2 == 0 ? low + off : high - off;
                               }),
            257));
    }
    SUBCASE("values between the palette entries") {
        // As far as can be from the palette of the range: errors of up to 16 * 18^2 in the 8-value mode, which the searches start
        // from.
        check_all(image_of(blocks_of_every_range(4, [](int low, int high, u32, Lcg& rng) { return low + (high - low) * (2 * rng.range(0, 6) + 1) / 14; }), 257));
    }
    SUBCASE("0 and 255 among the values") {
        // Every range as the inner one of the 6-value mode.
        check_all(image_of(blocks_of_every_range(5,
                               [](int low, int high, u32 i, Lcg& rng) {
                                   if(i < 4) { return rng.next() % 2 == 0 ? 0 : 255; }
                                   return rng.range(low, high);
                               }),
            257));
    }
}

TEST_CASE("BC4 and BC5: images with nothing to search") {
    // Solid blocks, and blocks of up to 8 values in a row, have no error at Realtime already.
    std::vector<u32> blocks(64 * 64 * 16);
    Lcg rng{8};
    for(std::size_t b = 0; b < blocks.size(); b += 16) {
        const int low = rng.range(0, 248);
        const int most = b % 32 == 0 ? 0 : 7;
        for(std::size_t i = 0; i < 16; ++i) { blocks[b + i] = rgba(low + rng.range(0, most), 255 - low - rng.range(0, most), 0, 0); }
    }
    check_all(image_of(blocks, 64));
}

TEST_CASE("BC4 and BC5: every size, pitch and alignment, on the host and the device path") {
    struct Size {
        u32 width;
        u32 height;
    };
    const std::vector<u32> blocks = make_channel_blocks(64 * 64, 99);
    slop::gpu::Bc45Encoder encoder;
    u32 turn = 0;
    for(const Size size : {Size{1, 1}, Size{2, 3}, Size{4, 4}, Size{5, 4}, Size{3, 17}, Size{127, 1}, Size{1, 130}, Size{34, 63}, Size{129, 130}, Size{256, 255}}) {
        for(const u32 padding : {0u, 1u, 4u, 12u, 100u}) {
            for(const Format format : formats) {
                const std::size_t pitch = static_cast<std::size_t>(size.width) * 4 + padding;
                const Image image = with_type(image_of(blocks, 64, size.width, size.height, pitch), format);
                const slop::EncodeOptions options{.tier = all_tiers[turn++ % all_tiers.size()]};
                INFO(size.width << " x " << size.height << ", pitch " << pitch << ", " << name_of(format, options.tier));
                const std::vector<u8> cpu = cpu_encode(image.surface(), options, format);
                check_same(gpu_encode(encoder, image.surface(), options, format), cpu);
                check_same(device_encode(encoder, image, options, 0, 0, format), cpu);
                check_same(device_encode(encoder, image, options, 4, 8, format), cpu);
                check_same(device_encode(encoder, image, options, 3, 1, format), cpu);
            }
        }
        // Rows of a multiple of 16 bytes: the fast loads.
        for(const Format format : formats) {
            const Image image = with_type(image_of(blocks, 64, size.width, size.height, (static_cast<std::size_t>(size.width) * 4 + 31) / 16 * 16), format);
            check_same(device_encode(encoder, image, {.tier = slop::Tier::High}, 0, 0, format), cpu_encode(image.surface(), {.tier = slop::Tier::High}, format));
        }
    }
}

TEST_CASE("BC4 and BC5: surfaces of more than one run of blocks") {
    // As in cuda_tests.cpp: runs of 2^20 blocks that end inside a block row, and a block row longer than a run. The surface
    // repeats a few blocks, and so must the output.
    const std::vector<u32> blocks = make_channel_blocks(9973, 5);
    const Image once = image_of(blocks, 9973);
    slop::gpu::Bc45Encoder encoder;
    const auto check = [&](u32 columns, u32 rows, Format format, Tier tier) {
        INFO(columns << " x " << rows << " blocks, " << name_of(format, tier));
        const Image image = image_of(blocks, columns, columns * 4, rows * 4);
        const std::vector<u8> cpu = cpu_encode(once.surface(), {.tier = tier}, format);
        std::vector<u8> expected(static_cast<std::size_t>(columns) * rows * slop::format_info(format).block_bytes);
        for(std::size_t i = 0; i < expected.size(); ++i) { expected[i] = cpu[i % cpu.size()]; }
        check_same(gpu_encode(encoder, image.surface(), {.tier = tier}, format), expected);
    };
    for(const Tier tier : all_tiers) { check(1025, 1125, Format::BC5_UNORM, tier); }
    check(1025, 1125, Format::BC4_UNORM, Tier::Production);
    check((1u << 20) + 1001, 2, Format::BC5_UNORM, Tier::High);
}

TEST_CASE("BC4 and BC5: the same bytes every time, from one encoder at changing sizes, formats and tiers") {
    const Image large = image_of(make_channel_blocks(128 * 128, 11), 128);
    const Image small = image_of(make_channel_blocks(20, 12), 5);
    slop::gpu::Bc45Encoder encoder;
    for(const Tier tier : all_tiers) {
        const slop::EncodeOptions options{.tier = tier};
        const std::vector<u8> cpu_small = cpu_encode(small.surface(), options, Format::BC4_UNORM);
        const std::vector<u8> cpu_large = cpu_encode(large.surface(), options, Format::BC5_UNORM);
        for(u32 repeat = 0; repeat < 10; ++repeat) {
            check_same(gpu_encode(encoder, small.surface(), options, Format::BC4_UNORM), cpu_small);
            check_same(gpu_encode(encoder, large.surface(), options, Format::BC5_UNORM), cpu_large);
        }
    }

    // Moved from: empty, and usable again.
    slop::gpu::Bc45Encoder other = std::move(encoder);
    check_same(gpu_encode(other, large.surface(), {}, Format::BC5_UNORM), cpu_encode(large.surface(), {}, Format::BC5_UNORM));
    check_same(gpu_encode(encoder, small.surface(), {}, Format::BC5_UNORM), cpu_encode(small.surface(), {}, Format::BC5_UNORM));
    other = std::move(encoder);
    check_same(gpu_encode(other, small.surface(), {}, Format::BC4_UNORM), cpu_encode(small.surface(), {}, Format::BC4_UNORM));
}

TEST_CASE("BC4 and BC5: work queued on streams") {
    // Encodes queued behind each other on a stream (one encoder, so one working memory), on two streams at once: one of BC5,
    // one of BC4.
    const Image image = image_of(make_channel_blocks(256 * 64, 21), 256);
    constexpr std::array<Format, 2> stream_formats = {Format::BC5_UNORM, Format::BC4_UNORM};
    const std::size_t size = slop::compressed_size(Format::BC5_UNORM, image.width, image.height);
    const DeviceBuffer pixels(image.bytes.size());
    REQUIRE(cudaMemcpy(pixels.data, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    slop::Surface surface = image.surface();
    surface.pixels = pixels.data;
    const DeviceBuffer blocks(size * all_tiers.size() * 2);
    std::array<slop::gpu::Bc45Encoder, 2> encoders;
    std::array<cudaStream_t, 2> streams = {};
    for(u32 s = 0; s < 2; ++s) {
        REQUIRE(cudaStreamCreate(&streams[s]) == cudaSuccess);
        REQUIRE(encoders[s].reserve(stream_formats[s], image.width, image.height) == slop::Status::Ok);
    }
    const auto tier_of = [](std::size_t i, u32 s) { return all_tiers[s == 0 ? i : all_tiers.size() - 1 - i]; };
    for(std::size_t i = 0; i < all_tiers.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            REQUIRE(encoders[s].encode_device(stream_formats[s], surface, {blocks.bytes() + (i * 2 + s) * size, size}, {.tier = tier_of(i, s)}, streams[s]) == slop::Status::Ok);
        }
    }
    for(const cudaStream_t stream : streams) {
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    }
    for(std::size_t i = 0; i < all_tiers.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            std::vector<u8> out(slop::compressed_size(stream_formats[s], image.width, image.height));
            REQUIRE(cudaMemcpy(out.data(), blocks.bytes() + (i * 2 + s) * size, out.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            check_same(out, cpu_encode(image.surface(), {.tier = tier_of(i, s)}, stream_formats[s]));
        }
    }
}

TEST_CASE("BC4 and BC5: bad arguments give the status of slop::encode") {
    slop::gpu::Bc45Encoder encoder;
    const std::vector<u8> pixels(64 * 64 * 16);
    std::vector<u8> out(64 * 64 * 2, 0xCD);
    const slop::Surface good{.pixels = pixels.data(), .width = 64, .height = 64};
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
    using slop::PixelType;
    using slop::Status;
    for(const Format format : {Format::BC4_UNORM, Format::BC5_UNORM}) {
        const std::size_t bytes = slop::compressed_size(format, 64, 64);
        check(format, changed([](slop::Surface& s) { s.pixels = nullptr; }), bytes, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.width = 0; }), bytes, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.height = 0; }), bytes, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.row_pitch = 255; }), bytes, Status::InvalidSurface);
        check(format, good, bytes - 1, Status::OutputTooSmall);
        check(format, good, 0, Status::OutputTooSmall);
        check(format, changed([](slop::Surface& s) { s.type = PixelType::RGBA8_SNORM; }), bytes, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.type = PixelType::RGBA16_FLOAT; }), bytes, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.type = static_cast<PixelType>(77); }), bytes, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.width = s.height = 0xFFFFFFFFu; }), bytes, Status::OutputTooSmall);
    }
    check(Format::BC4_SNORM, good, 2048, Status::UnsupportedPixelType);
    check(Format::BC5_SNORM, good, 4096, Status::UnsupportedPixelType);
    check(static_cast<Format>(99), good, 4096, Status::InvalidFormat);
    // Formats of other encoders.
    for(const Format format : {Format::BC1, Format::BC3, Format::BC6H_UF16, Format::BC7}) {
        CHECK(encoder.encode(format, good, out) == Status::InvalidFormat);
        CHECK(encoder.encode_device(format, good, out) == Status::InvalidFormat);
        CHECK(encoder.reserve(format, 64, 64) == Status::InvalidFormat);
    }
    CHECK(encoder.last_error() == 0);

    // More than the device has: an error, and the encoder still works.
    CHECK(encoder.reserve(Format::BC5_UNORM, 0, 0) == Status::Ok);
    CHECK(encoder.reserve(Format::BC5_UNORM, 1u << 20, 1u << 20, Tier::Production, true) == Status::GpuError);
    CHECK(encoder.last_error() == cudaErrorMemoryAllocation);
    CHECK(encoder.reserve(Format::BC5_UNORM, 64, 64, Tier::Production, true) == Status::Ok);
    check_same(gpu_encode(encoder, good, {}, Format::BC5_UNORM), cpu_encode(good, {}, Format::BC5_UNORM));
}
