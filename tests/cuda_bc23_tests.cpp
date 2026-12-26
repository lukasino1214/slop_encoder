// Tests of the CUDA BC2 and BC3 encoder (include/slop/bc23_cuda.hpp): the bytes are those of the CPU encoder, at every tier
// (each half locked by the CPU kernels' golden hashes too), for every kind of alpha and of colours, for every size, pitch and
// alignment, and on the host and the device path. The main function is in cuda_tests.cpp.

#include <doctest/doctest.h>

#include "bc4.hpp"
#include "channel_blocks.hpp"
#include "cuda_support.hpp"

#include <algorithm>
#include <limits>
#include <span>

namespace {
    using namespace slop_test;
    using slop::Format;

    constexpr std::array formats = {Format::BC2, Format::BC3};

    auto name_of(Format format, Tier tier) -> std::string { return std::string{slop::format_info(format).name} + " " + std::string{slop::tier_name(tier)}; }

    // Every configuration of BC2's and BC3's colours.
    auto half_configs() -> std::vector<Config> {
        std::vector<Config> configs = all_configs();
        std::erase_if(configs, [](const Config& c) { return !c.four_color_only; });
        return configs;
    }

    // The first (0) or second (1) 8 bytes of every block.
    auto halves(const std::vector<u8>& blocks, std::size_t which) -> std::vector<u8> {
        std::vector<u8> half;
        half.reserve(blocks.size() / 2);
        for(std::size_t i = which * 8; i < blocks.size(); i += 16) { half.insert(half.end(), &blocks[i], &blocks[i] + 8); }
        return half;
    }

    // The colours of some blocks with the alphas of others.
    auto with_alpha(std::vector<u32> colours, const std::vector<u32>& alphas) -> std::vector<u32> {
        for(std::size_t i = 0; i < colours.size(); ++i) { colours[i] = (colours[i] & 0x00FFFFFFu) | (alphas[i % alphas.size()] & 0xFF000000u); }
        return colours;
    }

    // Blocks of every kind of colours with every kind of alpha, independent of each other.
    auto mixed_blocks(u32 count, u32 seed) -> std::vector<u32> { return with_alpha(make_blocks(count, seed), make_channel_blocks(count, seed + 1)); }

    // Host path against the CPU encoder, in both formats and at every tier.
    void check_all(const Image& image, const slop::EncodeOptions& base = {}) {
        slop::gpu::Bc23Encoder encoder;
        for(const Format format : formats) {
            for(const Tier tier : all_tiers) {
                slop::EncodeOptions options = base;
                options.tier = tier;
                INFO(name_of(format, tier));
                check_same(gpu_encode(encoder, image.surface(), options, format), cpu_encode(image.surface(), options, format));
            }
        }
    }
}

TEST_CASE("BC2 and BC3: the golden hashes of the CPU kernels") {
    slop::gpu::Bc23Encoder encoder;
    const auto hash_named = [](std::span<const Golden> hashes, const std::string& name) {
        const auto found = std::find_if(hashes.begin(), hashes.end(), [&](const Golden& g) { return name == g.config; });
        REQUIRE(found != hashes.end());
        return found->hash;
    };
    SUBCASE("colours") {
        const Image image = image_of(make_blocks(700, 7), 35);
        for(const Config& config : half_configs()) {
            const std::string name = describe(config);
            INFO(name);
            for(const Format format : formats) { CHECK(hash_of(halves(gpu_encode(encoder, image.surface(), options_of(config), format), 1)) == hash_named(golden, name)); }
        }
    }
    SUBCASE("alpha") {
        const std::vector<u32> blocks = make_channel_blocks(700, 7);
        const Image image = image_of(blocks, 35);
        std::vector<u8> explicit_alpha(blocks.size() / 2);
        for(std::size_t i = 0; i < explicit_alpha.size(); i += 8) { slop::detail::encode_bc2_alpha(&blocks[i * 2], &explicit_alpha[i]); }
        for(const Tier tier : all_tiers) {
            const std::string name = describe(ChannelConfig{tier, false, 3});
            INFO(name);
            CHECK(hash_of(halves(gpu_encode(encoder, image.surface(), {.tier = tier}, Format::BC3), 0)) == hash_named(channel_golden, name));
            check_same(halves(gpu_encode(encoder, image.surface(), {.tier = tier}, Format::BC2), 0), explicit_alpha);
        }
    }
}

TEST_CASE("BC2 and BC3: the bytes of the CPU encoder on many blocks") {
    const Image image = image_of(mixed_blocks(256 * 128, 1234), 256);
    slop::gpu::Bc23Encoder encoder;
    for(const Config& config : half_configs()) {
        for(const Format format : formats) {
            INFO(describe(config) << ", " << name_of(format, config.tier));
            check_same(gpu_encode(encoder, image.surface(), options_of(config), format), cpu_encode(image.surface(), options_of(config), format));
        }
    }
}

TEST_CASE("BC2 and BC3: every kind of alpha") {
    const std::vector<u32> colours = make_blocks(64 * 64, 31);
    std::vector<u32> alphas(colours.size());
    Lcg rng{32};
    const auto fill = [&](auto value) {
        for(std::size_t i = 0; i < alphas.size(); ++i) { alphas[i] = rgba(0, 0, 0, value(static_cast<int>(i / 16), static_cast<int>(i % 16))); }
    };
    SUBCASE("each value, in every pixel of a block and in one") {
        fill([](int block, int pixel) { return block % 2 == 0 || pixel == block / 512 % 16 ? block / 2 % 256 : 255; });
    }
    SUBCASE("opaque") {
        fill([](int, int) { return 255; });
    }
    SUBCASE("transparent") {
        fill([](int, int) { return 0; });
    }
    SUBCASE("cut-outs") {
        fill([&](int, int) { return rng.next() % 2 == 0 ? 0 : 255; });
    }
    SUBCASE("cut-outs with soft edges") {
        fill([&](int, int) { return std::clamp(rng.range(-200, 455), 0, 255); });
    }
    SUBCASE("every pair of values") {
        fill([&](int block, int) { return rng.next() % 2 == 0 ? block % 256 : (block * 7 + block / 256) % 256; });
    }
    SUBCASE("ramps") {
        fill([&](int block, int pixel) { return block % 256 + (block / 256 - 8) * pixel; });
    }
    SUBCASE("noise") {
        fill([&](int, int) { return rng.range(0, 255); });
    }
    check_all(image_of(with_alpha(colours, alphas), 64));
}

TEST_CASE("BC2 and BC3: every kind of colours") {
    const std::vector<u32> alphas = make_channel_blocks(64 * 64, 41);
    std::vector<u32> colours(alphas.size());
    Lcg rng{42};
    const auto fill = [&](auto value) {
        for(std::size_t b = 0; b < colours.size(); b += 16) {
            const u32 one = rgba(rng.range(0, 255), rng.range(0, 255), rng.range(0, 255), 0);
            for(std::size_t i = 0; i < 16; ++i) { colours[b + i] = value(static_cast<int>(b / 16), static_cast<int>(i), one); }
        }
    };
    // Where the 4-colour mode has to do without the order of the endpoints: solid blocks, whose best endpoints may be equal, and
    // near-solid ones.
    SUBCASE("solid: greys") {
        fill([](int block, int, u32) { return rgba(block % 256, block % 256, block % 256, 0); });
    }
    SUBCASE("solid: one channel") {
        fill([](int block, int, u32) { return rgba(block / 256 % 3 == 0 ? block % 256 : 0, block / 256 % 3 == 1 ? block % 256 : 0, block / 256 % 3 == 2 ? block % 256 : 0, 0); });
    }
    SUBCASE("solid: any") {
        fill([](int, int, u32 one) { return one; });
    }
    SUBCASE("nearly solid") {
        fill([&](int, int, u32 one) { return one ^ (rng.next() % 4 == 0 ? 0x010101u : 0u); });
    }
    SUBCASE("two colours") {
        fill([&](int block, int, u32 one) { return rng.next() % 2 == 0 ? one : one ^ static_cast<u32>(block * 4099); });
    }
    SUBCASE("black and white") {
        fill([&](int, int, u32) { return rng.next() % 2 == 0 ? 0u : 0xFFFFFFu; });
    }
    SUBCASE("noise") {
        fill([&](int, int, u32) { return rng.next() & 0xFFFFFFu; });
    }
    check_all(image_of(with_alpha(colours, alphas), 64));
}

TEST_CASE("BC2 and BC3: alpha does not matter to the colours, nor do BC1's options to either") {
    const std::vector<u32> colours = make_blocks(64 * 64, 51);
    const Image image = image_of(with_alpha(colours, make_channel_blocks(64 * 64, 52)), 64);
    const Image opaque = image_of(with_alpha(colours, {0xFF000000u}), 64);
    slop::gpu::Bc23Encoder encoder;
    for(const Format format : formats) {
        for(const Tier tier : all_tiers) {
            INFO(name_of(format, tier));
            const std::vector<u8> blocks = gpu_encode(encoder, image.surface(), {.tier = tier}, format);
            check_same(halves(gpu_encode(encoder, opaque.surface(), {.tier = tier}, format), 1), halves(blocks, 1));
            for(const bool three : {false, true}) {
                for(const u8 threshold : {u8{1}, u8{128}, u8{255}}) {
                    const slop::EncodeOptions options{.tier = tier, .bc1_allow_three_color = three, .bc1_alpha_threshold = threshold};
                    check_same(gpu_encode(encoder, image.surface(), options, format), blocks);
                }
            }
        }
    }
}

TEST_CASE("BC2 and BC3: any channel weights") {
    const Image image = image_of(mixed_blocks(32 * 32, 77), 32);
    const std::array<float, 4> weights[] = {{0, 0, 0, 0}, {1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {0.5f, 0.5f, 0.5f, 0}, {16, 0, 0, 1}, {17, 1, 1, 1}, {1000, 1, 0.001f, 1}, {0.3f, 0, 0.7f, 1000},
        {1e-20f, 1e-20f, 1e-20f, 1}, {1e20f, 1e20f, 1e20f, 1}, {1e-30f, 1, 1e30f, 1}, {1e-41f, 3e-41f, 1e-41f, 1}, {1e30f, 1e30f, 1e30f, 1}, {-1, 2, std::numeric_limits<float>::infinity(), 1},
        {std::numeric_limits<float>::quiet_NaN(), 1, 1, 1}};
    for(const std::array<float, 4>& w : weights) {
        for(const slop::ErrorMetric metric : {slop::ErrorMetric::Uniform, slop::ErrorMetric::Perceptual}) {
            INFO("weights " << w[0] << " " << w[1] << " " << w[2] << std::string{metric == slop::ErrorMetric::Perceptual ? " perceptual" : ""});
            check_all(image, {.metric = metric, .channel_weights = w});
        }
    }
}

TEST_CASE("BC2 and BC3: every size, pitch and alignment, on the host and the device path") {
    struct Size {
        u32 width;
        u32 height;
    };
    const std::vector<u32> blocks = mixed_blocks(64 * 64, 99);
    slop::gpu::Bc23Encoder encoder;
    u32 turn = 0;
    for(const Size size : {Size{1, 1}, Size{2, 3}, Size{4, 4}, Size{5, 4}, Size{3, 17}, Size{127, 1}, Size{1, 130}, Size{34, 63}, Size{129, 130}, Size{256, 255}}) {
        for(const u32 padding : {0u, 1u, 4u, 12u, 100u}) {
            for(const Format format : formats) {
                const std::size_t pitch = static_cast<std::size_t>(size.width) * 4 + padding;
                const Image image = image_of(blocks, 64, size.width, size.height, pitch);
                const slop::EncodeOptions options{.tier = all_tiers[turn++ % all_tiers.size()]};
                INFO(size.width << " x " << size.height << ", pitch " << pitch << ", " << name_of(format, options.tier));
                const std::vector<u8> cpu = cpu_encode(image.surface(), options, format);
                check_same(gpu_encode(encoder, image.surface(), options, format), cpu);
                check_same(device_encode(encoder, image, options, 0, 0, format), cpu);
                check_same(device_encode(encoder, image, options, 4, 8, format), cpu);
                check_same(device_encode(encoder, image, options, 3, 1, format), cpu);
            }
        }
        // Rows of a multiple of 16 bytes: the fast loads. And blocks at every alignment that has a path of its own, at every tier.
        for(const Format format : formats) {
            const Image image = image_of(blocks, 64, size.width, size.height, (static_cast<std::size_t>(size.width) * 4 + 31) / 16 * 16);
            for(const Tier tier : all_tiers) {
                INFO(size.width << " x " << size.height << ", " << name_of(format, tier));
                const std::vector<u8> cpu = cpu_encode(image.surface(), {.tier = tier}, format);
                for(const std::size_t offset : {0u, 8u, 5u}) { check_same(device_encode(encoder, image, {.tier = tier}, 0, offset, format), cpu); }
            }
        }
    }
}

TEST_CASE("BC2 and BC3: surfaces of more than one run of blocks") {
    // As in cuda_tests.cpp: runs of 2^20 blocks that end inside a block row, and a block row longer than a run. The surface
    // repeats a few blocks, and so must the output.
    const std::vector<u32> blocks = mixed_blocks(9973, 5);
    const Image once = image_of(blocks, 9973);
    slop::gpu::Bc23Encoder encoder;
    const auto check = [&](u32 columns, u32 rows, Format format, Tier tier) {
        INFO(columns << " x " << rows << " blocks, " << name_of(format, tier));
        const Image image = image_of(blocks, columns, columns * 4, rows * 4);
        const std::vector<u8> cpu = cpu_encode(once.surface(), {.tier = tier}, format);
        std::vector<u8> expected(static_cast<std::size_t>(columns) * rows * 16);
        for(std::size_t i = 0; i < expected.size(); ++i) { expected[i] = cpu[i % cpu.size()]; }
        check_same(gpu_encode(encoder, image.surface(), {.tier = tier}, format), expected);
    };
    for(const Tier tier : all_tiers) { check(1025, 1125, Format::BC3, tier); }
    check(1025, 1125, Format::BC2, Tier::Production);
    check((1u << 20) + 1001, 2, Format::BC3, Tier::High);
}

TEST_CASE("BC2 and BC3: the same bytes every time, from one encoder at changing sizes, formats and tiers") {
    const Image large = image_of(mixed_blocks(128 * 128, 11), 128);
    const Image small = image_of(mixed_blocks(20, 12), 5);
    slop::gpu::Bc23Encoder encoder;
    for(const Tier tier : all_tiers) {
        const slop::EncodeOptions options{.tier = tier};
        const std::vector<u8> cpu_small = cpu_encode(small.surface(), options, Format::BC2);
        const std::vector<u8> cpu_large = cpu_encode(large.surface(), options, Format::BC3);
        for(u32 repeat = 0; repeat < 10; ++repeat) {
            check_same(gpu_encode(encoder, small.surface(), options, Format::BC2), cpu_small);
            check_same(gpu_encode(encoder, large.surface(), options, Format::BC3), cpu_large);
        }
    }

    // Moved from: empty, and usable again.
    slop::gpu::Bc23Encoder other = std::move(encoder);
    check_same(gpu_encode(other, large.surface(), {}, Format::BC3), cpu_encode(large.surface(), {}, Format::BC3));
    check_same(gpu_encode(encoder, small.surface(), {}, Format::BC3), cpu_encode(small.surface(), {}, Format::BC3));
    other = std::move(encoder);
    check_same(gpu_encode(other, small.surface(), {}, Format::BC2), cpu_encode(small.surface(), {}, Format::BC2));
}

TEST_CASE("BC2 and BC3: work queued on streams") {
    // Encodes queued behind each other on a stream (one encoder, so one working memory), on two streams at once: one of BC3,
    // one that changes between BC2 and BC3.
    const Image image = image_of(mixed_blocks(256 * 64, 21), 256);
    const std::size_t size = slop::compressed_size(Format::BC3, image.width, image.height);
    const DeviceBuffer pixels(image.bytes.size());
    REQUIRE(cudaMemcpy(pixels.data, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    slop::Surface surface = image.surface();
    surface.pixels = pixels.data;
    const DeviceBuffer blocks(size * all_tiers.size() * 2);
    std::array<slop::gpu::Bc23Encoder, 2> encoders;
    std::array<cudaStream_t, 2> streams = {};
    for(u32 s = 0; s < 2; ++s) {
        REQUIRE(cudaStreamCreate(&streams[s]) == cudaSuccess);
        REQUIRE(encoders[s].reserve(Format::BC3, image.width, image.height) == slop::Status::Ok);
    }
    const auto tier_of = [](std::size_t i, u32 s) { return all_tiers[s == 0 ? i : all_tiers.size() - 1 - i]; };
    const auto format_of = [](std::size_t i, u32 s) { return s == 0 || i % 2 == 0 ? Format::BC3 : Format::BC2; };
    for(std::size_t i = 0; i < all_tiers.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            REQUIRE(encoders[s].encode_device(format_of(i, s), surface, {blocks.bytes() + (i * 2 + s) * size, size}, {.tier = tier_of(i, s)}, streams[s]) == slop::Status::Ok);
        }
    }
    for(const cudaStream_t stream : streams) {
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
    }
    std::vector<u8> out(size);
    for(std::size_t i = 0; i < all_tiers.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            REQUIRE(cudaMemcpy(out.data(), blocks.bytes() + (i * 2 + s) * size, size, cudaMemcpyDeviceToHost) == cudaSuccess);
            check_same(out, cpu_encode(image.surface(), {.tier = tier_of(i, s)}, format_of(i, s)));
        }
    }
}

TEST_CASE("BC2 and BC3: bad arguments give the status of slop::encode") {
    slop::gpu::Bc23Encoder encoder;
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
    for(const Format format : formats) {
        check(format, changed([](slop::Surface& s) { s.pixels = nullptr; }), 4096, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.width = 0; }), 4096, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.height = 0; }), 4096, Status::InvalidSurface);
        check(format, changed([](slop::Surface& s) { s.row_pitch = 255; }), 4096, Status::InvalidSurface);
        check(format, good, 4095, Status::OutputTooSmall);
        check(format, good, 0, Status::OutputTooSmall);
        check(format, changed([](slop::Surface& s) { s.type = PixelType::RGBA8_SNORM; }), 4096, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.type = PixelType::RGBA16_FLOAT; }), 4096, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.type = static_cast<PixelType>(77); }), 4096, Status::UnsupportedPixelType);
        check(format, changed([](slop::Surface& s) { s.width = s.height = 0xFFFFFFFFu; }), 4096, Status::OutputTooSmall);
    }
    check(static_cast<Format>(99), good, 4096, Status::InvalidFormat);
    // Formats of other encoders.
    for(const Format format : {Format::BC1, Format::BC4_UNORM, Format::BC5_UNORM, Format::BC6H_UF16, Format::BC7}) {
        CHECK(encoder.encode(format, good, out) == Status::InvalidFormat);
        CHECK(encoder.encode_device(format, good, out) == Status::InvalidFormat);
        CHECK(encoder.reserve(format, 64, 64) == Status::InvalidFormat);
    }
    CHECK(encoder.last_error() == 0);

    // More than the device has: an error, and the encoder still works.
    CHECK(encoder.reserve(Format::BC3, 0, 0) == Status::Ok);
    CHECK(encoder.reserve(Format::BC3, 1u << 20, 1u << 20, Tier::Production, true) == Status::GpuError);
    CHECK(encoder.last_error() == cudaErrorMemoryAllocation);
    CHECK(encoder.reserve(Format::BC3, 64, 64, Tier::Production, true) == Status::Ok);
    check_same(gpu_encode(encoder, good, {}, Format::BC3), cpu_encode(good, {}, Format::BC3));
}
