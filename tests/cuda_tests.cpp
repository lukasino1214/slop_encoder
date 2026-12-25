// Tests of the CUDA BC1 encoder (include/slop/bc1_cuda.hpp): the bytes are those of the CPU encoder, for every BC1
// option set (locked by the CPU kernels' golden hashes too), every size, pitch and alignment, and for the host and the
// device path. Exits with 77 (skipped, see CMakeLists.txt) on a machine without a CUDA device.

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "color_blocks.hpp"

#include <slop/bc1_cuda.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <limits>
#include <span>
#include <thread>

namespace {
    using namespace slop_test;

    // RGBA8 pixels with a row pitch.
    struct Image {
        std::vector<u8> bytes;
        u32 width = 0;
        u32 height = 0;
        std::size_t pitch = 0;

        [[nodiscard]] auto surface() const -> slop::Surface { return {.pixels = bytes.data(), .width = width, .height = height, .row_pitch = pitch}; }
    };

    // The blocks as an image of `columns` blocks per row, cropped to width x height (0: every block; repeated where there are too
    // few), rows pitch bytes apart (0: packed). The padding holds 0xEE, and there is none after the last row.
    auto image_of(const std::vector<u32>& blocks, u32 columns, u32 width = 0, u32 height = 0, std::size_t pitch = 0) -> Image {
        const u32 count = static_cast<u32>(blocks.size() / 16);
        Image image;
        image.width = width != 0 ? width : columns * 4;
        image.height = height != 0 ? height : count / columns * 4;
        image.pitch = pitch != 0 ? pitch : static_cast<std::size_t>(image.width) * 4;
        image.bytes.assign(image.pitch * (image.height - 1) + static_cast<std::size_t>(image.width) * 4, 0xEE);
        for(u32 y = 0; y < image.height; ++y) {
            for(u32 x = 0; x < image.width; ++x) {
                const std::size_t block = (static_cast<std::size_t>(y / 4) * columns + x / 4) % count;
                std::memcpy(&image.bytes[y * image.pitch + static_cast<std::size_t>(x) * 4], &blocks[block * 16 + (y % 4) * 4 + x % 4], 4);
            }
        }
        return image;
    }

    auto options_of(const Config& c) -> slop::EncodeOptions {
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

    // Every configuration of BC1 (the others are the colour half of BC2 and BC3).
    auto bc1_configs() -> std::vector<Config> {
        std::vector<Config> configs = all_configs();
        std::erase_if(configs, [](const Config& c) { return c.four_color_only; });
        return configs;
    }

    // The CPU encoder's blocks, on as many threads as there are.
    auto cpu_encode(const slop::Surface& surface, const slop::EncodeOptions& options) -> std::vector<u8> {
        std::vector<u8> out(slop::compressed_size(slop::Format::BC1, surface.width, surface.height));
        const u32 rows = slop::blocks_for(surface.height);
        const std::size_t row_bytes = static_cast<std::size_t>(slop::blocks_for(surface.width)) * 8;
        const u32 step = 16;
        std::atomic<u32> next = 0;
        std::atomic<bool> good = true;
        const auto work = [&] {
            for(u32 row = next.fetch_add(step); row < rows; row = next.fetch_add(step)) {
                const u32 count = std::min(step, rows - row);
                if(slop::encode_rows(slop::Format::BC1, surface, row, count, std::span(out).subspan(row * row_bytes, count * row_bytes), options) != slop::Status::Ok) { good = false; }
            }
        };
        std::vector<std::jthread> threads;
        for(u32 i = 1; i < std::min(std::thread::hardware_concurrency(), (rows + step - 1) / step); ++i) { threads.emplace_back(work); }
        work();
        threads.clear();
        REQUIRE(good);
        return out;
    }

    auto gpu_encode(slop::gpu::Bc1Encoder& encoder, const slop::Surface& surface, const slop::EncodeOptions& options) -> std::vector<u8> {
        std::vector<u8> out(slop::compressed_size(slop::Format::BC1, surface.width, surface.height), 0xCD);
        const slop::Status status = encoder.encode(surface, out, options);
        INFO("CUDA: " << std::string{encoder.last_error_text()});
        REQUIRE(status == slop::Status::Ok);
        return out;
    }

    auto hex(const u8* block) -> std::string {
        std::string text;
        for(u32 i = 0; i < 8; ++i) {
            char byte[4];
            std::snprintf(byte, sizeof byte, "%02x ", block[i]);
            text += byte;
        }
        return text;
    }

    void check_same(const std::vector<u8>& gpu, const std::vector<u8>& cpu) {
        const long at = first_difference(gpu, cpu);
        long differing = 0;
        for(std::size_t i = 0; i < cpu.size(); i += 8) { differing += std::memcmp(&gpu[i], &cpu[i], 8) != 0 ? 1 : 0; }
        INFO(differing << " of " << cpu.size() / 8 << " blocks differ; the first: block " << at << ", GPU " << (at < 0 ? std::string{} : hex(&gpu[static_cast<std::size_t>(at) * 8])) << "CPU "
                       << (at < 0 ? std::string{} : hex(&cpu[static_cast<std::size_t>(at) * 8])));
        CHECK(at == -1);
    }

    // The bytes past the end of the output, which must stay as they were.
    constexpr std::size_t guard = 32;

    struct DeviceBuffer {
        explicit DeviceBuffer(std::size_t size) { REQUIRE(cudaMalloc(&data, size) == cudaSuccess); }
        ~DeviceBuffer() { (void)cudaFree(data); }
        DeviceBuffer(const DeviceBuffer&) = delete;
        auto operator=(const DeviceBuffer&) -> DeviceBuffer& = delete;
        [[nodiscard]] auto bytes() const -> u8* { return static_cast<u8*>(data); }
        void* data = nullptr;
    };

    // The device path: the image `pixel_offset` bytes and the blocks `block_offset` bytes into device allocations.
    auto device_encode(slop::gpu::Bc1Encoder& encoder, const Image& image, const slop::EncodeOptions& options, std::size_t pixel_offset = 0, std::size_t block_offset = 0) -> std::vector<u8> {
        const std::size_t size = slop::compressed_size(slop::Format::BC1, image.width, image.height);
        const DeviceBuffer pixels(pixel_offset + image.bytes.size());
        const DeviceBuffer blocks(block_offset + size + guard);
        REQUIRE(cudaMemcpy(pixels.bytes() + pixel_offset, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemset(blocks.data, 0xCD, block_offset + size + guard) == cudaSuccess);
        slop::Surface surface = image.surface();
        surface.pixels = pixels.bytes() + pixel_offset;
        const slop::Status status = encoder.encode_device(surface, {blocks.bytes() + block_offset, size}, options);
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

TEST_CASE("the golden hashes of the CPU kernels") {
    const Image image = image_of(make_blocks(700, 7), 35);
    slop::gpu::Bc1Encoder encoder;
    for(const Config& config : bc1_configs()) {
        const std::string name = describe(config);
        INFO(name);
        const auto found = std::find_if(std::begin(golden), std::end(golden), [&](const Golden& g) { return name == g.config; });
        REQUIRE(found != std::end(golden));
        CHECK(hash_of(gpu_encode(encoder, image.surface(), options_of(config))) == found->hash);
    }
}

TEST_CASE("the bytes of the CPU encoder on many blocks") {
    const Image image = image_of(make_blocks(256 * 128, 1234), 256);
    slop::gpu::Bc1Encoder encoder;
    for(const Config& config : bc1_configs()) {
        INFO(describe(config));
        check_same(gpu_encode(encoder, image.surface(), options_of(config)), cpu_encode(image.surface(), options_of(config)));
    }
}

TEST_CASE("every size, pitch and alignment, on the host and the device path") {
    struct Size {
        u32 width;
        u32 height;
    };
    const std::vector<u32> blocks = make_blocks(64 * 64, 99);
    slop::gpu::Bc1Encoder encoder;
    for(const Size size : {Size{1, 1}, Size{2, 3}, Size{4, 4}, Size{5, 4}, Size{3, 17}, Size{127, 1}, Size{1, 130}, Size{34, 63}, Size{129, 130}, Size{256, 255}}) {
        for(const u32 padding : {0u, 1u, 4u, 12u, 100u}) {
            const std::size_t pitch = static_cast<std::size_t>(size.width) * 4 + padding;
            const Image image = image_of(blocks, 64, size.width, size.height, pitch);
            const slop::Tier tier = padding == 1 ? slop::Tier::Fast : slop::Tier::Production;
            const slop::EncodeOptions options{.tier = tier, .bc1_alpha_threshold = 128};
            INFO(size.width << " x " << size.height << ", pitch " << pitch);
            const std::vector<u8> cpu = cpu_encode(image.surface(), options);
            check_same(gpu_encode(encoder, image.surface(), options), cpu);
            check_same(device_encode(encoder, image, options), cpu);
            check_same(device_encode(encoder, image, options, 4, 8), cpu);
            check_same(device_encode(encoder, image, options, 3, 1), cpu);
        }
        // Rows of a multiple of 16 bytes: the fast loads.
        const Image image = image_of(blocks, 64, size.width, size.height, (static_cast<std::size_t>(size.width) * 4 + 31) / 16 * 16);
        check_same(device_encode(encoder, image, {.tier = slop::Tier::High}), cpu_encode(image.surface(), {.tier = slop::Tier::High}));
    }
}

TEST_CASE("surfaces of more than one run of blocks") {
    // The working memory is for 2^20 blocks at a time (src/cuda/bc1_cuda.cu): runs that end inside a block row, and a block
    // row longer than a run. The surface repeats a few blocks, and so must the output: the CPU encodes them once.
    const std::vector<u32> blocks = make_blocks(9973, 5);
    const Image once = image_of(blocks, 9973);
    slop::gpu::Bc1Encoder encoder;
    const auto check = [&](u32 columns, u32 rows, slop::Tier tier) {
        INFO(columns << " x " << rows << " blocks, " << std::string{slop::tier_name(tier)});
        const Image image = image_of(blocks, columns, columns * 4, rows * 4);
        const std::vector<u8> cpu = cpu_encode(once.surface(), {.tier = tier});
        std::vector<u8> expected(static_cast<std::size_t>(columns) * rows * 8);
        for(std::size_t i = 0; i < expected.size(); ++i) { expected[i] = cpu[i % cpu.size()]; }
        check_same(gpu_encode(encoder, image.surface(), {.tier = tier}), expected);
    };
    check(1025, 1125, slop::Tier::Realtime);
    check(1025, 1125, slop::Tier::Balanced);
    check(1025, 1125, slop::Tier::High);
    check(1025, 1125, slop::Tier::Production);
    check((1u << 20) + 1001, 2, slop::Tier::High);
}

TEST_CASE("any channel weights") {
    const Image image = image_of(make_blocks(32 * 32, 77), 32);
    slop::gpu::Bc1Encoder encoder;
    const std::array<float, 4> weights[] = {{0, 0, 0, 0}, {1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {0.5f, 0.5f, 0.5f, 1}, {16, 0, 0, 1}, {17, 1, 1, 1}, {1000, 1, 0.001f, 1}, {0.3f, 0, 0.7f, 1},
        {1e-20f, 1e-20f, 1e-20f, 1}, {1e20f, 1e20f, 1e20f, 1}, {1e-30f, 1, 1e30f, 1}, {1e-41f, 3e-41f, 1e-41f, 1}, {1e30f, 1e30f, 1e30f, 1}, {-1, 2, std::numeric_limits<float>::infinity(), 1},
        {std::numeric_limits<float>::quiet_NaN(), 1, 1, 1}};
    for(const std::array<float, 4>& w : weights) {
        for(const slop::Tier tier : all_tiers) {
            for(const slop::ErrorMetric metric : {slop::ErrorMetric::Uniform, slop::ErrorMetric::Perceptual}) {
                for(const u32 threshold : {0u, 128u}) {
                    const slop::EncodeOptions options{.tier = tier, .metric = metric, .channel_weights = w, .bc1_alpha_threshold = static_cast<u8>(threshold)};
                    INFO(std::string{slop::tier_name(tier)} << ", weights " << w[0] << " " << w[1] << " " << w[2] << std::string{metric == slop::ErrorMetric::Perceptual ? " perceptual" : ""} << ", alpha " << threshold);
                    check_same(gpu_encode(encoder, image.surface(), options), cpu_encode(image.surface(), options));
                }
            }
        }
    }
}

TEST_CASE("the same bytes every time, from one encoder at changing sizes and tiers") {
    const Image large = image_of(make_blocks(128 * 128, 11), 128);
    const Image small = image_of(make_blocks(20, 12), 5);
    slop::gpu::Bc1Encoder encoder;
    for(const slop::Tier tier : all_tiers) {
        const slop::EncodeOptions options{.tier = tier};
        const std::vector<u8> cpu_small = cpu_encode(small.surface(), options);
        const std::vector<u8> cpu_large = cpu_encode(large.surface(), options);
        for(u32 repeat = 0; repeat < 10; ++repeat) {
            check_same(gpu_encode(encoder, small.surface(), options), cpu_small);
            check_same(gpu_encode(encoder, large.surface(), options), cpu_large);
        }
    }

    // Moved from: empty, and usable again.
    slop::gpu::Bc1Encoder other = std::move(encoder);
    check_same(gpu_encode(other, large.surface(), {}), cpu_encode(large.surface(), {}));
    check_same(gpu_encode(encoder, small.surface(), {}), cpu_encode(small.surface(), {}));
    other = std::move(encoder);
    check_same(gpu_encode(other, small.surface(), {}), cpu_encode(small.surface(), {}));
}

TEST_CASE("work queued on streams") {
    // Encodes queued behind each other on a stream (one encoder, so one working memory), on two streams at once.
    const Image image = image_of(make_blocks(256 * 64, 21), 256);
    const std::size_t size = slop::compressed_size(slop::Format::BC1, image.width, image.height);
    const DeviceBuffer pixels(image.bytes.size());
    REQUIRE(cudaMemcpy(pixels.data, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    slop::Surface surface = image.surface();
    surface.pixels = pixels.data;
    const DeviceBuffer blocks(size * all_tiers.size() * 2);
    std::array<slop::gpu::Bc1Encoder, 2> encoders;
    std::array<cudaStream_t, 2> streams = {};
    for(u32 s = 0; s < 2; ++s) {
        REQUIRE(cudaStreamCreate(&streams[s]) == cudaSuccess);
        REQUIRE(encoders[s].reserve(image.width, image.height) == slop::Status::Ok);
    }
    for(std::size_t i = 0; i < all_tiers.size(); ++i) {
        for(u32 s = 0; s < 2; ++s) {
            const slop::EncodeOptions options{.tier = all_tiers[s == 0 ? i : all_tiers.size() - 1 - i]};
            REQUIRE(encoders[s].encode_device(surface, {blocks.bytes() + (i * 2 + s) * size, size}, options, streams[s]) == slop::Status::Ok);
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
            check_same(out, cpu_encode(image.surface(), {.tier = all_tiers[s == 0 ? i : all_tiers.size() - 1 - i]}));
        }
    }
}

TEST_CASE("bad arguments give the status of slop::encode") {
    slop::gpu::Bc1Encoder encoder;
    const std::vector<u8> pixels(64 * 64 * 16);
    std::vector<u8> out(64 * 64, 0xCD);
    const slop::Surface good{.pixels = pixels.data(), .width = 64, .height = 64};
    const auto check = [&](slop::Surface surface, std::size_t out_bytes, slop::Status expected) {
        const std::span<u8> blocks(out.data(), out_bytes);
        CHECK(slop::encode(slop::Format::BC1, surface, blocks) == expected);
        CHECK(encoder.encode(surface, blocks) == expected);
        CHECK(encoder.encode_device(surface, blocks) == expected);
        CHECK(std::all_of(out.begin(), out.end(), [](u8 v) { return v == 0xCD; }));
    };
    const auto changed = [&](auto change) {
        slop::Surface surface = good;
        change(surface);
        return surface;
    };
    using slop::Status;
    check(changed([](slop::Surface& s) { s.pixels = nullptr; }), 2048, Status::InvalidSurface);
    check(changed([](slop::Surface& s) { s.width = 0; }), 2048, Status::InvalidSurface);
    check(changed([](slop::Surface& s) { s.height = 0; }), 2048, Status::InvalidSurface);
    check(changed([](slop::Surface& s) { s.row_pitch = 255; }), 2048, Status::InvalidSurface);
    check(good, 2047, Status::OutputTooSmall);
    check(good, 0, Status::OutputTooSmall);
    check(changed([](slop::Surface& s) { s.type = slop::PixelType::RGBA8_SNORM; }), 2048, Status::UnsupportedPixelType);
    check(changed([](slop::Surface& s) { s.type = slop::PixelType::RGBA16_FLOAT; }), 2048, Status::UnsupportedPixelType);
    check(changed([](slop::Surface& s) { s.type = static_cast<slop::PixelType>(77); }), 2048, Status::UnsupportedPixelType);
    check(changed([](slop::Surface& s) { s.width = s.height = 0xFFFFFFFFu; }), 2048, Status::OutputTooSmall);
    CHECK(encoder.last_error() == 0);

    // More than the device has: an error, and the encoder still works.
    CHECK(encoder.reserve(0, 0) == Status::Ok);
    CHECK(encoder.reserve(1u << 20, 1u << 20, slop::Tier::Production, true) == Status::GpuError);
    CHECK(encoder.last_error() == cudaErrorMemoryAllocation);
    CHECK(encoder.reserve(0xFFFFFFFFu, 0xFFFFFFFFu, slop::Tier::Realtime, true) == Status::GpuError);
    CHECK(encoder.reserve(64, 64, slop::Tier::Production, true) == Status::Ok);
    check_same(gpu_encode(encoder, good, {}), cpu_encode(good, {}));
}

auto main(int argc, char** argv) -> int {
    if(!slop::gpu::available()) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    doctest::Context context(argc, argv);
    return context.run();
}
