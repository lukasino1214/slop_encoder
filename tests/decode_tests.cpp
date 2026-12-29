// slop::decode against bcdec, the reference decoder: every format bit for bit on random blocks (reserved BC6H modes and
// invalid BC7 blocks included) and on the encoder's own blocks, except BC3's alpha, which slop rounds like BC4 (the
// D3D rule) and is checked against bcdec's precise BC4 path. Then the image-level contract: edges, row pitch, bands and
// errors. And every SIMD kernel of the CPU (src/decode_kernel.hpp) against the scalar decoder, byte for byte.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <slop/slop.hpp>

#include "decode.hpp"

// The precise BC4/BC5 path, as cmake/bcdec.cmake builds the implementation.
#define BCDEC_BC4BC5_PRECISE
#include <bcdec.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {
    using slop::f32;
    using slop::Format;
    using slop::i8;
    using slop::PixelType;
    using slop::Quality;
    using slop::Status;
    using slop::u16;
    using slop::u32;
    using slop::u64;
    using slop::u8;
    using slop::usize;

    constexpr u32 random_blocks = 1u << 20;

    struct Rng {
        u64 state = 0x9E3779B97F4A7C15ull;
        auto next() -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            return state;
        }
        void fill(u8* p, usize n) {
            for(usize i = 0; i < n; ++i) { p[i] = static_cast<u8>(next() >> 32); }
        }
    };

    auto name(Format format) -> std::string { return slop::to_string(format); }
    auto block_bytes(Format format) -> u32 { return slop::format_info(format).block_bytes; }

    auto natural_type(Format format) -> PixelType {
        const slop::FormatInfo info = slop::format_info(format);
        if(info.hdr) { return PixelType::RGBA32_FLOAT; }
        return info.is_signed ? PixelType::RGBA8_SNORM : PixelType::RGBA8_UNORM;
    }

    auto pixel_size(PixelType type) -> u32 {
        switch(type) {
        case PixelType::RGBA8_UNORM:
        case PixelType::RGBA8_SNORM: return 4;
        case PixelType::RGBA16_FLOAT: return 8;
        case PixelType::RGBA32_FLOAT: return 16;
        }
        return 0;
    }

    // What bcdec gives for one block, in the layout slop::decode_block writes (16 RGBA pixels; for BC6H the halves or
    // floats with A = 1), BC3's alpha from bcdec's precise BC4 path.
    auto bcdec_block(Format format, const u8* block, PixelType type) -> std::vector<u8> {
        std::vector<u8> out(16 * pixel_size(type));
        switch(format) {
        case Format::BC1: bcdec_bc1(block, out.data(), 16); break;
        case Format::BC2: bcdec_bc2(block, out.data(), 16); break;
        case Format::BC7: bcdec_bc7(block, out.data(), 16); break;
        case Format::BC3: {
            bcdec_bc3(block, out.data(), 16);
            std::array<u8, 16> alpha{};
            bcdec_bc4(block, alpha.data(), 4, 0);
            for(u32 i = 0; i < 16; ++i) { out[(i * 4) + 3] = alpha[i]; }
            break;
        }
        case Format::BC4_UNORM:
        case Format::BC4_SNORM: {
            const bool s = format == Format::BC4_SNORM;
            std::array<u8, 16> r{};
            bcdec_bc4(block, r.data(), 4, s ? 1 : 0);
            for(u32 i = 0; i < 16; ++i) {
                out[(i * 4) + 0] = r[i];
                out[(i * 4) + 1] = 0;
                out[(i * 4) + 2] = 0;
                out[(i * 4) + 3] = s ? 127 : 255;
            }
            break;
        }
        case Format::BC5_UNORM:
        case Format::BC5_SNORM: {
            const bool s = format == Format::BC5_SNORM;
            std::array<u8, 32> rg{};
            bcdec_bc5(block, rg.data(), 8, s ? 1 : 0);
            for(u32 i = 0; i < 16; ++i) {
                out[(i * 4) + 0] = rg[i * 2];
                out[(i * 4) + 1] = rg[(i * 2) + 1];
                out[(i * 4) + 2] = 0;
                out[(i * 4) + 3] = s ? 127 : 255;
            }
            break;
        }
        case Format::BC6H_UF16:
        case Format::BC6H_SF16: {
            const int s = format == Format::BC6H_SF16 ? 1 : 0;
            if(type == PixelType::RGBA16_FLOAT) {
                std::array<u16, 48> h{};
                bcdec_bc6h_half(block, h.data(), 12, s);
                for(u32 i = 0; i < 16; ++i) {
                    const std::array<u16, 4> px = {h[i * 3], h[(i * 3) + 1], h[(i * 3) + 2], 0x3C00};
                    std::memcpy(&out[i * 8], px.data(), 8);
                }
            } else {
                std::array<f32, 48> f{};
                bcdec_bc6h_float(block, f.data(), 12, s);
                for(u32 i = 0; i < 16; ++i) {
                    const std::array<f32, 4> px = {f[i * 3], f[(i * 3) + 1], f[(i * 3) + 2], 1.0f};
                    std::memcpy(&out[i * 16], px.data(), 16);
                }
            }
            break;
        }
        }
        return out;
    }

    auto slop_block(Format format, const u8* block, PixelType type) -> std::vector<u8> {
        std::vector<u8> out(16 * pixel_size(type));
        REQUIRE(slop::decode_block(format, block, type, out.data()) == Status::Ok);
        return out;
    }

    // Decodes one block both ways and reports the first difference.
    auto agree(Format format, const u8* block, PixelType type) -> bool {
        const std::vector<u8> want = bcdec_block(format, block, type);
        const std::vector<u8> got = slop_block(format, block, type);
        if(want == got) { return true; }
        std::string hex;
        for(u32 i = 0; i < block_bytes(format); ++i) {
            constexpr const char* digits = "0123456789abcdef";
            hex += digits[block[i] >> 4];
            hex += digits[block[i] & 15u];
        }
        for(usize i = 0; i < want.size(); ++i) {
            if(want[i] != got[i]) {
                MESSAGE(name(format) << " block " << hex << ": byte " << i << " bcdec " << int{want[i]} << " slop " << int{got[i]});
                break;
            }
        }
        return false;
    }

    // Random blocks with some fields forced, so every path is hit often: modes, endpoint orders, -128 endpoints.
    void random_block(Format format, Rng& rng, u32 n, u8* block) {
        rng.fill(block, block_bytes(format));
        switch(format) {
        case Format::BC1:
            if(n % 4 == 0) { std::memcpy(block + 2, block, 2); }  // c0 == c1: 3-colour mode
            break;
        case Format::BC4_UNORM:
        case Format::BC4_SNORM:
        case Format::BC5_UNORM:
        case Format::BC5_SNORM:
            if(n % 8 == 0) { block[0] = 0x80; }
            if(n % 8 == 1) { block[1] = 0x80; }
            if(n % 8 == 2) { block[1] = block[0]; }
            break;
        case Format::BC6H_UF16:
        case Format::BC6H_SF16: block[0] = static_cast<u8>((block[0] & 0xE0u) | (n % 32)); break;  // every mode code, reserved ones too
        case Format::BC7: {
            const u32 mode = n % 9;  // 8: no mode bit
            block[0] = mode == 8 ? u8{0} : static_cast<u8>(((static_cast<u32>(block[0]) << (mode + 1)) & 0xFFu) | (1u << mode));
            break;
        }
        default: break;
        }
    }

    constexpr std::array all_formats = {Format::BC1, Format::BC2, Format::BC3, Format::BC4_UNORM, Format::BC4_SNORM, Format::BC5_UNORM,
        Format::BC5_SNORM, Format::BC6H_UF16, Format::BC6H_SF16, Format::BC7};
}

TEST_CASE("decodes_to") {
    for(const Format f : all_formats) {
        CHECK(slop::decodes_to(f, natural_type(f)));
        CHECK_FALSE(slop::decodes_to(f, static_cast<PixelType>(9)));
    }
    CHECK(slop::decodes_to(Format::BC6H_UF16, PixelType::RGBA16_FLOAT));
    CHECK_FALSE(slop::decodes_to(Format::BC7, PixelType::RGBA8_SNORM));
    CHECK_FALSE(slop::decodes_to(Format::BC4_SNORM, PixelType::RGBA8_UNORM));
    CHECK_FALSE(slop::decodes_to(Format::BC6H_SF16, PixelType::RGBA8_UNORM));
    CHECK_FALSE(slop::decodes_to(static_cast<Format>(10), PixelType::RGBA8_UNORM));
}

TEST_CASE("random blocks decode as bcdec decodes them") {
    for(const Format format : all_formats) {
        CAPTURE(name(format));
        const bool hdr = slop::format_info(format).hdr;
        Rng rng;
        u32 failures = 0;
        std::array<u8, 16> block{};
        for(u32 n = 0; n < random_blocks && failures < 8; ++n) {
            random_block(format, rng, n, block.data());
            if(!agree(format, block.data(), natural_type(format))) { ++failures; }
            if(hdr && !agree(format, block.data(), PixelType::RGBA16_FLOAT)) { ++failures; }
        }
        CHECK(failures == 0);
    }
}

TEST_CASE("invalid blocks") {
    // BC7 without a mode bit: transparent black.
    std::array<u8, 16> block{};
    block.fill(0xA5);
    block[0] = 0;
    std::array<u8, 64> rgba{};
    rgba.fill(1);
    REQUIRE(slop::decode_block(Format::BC7, block.data(), PixelType::RGBA8_UNORM, rgba.data()) == Status::Ok);
    for(const u8 v : rgba) { CHECK(v == 0); }
    // BC6H reserved modes: RGB 0, A 1.
    for(const u32 code : {0x13u, 0x17u, 0x1Bu, 0x1Fu}) {
        block[0] = static_cast<u8>(0xE0u | code);
        std::array<u16, 64> halves{};
        REQUIRE(slop::decode_block(Format::BC6H_SF16, block.data(), PixelType::RGBA16_FLOAT, halves.data()) == Status::Ok);
        for(u32 i = 0; i < 16; ++i) { CHECK(halves[i * 4] == 0); CHECK(halves[(i * 4) + 1] == 0); CHECK(halves[(i * 4) + 2] == 0); CHECK(halves[(i * 4) + 3] == 0x3C00); }
    }
}

TEST_CASE("images: edges, row pitch and bands") {
    Rng rng;
    for(const Format format : all_formats) {
        for(const PixelType type : {natural_type(format), PixelType::RGBA16_FLOAT}) {
            if(!slop::decodes_to(format, type)) { continue; }
            for(const auto [width, height] : std::array<std::array<u32, 2>, 5>{{{1, 1}, {3, 5}, {17, 9}, {64, 64}, {8, 30}}}) {
                CAPTURE(name(format));
                CAPTURE(width);
                CAPTURE(height);
                const u32 px = pixel_size(type);
                const u32 columns = slop::blocks_for(width);
                const u32 rows = slop::blocks_for(height);
                std::vector<u8> blocks(slop::compressed_size(format, width, height));
                for(u32 n = 0; n < columns * rows; ++n) { random_block(format, rng, n, &blocks[usize{n} * block_bytes(format)]); }

                // Padded rows full of a canary: only width x height pixels may change.
                const usize pitch = (usize{width} * px) + 13;
                std::vector<u8> image(pitch * height, 0xCD);
                REQUIRE(slop::decode(format, blocks, {.pixels = image.data(), .width = width, .height = height, .row_pitch = pitch, .type = type}) == Status::Ok);
                bool same = true;
                for(u32 y = 0; y < height; ++y) {
                    for(u32 x = 0; x < width; ++x) {
                        const usize b = (usize{y / 4} * columns) + (x / 4);
                        const std::vector<u8> want = slop_block(format, &blocks[b * block_bytes(format)], type);
                        same = same && std::memcmp(&image[(y * pitch) + (usize{x} * px)], &want[(((y % 4) * 4) + (x % 4)) * px], px) == 0;
                    }
                    for(usize i = usize{width} * px; i < pitch; ++i) { same = same && image[(y * pitch) + i] == 0xCD; }
                }
                CHECK(same);

                // Packed, in bands of 4 and 8 rows (the rest last), as decode.hpp describes: the same pixels.
                const usize packed = usize{width} * px;
                std::vector<u8> whole(packed * height);
                REQUIRE(slop::decode(format, blocks, {.pixels = whole.data(), .width = width, .height = height, .type = type}) == Status::Ok);
                const slop::span<const u8> all = blocks;
                for(const u32 band_rows : {4u, 8u}) {
                    std::vector<u8> banded(whole.size(), 0);
                    for(u32 y = 0; y < height; y += band_rows) {
                        const u32 h = height - y < band_rows ? height - y : band_rows;
                        const slop::MutableImageView band{.pixels = banded.data() + (y * packed), .width = width, .height = h, .type = type};
                        const usize offset = usize{y / 4} * slop::compressed_size(format, width, 4);
                        REQUIRE(slop::decode(format, all.subspan(offset, slop::compressed_size(format, width, h)), band) == Status::Ok);
                    }
                    CHECK(banded == whole);
                }
            }
        }
    }
}

TEST_CASE("every decode kernel gives the scalar decoder's pixels") {
    using slop::detail::DecodePath;
    using slop::detail::Isa;
    std::vector<Isa> isas;
    for(const Isa isa : slop::detail::all_isas) {
        if(slop::detail::decode_kernel_available(isa)) { isas.push_back(isa); }
    }
    MESSAGE("decode kernels on this CPU: " << isas.size() << ", slop::decode runs "
            << (slop::detail::default_decode_path().scalar ? std::string{"the scalar decoder"} : std::string{slop::detail::isa_name(slop::detail::default_decode_path().isa)}));

    // 65536 blocks per format, the forced cases of random_block() among them, over an image with partial edge blocks
    // and padded rows (canary bytes that must stay).
    constexpr u32 width = (256 * 4) - 1;
    constexpr u32 height = (256 * 4) - 3;
    Rng rng;
    for(const Format format : all_formats) {
        std::vector<u8> blocks(slop::compressed_size(format, width, height));
        const u32 count = slop::blocks_for(width) * slop::blocks_for(height);
        for(u32 n = 0; n < count; ++n) { random_block(format, rng, n, &blocks[usize{n} * block_bytes(format)]); }
        for(const PixelType type : {natural_type(format), PixelType::RGBA16_FLOAT}) {
            if(!slop::decodes_to(format, type)) { continue; }
            const usize pitch = (usize{width} * pixel_size(type)) + 13;
            std::vector<u8> want(pitch * height, 0xCD);
            REQUIRE(slop::detail::decode_with(DecodePath{}, format, blocks, {.pixels = want.data(), .width = width, .height = height, .row_pitch = pitch, .type = type}) == Status::Ok);
            for(const Isa isa : isas) {
                CAPTURE(name(format));
                CAPTURE(std::string{slop::detail::isa_name(isa)});
                CAPTURE(pixel_size(type));
                std::vector<u8> got(pitch * height, 0xCD);
                const DecodePath path{.scalar = false, .isa = isa};
                REQUIRE(slop::detail::decode_with(path, format, blocks, {.pixels = got.data(), .width = width, .height = height, .row_pitch = pitch, .type = type}) == Status::Ok);
                usize first = got.size();
                for(usize i = 0; i < got.size() && first == got.size(); ++i) {
                    if(got[i] != want[i]) { first = i; }
                }
                CAPTURE(first);
                CHECK(first == got.size());
            }
        }
    }
}

TEST_CASE("errors") {
    std::vector<u8> blocks(slop::compressed_size(Format::BC7, 8, 8));
    std::vector<u8> pixels(8 * 8 * 16);
    const slop::MutableImageView ok{.pixels = pixels.data(), .width = 8, .height = 8};
    CHECK(slop::decode(Format::BC7, blocks, ok) == Status::Ok);
    CHECK(slop::decode(static_cast<Format>(10), blocks, ok) == Status::InvalidFormat);
    CHECK(slop::decode(Format::BC7, blocks, {.pixels = nullptr, .width = 8, .height = 8}) == Status::InvalidImage);
    CHECK(slop::decode(Format::BC7, blocks, {.pixels = pixels.data(), .width = 0, .height = 8}) == Status::InvalidImage);
    CHECK(slop::decode(Format::BC7, blocks, {.pixels = pixels.data(), .width = 8, .height = 0}) == Status::InvalidImage);
    CHECK(slop::decode(Format::BC7, blocks, {.pixels = pixels.data(), .width = 8, .height = 8, .row_pitch = 31}) == Status::InvalidImage);
    CHECK(slop::decode(Format::BC7, blocks, {.pixels = pixels.data(), .width = 8, .height = 8, .type = PixelType::RGBA8_SNORM}) == Status::UnsupportedPixelType);
    CHECK(slop::decode(Format::BC7, blocks, {.pixels = pixels.data(), .width = 8, .height = 8, .type = static_cast<PixelType>(4)}) == Status::UnsupportedPixelType);
    CHECK(slop::decode(Format::BC7, slop::span<const u8>(blocks).first(blocks.size() - 1), ok) == Status::InputTooSmall);
    CHECK(slop::decode(Format::BC1, slop::span<const u8>(blocks).first(32), {.pixels = pixels.data(), .width = 8, .height = 8}) == Status::Ok);
    CHECK(slop::decode_block(Format::BC7, nullptr, PixelType::RGBA8_UNORM, pixels.data()) == Status::InputTooSmall);
    CHECK(slop::decode_block(Format::BC7, blocks.data(), PixelType::RGBA8_UNORM, nullptr) == Status::InvalidImage);
    CHECK(slop::decode_block(Format::BC7, blocks.data(), PixelType::RGBA32_FLOAT, pixels.data()) == Status::UnsupportedPixelType);
    CHECK(slop::decode_block(static_cast<Format>(200), blocks.data(), PixelType::RGBA8_UNORM, pixels.data()) == Status::InvalidFormat);
    CHECK(std::string(slop::to_string(Status::InputTooSmall)) == "input too small");
}

TEST_CASE("the encoder's blocks decode as bcdec decodes them") {
    // A 20 x 12 image with gradients, edges and noise, in every format and quality.
    constexpr u32 width = 20;
    constexpr u32 height = 12;
    Rng rng;
    std::vector<u8> unorm(usize{width} * height * 4);
    std::vector<f32> floats(usize{width} * height * 4);
    for(u32 y = 0; y < height; ++y) {
        for(u32 x = 0; x < width; ++x) {
            const usize i = (usize{y} * width) + x;
            const u32 noise = static_cast<u32>(rng.next() >> 56);
            const std::array<u32, 4> v = {x * 12, (y * 20) ^ noise, (x + y) * 7, x < 10 ? 255u : noise};
            for(u32 c = 0; c < 4; ++c) {
                unorm[(i * 4) + c] = static_cast<u8>(v[c]);
                floats[(i * 4) + c] = std::ldexp(static_cast<f32>(v[c] + 1) / 64.0f, static_cast<int>(x % 7) - 3) * (c == 1 && y > 6 ? -1.0f : 1.0f);
            }
        }
    }
    for(const Format format : all_formats) {
        const slop::FormatInfo info = slop::format_info(format);
        const slop::ImageView image = info.hdr ? slop::ImageView{.pixels = floats.data(), .width = width, .height = height, .type = PixelType::RGBA32_FLOAT}
                                               : slop::ImageView{.pixels = unorm.data(), .width = width, .height = height,
                                                     .type = info.is_signed ? PixelType::RGBA8_SNORM : PixelType::RGBA8_UNORM};
        for(const Quality quality : slop::all_qualities) {
            CAPTURE(name(format));
            CAPTURE(slop::to_string(quality));
            std::vector<u8> blocks(slop::compressed_size(format, width, height));
            const Status s = slop::encode(format, image, blocks, {.quality = quality});
            if(s == Status::UnsupportedCpu) { continue; }
            REQUIRE(s == Status::Ok);
            bool same = true;
            for(usize b = 0; b < blocks.size(); b += block_bytes(format)) { same = agree(format, &blocks[b], natural_type(format)) && same; }
            CHECK(same);
        }
    }
}
