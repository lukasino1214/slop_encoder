// Unit tests of the public interface. Every encoded block is decoded with bcdec (the reference decoder the harness
// also uses), never with anything from the library.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <slop/bc.hpp>

// The precise BC4/BC5 path, as the harness uses (bench/third_party/bcdec.c builds the implementation with it).
#define BCDEC_BC4BC5_PRECISE
#include <bcdec.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {
    using u8 = std::uint8_t;
    using u16 = std::uint16_t;
    using u32 = std::uint32_t;
    using i8 = std::int8_t;
    using f32 = float;
    using f64 = double;
    using slop::Format;
    using slop::PixelType;
    using slop::Status;
    using slop::Tier;

    constexpr std::array all_types = {PixelType::RGBA8_UNORM, PixelType::RGBA8_SNORM, PixelType::RGBA16_FLOAT, PixelType::RGBA32_FLOAT};

    auto format_name(Format format) -> std::string { return slop::format_info(format).name; }

    auto is_hdr(Format format) -> bool { return slop::format_info(format).hdr; }
    auto is_signed(Format format) -> bool { return slop::format_info(format).is_signed; }

    // The natural pixel type of each format (RGBA16_FLOAT for BC6H).
    auto natural_type(Format format) -> PixelType {
        if(is_hdr(format)) { return PixelType::RGBA16_FLOAT; }
        return is_signed(format) ? PixelType::RGBA8_SNORM : PixelType::RGBA8_UNORM;
    }

    // Exact IEEE half -> float.
    auto half_to_float(u16 h) -> f32 {
        const u32 sign = h >> 15;
        const u32 exponent = (h >> 10) & 31u;
        const u32 mantissa = h & 1023u;
        f32 v = 0;
        if(exponent == 0) {
            v = std::ldexp(static_cast<f32>(mantissa), -24);
        } else if(exponent == 31) {
            v = mantissa != 0 ? std::numeric_limits<f32>::quiet_NaN() : std::numeric_limits<f32>::infinity();
        } else {
            v = std::ldexp(static_cast<f32>(mantissa | 1024u), static_cast<int>(exponent) - 25);
        }
        return sign != 0 ? -v : v;
    }

    // Deterministic generator.
    struct Lcg {
        u32 state;
        auto next() -> u32 {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        }
        auto range(int lo, int hi) -> int { return lo + static_cast<int>(next() % static_cast<u32>(hi - lo + 1)); }
    };

    // A source image in one pixel type, with optional padding bytes at the end of each row and after the last row.
    struct Image {
        u32 width = 0;
        u32 height = 0;
        PixelType type = PixelType::RGBA8_UNORM;
        std::size_t pitch = 0;
        std::vector<u8> bytes;

        static auto pixel_bytes(PixelType type) -> std::size_t {
            switch(type) {
            case PixelType::RGBA8_UNORM:
            case PixelType::RGBA8_SNORM: return 4;
            case PixelType::RGBA16_FLOAT: return 8;
            case PixelType::RGBA32_FLOAT: return 16;
            }
            return 4;
        }

        Image(u32 w, u32 h, PixelType t, std::size_t extra_pitch = 0, u8 fill = 0) : width{w}, height{h}, type{t} {
            pitch = static_cast<std::size_t>(w) * pixel_bytes(t) + extra_pitch;
            bytes.assign(pitch * h + 64, fill);
        }

        [[nodiscard]] auto pixel(u32 x, u32 y) -> u8* { return bytes.data() + y * pitch + x * pixel_bytes(type); }
        [[nodiscard]] auto pixel(u32 x, u32 y) const -> const u8* { return bytes.data() + y * pitch + x * pixel_bytes(type); }

        [[nodiscard]] auto surface(bool packed_pitch = false) const -> slop::Surface {
            return {.pixels = bytes.data(), .width = width, .height = height, .row_pitch = packed_pitch ? 0 : pitch, .type = type};
        }

        // Channel value as a float: 0..255 for UNORM, -127..127 for SNORM (-128 read as -127), the value for floats.
        [[nodiscard]] auto value(u32 x, u32 y, u32 c) const -> f64 {
            const u8* p = bytes.data() + y * pitch + x * pixel_bytes(type);
            switch(type) {
            case PixelType::RGBA8_UNORM: return p[c];
            case PixelType::RGBA8_SNORM: return std::max(-127, static_cast<int>(static_cast<i8>(p[c])));
            case PixelType::RGBA16_FLOAT: {
                u16 h = 0;
                std::memcpy(&h, p + c * 2, 2);
                return static_cast<f64>(half_to_float(h));
            }
            case PixelType::RGBA32_FLOAT: {
                f32 f = 0;
                std::memcpy(&f, p + c * 4, 4);
                return static_cast<f64>(f);
            }
            }
            return 0;
        }

        void set_u8(u32 x, u32 y, std::array<u8, 4> v) { std::memcpy(pixel(x, y), v.data(), 4); }
        void set_half(u32 x, u32 y, std::array<u16, 4> v) {
            if(type == PixelType::RGBA16_FLOAT) {
                std::memcpy(pixel(x, y), v.data(), 8);
            } else {
                const std::array<f32, 4> f = {half_to_float(v[0]), half_to_float(v[1]), half_to_float(v[2]), half_to_float(v[3])};
                std::memcpy(pixel(x, y), f.data(), 16);
            }
        }
        void set_f32(u32 x, u32 y, std::array<f32, 4> v) { std::memcpy(pixel(x, y), v.data(), 16); }
    };

    // Smooth gradients, mild noise and a few hard edges; alpha is a ramp with a cut-out.
    auto make_ldr(u32 w, u32 h, PixelType type, std::size_t extra_pitch = 0, u8 fill = 0, u32 seed = 1) -> Image {
        Image image{w, h, type, extra_pitch, fill};
        Lcg rng{seed};
        for(u32 y = 0; y < h; ++y) {
            for(u32 x = 0; x < w; ++x) {
                const int r = static_cast<int>(x * 255 / std::max(1u, w - 1)) + rng.range(-4, 4);
                const int g = static_cast<int>(y * 255 / std::max(1u, h - 1)) + rng.range(-4, 4);
                const int b = ((x / 16 + y / 16) % 2 == 0 ? 60 : 190) + rng.range(-3, 3);
                const int a = (x > w / 2 && y > h / 2) ? 0 : static_cast<int>((x + y) * 255 / std::max(1u, w + h - 2));
                std::array<int, 4> v = {r, g, b, a};
                std::array<u8, 4> stored = {};
                for(u32 c = 0; c < 4; ++c) {
                    if(type == PixelType::RGBA8_SNORM) {
                        stored[c] = std::bit_cast<u8>(static_cast<i8>(std::clamp(v[c] - 128, -128, 127)));
                    } else {
                        stored[c] = static_cast<u8>(std::clamp(v[c], 0, 255));
                    }
                }
                image.set_u8(x, y, stored);
            }
        }
        return image;
    }

    // HDR like real light: a luminance that spans 2^-4 .. 2^6 across the image (about half an octave per block), times
    // a tint that changes slowly, plus per-channel noise of a few half-float steps. Stored as halves. With sign_blocks,
    // every other 4x4 block is negated (each block keeps one sign).
    auto make_hdr(u32 w, u32 h, PixelType type, bool sign_blocks = false, std::size_t extra_pitch = 0, u8 fill = 0) -> Image {
        Image image{w, h, type, extra_pitch, fill};
        Lcg rng{7};
        // Nearest half to a positive value (only normal halves are produced here), then a few steps of noise.
        const auto to_half = [&](f64 value) {
            int exponent = 0;
            const f64 mantissa = std::frexp(value, &exponent);  // value = mantissa * 2^exponent, mantissa in [0.5, 1)
            const int bits = ((exponent + 14) << 10) + static_cast<int>(std::lround((mantissa * 2.0 - 1.0) * 1024.0)) + rng.range(-4, 4);
            return static_cast<u16>(std::clamp(bits, 0x0400, 0x7BFF));
        };
        for(u32 y = 0; y < h; ++y) {
            for(u32 x = 0; x < w; ++x) {
                const f64 tx = static_cast<f64>(x) / std::max(1u, w - 1);
                const f64 ty = static_cast<f64>(y) / std::max(1u, h - 1);
                const f64 luminance = std::exp2(-4.0 + 10.0 * (0.6 * tx + 0.4 * ty));
                std::array<u16, 4> v = {to_half(luminance), to_half(luminance * (0.6 + 0.3 * tx)), to_half(luminance * (0.3 + 0.5 * ty)), 0x3C00};
                if(sign_blocks && ((x / 4) + (y / 4)) % 2 == 1) {
                    for(u32 c = 0; c < 3; ++c) { v[c] |= 0x8000u; }
                }
                image.set_half(x, y, v);
            }
        }
        return image;
    }

    // A decoded image: four channels per pixel as doubles, over whole blocks.
    struct Decoded {
        u32 width = 0;  // padded to whole blocks
        u32 height = 0;
        std::vector<f64> values;
        [[nodiscard]] auto at(u32 x, u32 y, u32 c) const -> f64 { return values[(static_cast<std::size_t>(y) * width + x) * 4 + c]; }
    };

    auto decode(Format format, const std::vector<u8>& blocks, u32 width, u32 height) -> Decoded {
        const u32 bw = slop::blocks_for(width);
        const u32 bh = slop::blocks_for(height);
        Decoded out{.width = bw * 4, .height = bh * 4, .values = std::vector<f64>(static_cast<std::size_t>(bw) * bh * 64, 0.0)};
        const u32 block_bytes = slop::format_info(format).block_bytes;
        for(u32 by = 0; by < bh; ++by) {
            for(u32 bx = 0; bx < bw; ++bx) {
                const u8* block = blocks.data() + (static_cast<std::size_t>(by) * bw + bx) * block_bytes;
                std::array<f64, 64> px = {};
                switch(format) {
                case Format::BC1:
                case Format::BC2:
                case Format::BC3:
                case Format::BC7: {
                    std::array<u8, 64> rgba = {};
                    if(format == Format::BC1) { bcdec_bc1(block, rgba.data(), 16); }
                    if(format == Format::BC2) { bcdec_bc2(block, rgba.data(), 16); }
                    if(format == Format::BC3) { bcdec_bc3(block, rgba.data(), 16); }
                    if(format == Format::BC7) { bcdec_bc7(block, rgba.data(), 16); }
                    for(u32 i = 0; i < 64; ++i) { px[i] = rgba[i]; }
                    break;
                }
                case Format::BC4_UNORM:
                case Format::BC4_SNORM:
                case Format::BC5_UNORM:
                case Format::BC5_SNORM: {
                    const bool bc5 = format == Format::BC5_UNORM || format == Format::BC5_SNORM;
                    const int sign = is_signed(format) ? 1 : 0;
                    std::array<u8, 32> raw = {};
                    if(bc5) {
                        bcdec_bc5(block, raw.data(), 8, sign);
                    } else {
                        bcdec_bc4(block, raw.data(), 4, sign);
                    }
                    const u32 channels = bc5 ? 2 : 1;
                    for(u32 i = 0; i < 16; ++i) {
                        for(u32 c = 0; c < channels; ++c) {
                            const u8 b = raw[i * channels + c];
                            px[i * 4 + c] = sign != 0 ? static_cast<f64>(static_cast<i8>(b)) : static_cast<f64>(b);
                        }
                    }
                    break;
                }
                case Format::BC6H_UF16:
                case Format::BC6H_SF16: {
                    std::array<f32, 48> rgb = {};
                    bcdec_bc6h_float(block, rgb.data(), 12, is_signed(format) ? 1 : 0);
                    for(u32 i = 0; i < 16; ++i) {
                        for(u32 c = 0; c < 3; ++c) { px[i * 4 + c] = static_cast<f64>(rgb[i * 3 + c]); }
                    }
                    break;
                }
                }
                for(u32 y = 0; y < 4; ++y) {
                    for(u32 x = 0; x < 4; ++x) {
                        for(u32 c = 0; c < 4; ++c) { out.values[((static_cast<std::size_t>(by) * 4 + y) * out.width + bx * 4 + x) * 4 + c] = px[(y * 4 + x) * 4 + c]; }
                    }
                }
            }
        }
        return out;
    }

    auto encode(Format format, const Image& image, const slop::EncodeOptions& options = {}) -> std::vector<u8> {
        std::vector<u8> out(slop::compressed_size(format, image.width, image.height), 0xCD);
        const Status status = slop::encode(format, image.surface(), out, options);
        REQUIRE_MESSAGE(status == Status::Ok, format_name(format), ": ", slop::status_text(status));
        return out;
    }

    // PSNR over channels [first, first + count) of the width x height region; peak 255.
    auto psnr(const Image& source, const Decoded& decoded, u32 first, u32 count) -> f64 {
        f64 sum = 0;
        for(u32 y = 0; y < source.height; ++y) {
            for(u32 x = 0; x < source.width; ++x) {
                for(u32 c = first; c < first + count; ++c) {
                    const f64 d = source.value(x, y, c) - decoded.at(x, y, c);
                    sum += d * d;
                }
            }
        }
        const f64 mse = sum / (static_cast<f64>(source.width) * source.height * count);
        return mse == 0.0 ? std::numeric_limits<f64>::infinity() : 10.0 * std::log10(255.0 * 255.0 / mse);
    }

    // HDR error: mean and worst |log2(decoded / source)| over RGB (the sign must match).
    struct LogError {
        f64 mean = 0;
        f64 worst = 0;
        bool signs_match = true;
    };
    auto log_error(const Image& source, const Decoded& decoded) -> LogError {
        LogError e;
        f64 sum = 0;
        u32 n = 0;
        for(u32 y = 0; y < source.height; ++y) {
            for(u32 x = 0; x < source.width; ++x) {
                for(u32 c = 0; c < 3; ++c) {
                    const f64 s = source.value(x, y, c);
                    const f64 d = decoded.at(x, y, c);
                    if((s < 0) != (d < 0)) { e.signs_match = false; }
                    const f64 l = std::abs(std::log2(std::max(std::abs(d), 1e-8) / std::abs(s)));
                    sum += l;
                    e.worst = std::max(e.worst, l);
                    ++n;
                }
            }
        }
        e.mean = sum / n;
        return e;
    }

    struct Floor {
        f64 color;  // PSNR of the stored colour channels (dB)
        f64 alpha;  // PSNR of alpha (0: not checked)
    };
    auto floor_for(Format format) -> Floor {
        switch(format) {
        case Format::BC1: return {30, 0};
        case Format::BC2: return {30, 30};
        case Format::BC3: return {30, 38};
        case Format::BC4_UNORM:
        case Format::BC4_SNORM:
        case Format::BC5_UNORM:
        case Format::BC5_SNORM: return {38, 0};
        case Format::BC7: return {32, 32};
        default: return {0, 0};
        }
    }

    auto color_channels(Format format) -> u32 {
        switch(format) {
        case Format::BC4_UNORM:
        case Format::BC4_SNORM: return 1;
        case Format::BC5_UNORM:
        case Format::BC5_SNORM: return 2;
        default: return 3;
        }
    }

    auto source_for(Format format, u32 w, u32 h, PixelType type, std::size_t extra_pitch = 0, u8 fill = 0) -> Image {
        return is_hdr(format) ? make_hdr(w, h, type, format == Format::BC6H_SF16, extra_pitch, fill) : make_ldr(w, h, type, extra_pitch, fill);
    }
}

TEST_CASE("version and format table") {
    CHECK(std::string{slop::version()} == "0.1.0");
    CHECK(SLOP_VERSION_MAJOR == 0);
    CHECK(SLOP_VERSION_MINOR == 1);
    CHECK(SLOP_VERSION_PATCH == 0);
    std::set<std::string> names;
    for(const Format format : slop::all_formats) {
        const slop::FormatInfo info = slop::format_info(format);
        names.insert(info.name);
        const bool small = format == Format::BC1 || format == Format::BC4_UNORM || format == Format::BC4_SNORM;
        CHECK(info.block_bytes == (small ? 8u : 16u));
        CHECK(info.channels >= 1);
        CHECK(info.channels <= 4);
    }
    CHECK(names.size() == slop::all_formats.size());
    CHECK(slop::format_info(static_cast<Format>(200)).block_bytes == 0);
    CHECK(slop::format_info(Format::BC6H_SF16).is_signed);
    CHECK(slop::format_info(Format::BC6H_SF16).hdr);
    CHECK_FALSE(slop::format_info(Format::BC7).hdr);
}

TEST_CASE("accepts() matches the documented table") {
    for(const Format format : slop::all_formats) {
        for(const PixelType type : all_types) {
            bool expected = false;
            if(is_hdr(format)) {
                expected = type == PixelType::RGBA16_FLOAT || type == PixelType::RGBA32_FLOAT;
            } else if(is_signed(format)) {
                expected = type == PixelType::RGBA8_SNORM;
            } else {
                expected = type == PixelType::RGBA8_UNORM;
            }
            CHECK_MESSAGE(slop::accepts(format, type) == expected, format_name(format), " type ", static_cast<int>(type));
        }
    }
    CHECK_FALSE(slop::accepts(static_cast<Format>(77), PixelType::RGBA8_UNORM));
    CHECK_FALSE(slop::accepts(Format::BC1, static_cast<PixelType>(9)));
}

TEST_CASE("compressed_size and blocks_for") {
    CHECK(slop::blocks_for(1) == 1);
    CHECK(slop::blocks_for(4) == 1);
    CHECK(slop::blocks_for(5) == 2);
    CHECK(slop::blocks_for(0) == 0);
    CHECK(slop::blocks_for(0xFFFFFFFFu) == 0x40000000u);
    CHECK(slop::compressed_size(Format::BC1, 13, 7) == 4 * 2 * 8);
    CHECK(slop::compressed_size(Format::BC7, 13, 7) == 4 * 2 * 16);
    CHECK(slop::compressed_size(Format::BC4_SNORM, 1, 1) == 8);
    CHECK(slop::compressed_size(Format::BC6H_UF16, 1, 1) == 16);
    CHECK(slop::compressed_size(static_cast<Format>(10), 4, 4) == 0);
    CHECK(slop::compressed_size(Format::BC7, 0xFFFFFFFFu, 1) == std::size_t{0x40000000} * 16u);
    // 2^30 x 2^30 blocks of 16 bytes is 2^64 bytes: does not fit, so no buffer can be large enough.
    CHECK(slop::compressed_size(Format::BC7, 0xFFFFFFFFu, 0xFFFFFFFFu) == std::numeric_limits<std::size_t>::max());
}

TEST_CASE("every Status path") {
    const Image image = make_ldr(8, 8, PixelType::RGBA8_UNORM);
    std::vector<u8> out(slop::compressed_size(Format::BC1, 8, 8));
    slop::Surface s = image.surface();
    CHECK(slop::encode(Format::BC1, s, out) == Status::Ok);
    CHECK(slop::encode(static_cast<Format>(10), s, out) == Status::InvalidFormat);

    slop::Surface bad = s;
    bad.type = static_cast<PixelType>(4);
    CHECK(slop::encode(Format::BC1, bad, out) == Status::UnsupportedPixelType);
    bad = s;
    bad.pixels = nullptr;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidSurface);
    bad = s;
    bad.width = 0;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidSurface);
    bad = s;
    bad.height = 0;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidSurface);
    bad = s;
    bad.row_pitch = 8 * 4 - 1;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidSurface);
    bad = s;
    bad.row_pitch = 0;  // packed
    CHECK(slop::encode(Format::BC1, bad, out) == Status::Ok);

    CHECK(slop::encode(Format::BC6H_UF16, s, out) == Status::UnsupportedPixelType);
    CHECK(slop::encode(Format::BC4_SNORM, s, out) == Status::UnsupportedPixelType);

    std::vector<u8> small(out.size() - 1);
    CHECK(slop::encode(Format::BC1, s, small) == Status::OutputTooSmall);
    CHECK(slop::encode(Format::BC7, s, out) == Status::OutputTooSmall);  // BC7 needs twice the bytes

    // encode_rows: 2 block rows.
    CHECK(slop::encode_rows(Format::BC1, s, 0, 2, out) == Status::Ok);
    CHECK(slop::encode_rows(Format::BC1, s, 1, 1, out) == Status::Ok);
    CHECK(slop::encode_rows(Format::BC1, s, 2, 0, std::span<u8>{}) == Status::Ok);
    CHECK(slop::encode_rows(Format::BC1, s, 0, 0, std::span<u8>{}) == Status::Ok);
    CHECK(slop::encode_rows(Format::BC1, s, 3, 0, out) == Status::InvalidRange);
    CHECK(slop::encode_rows(Format::BC1, s, 1, 2, out) == Status::InvalidRange);
    CHECK(slop::encode_rows(Format::BC1, s, 0, 0xFFFFFFFFu, out) == Status::InvalidRange);
    CHECK(slop::encode_rows(Format::BC1, s, 1, 1, std::span<u8>{out.data(), 15}) == Status::OutputTooSmall);
    CHECK(slop::encode_rows(Format::BC1, s, 1, 1, std::span<u8>{out.data(), 16}) == Status::Ok);

    std::set<std::string> texts;
    for(int i = 0; i <= static_cast<int>(Status::InvalidRange); ++i) {
        const char* text = slop::status_text(static_cast<Status>(i));
        REQUIRE(text != nullptr);
        texts.insert(text);
    }
    CHECK(texts.size() == 6);
    CHECK(slop::status_text(static_cast<Status>(99)) != nullptr);
}

TEST_CASE("round trip through bcdec stays above a quality floor, at every tier and weighting") {
    constexpr u32 w = 64;
    constexpr u32 h = 64;
    for(const Format format : slop::all_formats) {
        for(const PixelType type : all_types) {
            if(!slop::accepts(format, type)) { continue; }
            const Image image = source_for(format, w, h, type);
            for(const Tier tier : slop::all_tiers) {
                for(const slop::ErrorMetric metric : {slop::ErrorMetric::Uniform, slop::ErrorMetric::Perceptual}) {
                    CAPTURE(format_name(format));
                    CAPTURE(static_cast<int>(type));
                    CAPTURE(slop::tier_name(tier));
                    CAPTURE(static_cast<int>(metric));
                    const std::vector<u8> blocks = encode(format, image, {.tier = tier, .metric = metric});
                    const Decoded decoded = decode(format, blocks, w, h);
                    if(is_hdr(format)) {
                        const LogError e = log_error(image, decoded);
                        CHECK(e.signs_match);
                        CHECK(e.mean < 0.03);
                        CHECK(e.worst < 0.25);
                    } else {
                        const Floor floor = floor_for(format);
                        const f64 slack = metric == slop::ErrorMetric::Perceptual ? 4.0 : 0.0;
                        CHECK(psnr(image, decoded, 0, color_channels(format)) >= floor.color - slack);
                        if(floor.alpha > 0) { CHECK(psnr(image, decoded, 3, 1) >= floor.alpha); }
                    }
                }
            }
        }
    }
}

TEST_CASE("odd sizes: exact output size, nothing written past it, edge blocks repeat the last row and column") {
    for(const Format format : slop::all_formats) {
        for(const auto [w, h] : {std::pair{1u, 1u}, {3u, 5u}, {4u, 4u}, {13u, 7u}, {64u, 64u}, {5u, 1u}, {1u, 9u}}) {
            CAPTURE(format_name(format));
            CAPTURE(w);
            CAPTURE(h);
            const PixelType type = natural_type(format);
            const Image image = source_for(format, w, h, type);
            const std::size_t size = slop::compressed_size(format, w, h);
            std::vector<u8> out(size + 32, 0xA5);
            REQUIRE(slop::encode(format, image.surface(), std::span<u8>{out.data(), size}) == Status::Ok);
            CHECK(std::all_of(out.begin() + static_cast<std::ptrdiff_t>(size), out.end(), [](u8 b) { return b == 0xA5; }));
            out.resize(size);

            // The same image padded to whole blocks by repeating its last column and row encodes identically.
            Image padded{slop::blocks_for(w) * 4, slop::blocks_for(h) * 4, type};
            for(u32 y = 0; y < padded.height; ++y) {
                for(u32 x = 0; x < padded.width; ++x) { std::memcpy(padded.pixel(x, y), image.pixel(std::min(x, w - 1), std::min(y, h - 1)), Image::pixel_bytes(type)); }
            }
            CHECK(encode(format, padded) == out);
        }
    }
}

TEST_CASE("row-pitch padding and bytes after the image are never read") {
    for(const Format format : slop::all_formats) {
        CAPTURE(format_name(format));
        const PixelType type = natural_type(format);
        // The same pixels with padding filled two different ways must encode identically.
        const Image a = source_for(format, 13, 7, type, 24, 0x00);
        const Image b = source_for(format, 13, 7, type, 24, 0xFF);
        const Image packed = source_for(format, 13, 7, type, 0, 0x7F);
        const std::vector<u8> ea = encode(format, a);
        CHECK(ea == encode(format, b));
        CHECK(ea == encode(format, packed));
        std::vector<u8> out(ea.size());
        REQUIRE(slop::encode(format, packed.surface(true), out) == Status::Ok);
        CHECK(out == ea);
    }
}

TEST_CASE("encode_rows joins into encode's output for every split; encoding is deterministic") {
    constexpr u32 w = 21;
    constexpr u32 h = 23;  // 6 block rows, the last partial
    const u32 rows = slop::blocks_for(h);
    for(const Format format : slop::all_formats) {
        CAPTURE(format_name(format));
        const Image image = source_for(format, w, h, natural_type(format));
        for(const Tier tier : {Tier::Realtime, Tier::Fast}) {
            const slop::EncodeOptions options{.tier = tier};
            const std::vector<u8> whole = encode(format, image, options);
            CHECK(whole == encode(format, image, options));
            const std::size_t row_bytes = whole.size() / rows;
            for(u32 split = 0; split <= rows; ++split) {
                std::vector<u8> joined(whole.size(), 0);
                REQUIRE(slop::encode_rows(format, image.surface(), 0, split, std::span<u8>{joined.data(), split * row_bytes}, options) == Status::Ok);
                REQUIRE(slop::encode_rows(format, image.surface(), split, rows - split, std::span<u8>{joined.data() + split * row_bytes, (rows - split) * row_bytes},
                            options) == Status::Ok);
                CHECK(joined == whole);
            }
            std::vector<u8> one_by_one(whole.size(), 0);
            for(u32 r = 0; r < rows; ++r) {
                REQUIRE(slop::encode_rows(format, image.surface(), r, 1, std::span<u8>{one_by_one.data() + r * row_bytes, row_bytes}, options) == Status::Ok);
            }
            CHECK(one_by_one == whole);
        }
    }
}

TEST_CASE("tiers have names; tiers past Production read as Production") {
    std::set<std::string> names;
    for(const Tier tier : slop::all_tiers) {
        const std::string name = slop::tier_name(tier);
        CHECK(!name.empty());
        names.insert(name);
    }
    CHECK(names.size() == slop::all_tiers.size());
    CHECK(std::string{slop::tier_name(Tier::Production)} == "production");
    CHECK(std::string{slop::tier_name(static_cast<Tier>(99))}.empty());
    CHECK(std::is_sorted(slop::all_tiers.begin(), slop::all_tiers.end()));
    CHECK(std::find(slop::all_tiers.begin(), slop::all_tiers.end(), slop::default_tier) != slop::all_tiers.end());

    const Image image = make_ldr(16, 16, PixelType::RGBA8_UNORM);
    for(const Format format : {Format::BC1, Format::BC3, Format::BC4_UNORM, Format::BC7}) {
        CAPTURE(format_name(format));
        CHECK(encode(format, image, {.tier = static_cast<Tier>(99)}) == encode(format, image, {.tier = Tier::Production}));
        // For now every tier from Fast up takes the same path; relax this once High and Production do more.
        const auto fast = encode(format, image, {.tier = Tier::Fast});
        for(const Tier tier : {Tier::Balanced, Tier::High, Tier::Production}) {
            CAPTURE(slop::tier_name(tier));
            CHECK(encode(format, image, {.tier = tier}) == fast);
        }
    }
}

TEST_CASE("channel weights that are not positive and finite count as 0") {
    const Image image = make_ldr(16, 16, PixelType::RGBA8_UNORM);
    for(const Format format : {Format::BC1, Format::BC3, Format::BC7}) {
        CAPTURE(format_name(format));
        const auto zero_alpha = encode(format, image, {.tier = Tier::Fast, .channel_weights = {1, 1, 1, 0}});
        CHECK(encode(format, image, {.tier = Tier::Fast, .channel_weights = {1, 1, 1, -3}}) == zero_alpha);
        CHECK(encode(format, image, {.tier = Tier::Fast, .channel_weights = {1, 1, 1, std::numeric_limits<f32>::quiet_NaN()}}) == zero_alpha);
        CHECK(encode(format, image, {.tier = Tier::Fast, .channel_weights = {1, 1, 1, std::numeric_limits<f32>::infinity()}}) == zero_alpha);
    }
    // All-zero weights still encode.
    const auto blocks = encode(Format::BC7, image, {.channel_weights = {0, 0, 0, 0}});
    CHECK(blocks.size() == slop::compressed_size(Format::BC7, 16, 16));
    // A mode mask without mode 6 falls back to the default modes.
    CHECK(encode(Format::BC7, image, {.bc7_mode_mask = 0x01}) == encode(Format::BC7, image));
}

TEST_CASE("BC4 and BC5 read only their channels") {
    Image a = make_ldr(12, 8, PixelType::RGBA8_UNORM);
    Image b = a;
    for(u32 y = 0; y < 8; ++y) {
        for(u32 x = 0; x < 12; ++x) {
            b.pixel(x, y)[2] = static_cast<u8>(x * 20);
            b.pixel(x, y)[3] = static_cast<u8>(255 - y * 30);
        }
    }
    CHECK(encode(Format::BC5_UNORM, a) == encode(Format::BC5_UNORM, b));
    for(u32 y = 0; y < 8; ++y) {
        for(u32 x = 0; x < 12; ++x) { b.pixel(x, y)[1] = static_cast<u8>(x * y); }
    }
    CHECK(encode(Format::BC4_UNORM, a) == encode(Format::BC4_UNORM, b));
}

TEST_CASE("solid blocks") {
    SUBCASE("BC1: a 565-exact colour is lossless at every tier") {
        Image image{8, 8, PixelType::RGBA8_UNORM};
        for(u32 y = 0; y < 8; ++y) {
            for(u32 x = 0; x < 8; ++x) { image.set_u8(x, y, {0xFF, 0x82, 0x00, 0xFF}); }  // 6-bit 32 -> 130
        }
        for(const Tier tier : slop::all_tiers) {
            CAPTURE(slop::tier_name(tier));
            CHECK(std::isinf(psnr(image, decode(Format::BC1, encode(Format::BC1, image, {.tier = tier}), 8, 8), 0, 3)));
        }
    }
    SUBCASE("BC4/BC5: every value is lossless, UNORM and SNORM") {
        for(const Format format : {Format::BC4_UNORM, Format::BC4_SNORM, Format::BC5_UNORM, Format::BC5_SNORM}) {
            CAPTURE(format_name(format));
            const bool sign = is_signed(format);
            bool all = true;
            for(int v = sign ? -127 : 0; v <= (sign ? 127 : 255); ++v) {
                Image image{4, 4, sign ? PixelType::RGBA8_SNORM : PixelType::RGBA8_UNORM};
                const u8 stored = sign ? std::bit_cast<u8>(static_cast<i8>(v)) : static_cast<u8>(v);
                const u8 other = sign ? std::bit_cast<u8>(static_cast<i8>(-v)) : static_cast<u8>(255 - v);
                for(u32 y = 0; y < 4; ++y) {
                    for(u32 x = 0; x < 4; ++x) { image.set_u8(x, y, {stored, other, 0, 0}); }
                }
                for(const Tier tier : {Tier::Realtime, Tier::Fast}) {
                    const Decoded d = decode(format, encode(format, image, {.tier = tier}), 4, 4);
                    all = all && std::isinf(psnr(image, d, 0, color_channels(format)));
                }
            }
            CHECK(all);
        }
    }
    SUBCASE("BC2 alpha: multiples of 17 are lossless; BC3 alpha: any value is lossless") {
        bool bc2 = true;
        bool bc3 = true;
        for(int a = 0; a < 256; ++a) {
            Image image{4, 4, PixelType::RGBA8_UNORM};
            for(u32 y = 0; y < 4; ++y) {
                for(u32 x = 0; x < 4; ++x) { image.set_u8(x, y, {0, 0, 0, static_cast<u8>(a)}); }
            }
            const Decoded d3 = decode(Format::BC3, encode(Format::BC3, image), 4, 4);
            bc3 = bc3 && d3.at(0, 0, 3) == a && d3.at(3, 3, 3) == a;
            if(a % 17 == 0) {
                const Decoded d2 = decode(Format::BC2, encode(Format::BC2, image), 4, 4);
                bc2 = bc2 && d2.at(0, 0, 3) == a && d2.at(3, 3, 3) == a;
            }
        }
        CHECK(bc2);
        CHECK(bc3);
    }
    SUBCASE("BC7: any solid colour comes back within 1") {
        Lcg rng{3};
        f64 worst = 0;
        for(int i = 0; i < 200; ++i) {
            const std::array<u8, 4> c = {static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)),
                static_cast<u8>(rng.range(0, 255))};
            Image image{4, 4, PixelType::RGBA8_UNORM};
            for(u32 y = 0; y < 4; ++y) {
                for(u32 x = 0; x < 4; ++x) { image.set_u8(x, y, c); }
            }
            const Decoded d = decode(Format::BC7, encode(Format::BC7, image), 4, 4);
            for(u32 ch = 0; ch < 4; ++ch) { worst = std::max(worst, std::abs(d.at(1, 2, ch) - c[ch])); }
        }
        CHECK(worst <= 1.0);
    }
    SUBCASE("BC6H: a solid colour comes back within 4%, with its sign") {
        for(const Format format : {Format::BC6H_UF16, Format::BC6H_SF16}) {
            for(const f32 v : {0.001f, 0.18f, 1.0f, 3.7f, 1000.0f, 60000.0f, -0.5f, -42.0f}) {
                if(v < 0 && format == Format::BC6H_UF16) { continue; }
                CAPTURE(format_name(format));
                CAPTURE(v);
                Image image{4, 4, PixelType::RGBA32_FLOAT};
                for(u32 y = 0; y < 4; ++y) {
                    for(u32 x = 0; x < 4; ++x) { image.set_f32(x, y, {v, v * 0.5f, v * 0.25f, 1.0f}); }
                }
                const Decoded d = decode(format, encode(format, image), 4, 4);
                for(u32 ch = 0; ch < 3; ++ch) {
                    const f64 expected = image.value(2, 1, ch);
                    CHECK(std::abs(d.at(2, 1, ch) - expected) <= 0.04 * std::abs(expected));
                }
            }
        }
    }
}

TEST_CASE("SNORM: -128 is read as -127") {
    for(const Format format : {Format::BC4_SNORM, Format::BC5_SNORM}) {
        CAPTURE(format_name(format));
        Image low{8, 4, PixelType::RGBA8_SNORM};
        Image clamped{8, 4, PixelType::RGBA8_SNORM};
        for(u32 y = 0; y < 4; ++y) {
            for(u32 x = 0; x < 8; ++x) {
                const u8 v = x < 4 ? 0x80 : std::bit_cast<u8>(static_cast<i8>(static_cast<int>(x * 20) - 100));
                low.set_u8(x, y, {v, v, 0, 0});
                clamped.set_u8(x, y, {x < 4 ? std::bit_cast<u8>(i8{-127}) : v, x < 4 ? std::bit_cast<u8>(i8{-127}) : v, 0, 0});
            }
        }
        const std::vector<u8> blocks = encode(format, low);
        CHECK(blocks == encode(format, clamped));
        const Decoded d = decode(format, blocks, 8, 4);
        CHECK(d.at(0, 0, 0) == -127);
    }
}

TEST_CASE("BC6H inputs: UF16 maps NaN and negatives to 0, both clamp infinities; F16 and F32 agree") {
    const f32 nan = std::numeric_limits<f32>::quiet_NaN();
    const f32 inf = std::numeric_limits<f32>::infinity();
    SUBCASE("UF16 NaN and negatives") {
        Image image{8, 4, PixelType::RGBA32_FLOAT};
        for(u32 y = 0; y < 4; ++y) {
            for(u32 x = 0; x < 4; ++x) { image.set_f32(x, y, {nan, -1.0f, -0.0f, 1.0f}); }
            for(u32 x = 4; x < 8; ++x) { image.set_f32(x, y, {-inf, -65504.0f, nan, 1.0f}); }
        }
        const Decoded d = decode(Format::BC6H_UF16, encode(Format::BC6H_UF16, image), 8, 4);
        bool zero = true;
        for(u32 y = 0; y < 4; ++y) {
            for(u32 x = 0; x < 8; ++x) {
                for(u32 c = 0; c < 3; ++c) { zero = zero && d.at(x, y, c) == 0.0; }
            }
        }
        CHECK(zero);
    }
    SUBCASE("infinities clamp to the largest half") {
        for(const Format format : {Format::BC6H_UF16, Format::BC6H_SF16}) {
            CAPTURE(format_name(format));
            Image image{4, 4, PixelType::RGBA32_FLOAT};
            for(u32 y = 0; y < 4; ++y) {
                for(u32 x = 0; x < 4; ++x) { image.set_f32(x, y, {inf, 70000.0f, 65504.0f, 1.0f}); }
            }
            const Decoded d = decode(format, encode(format, image), 4, 4);
            for(u32 c = 0; c < 3; ++c) {
                CHECK(std::isfinite(d.at(0, 0, c)));
                CHECK(d.at(0, 0, c) > 60000.0);
            }
        }
    }
    SUBCASE("SF16 NaN becomes 0, the sign of other values is kept") {
        Image image{8, 4, PixelType::RGBA32_FLOAT};
        for(u32 y = 0; y < 4; ++y) {
            for(u32 x = 0; x < 4; ++x) { image.set_f32(x, y, {nan, nan, nan, 1.0f}); }
            for(u32 x = 4; x < 8; ++x) { image.set_f32(x, y, {-2.0f - static_cast<f32>(x), -0.25f, -inf, 1.0f}); }
        }
        const Decoded d = decode(Format::BC6H_SF16, encode(Format::BC6H_SF16, image), 8, 4);
        CHECK(d.at(1, 1, 0) == 0.0);
        CHECK(d.at(1, 1, 2) == 0.0);
        CHECK(d.at(5, 2, 0) < -6.0);
        CHECK(d.at(5, 2, 1) < -0.2);
        CHECK(d.at(5, 2, 2) < -60000.0);
    }
    SUBCASE("RGBA16_FLOAT and RGBA32_FLOAT holding the same values encode identically") {
        for(const Format format : {Format::BC6H_UF16, Format::BC6H_SF16}) {
            CAPTURE(format_name(format));
            const bool sign = format == Format::BC6H_SF16;
            CHECK(encode(format, make_hdr(21, 11, PixelType::RGBA16_FLOAT, sign)) == encode(format, make_hdr(21, 11, PixelType::RGBA32_FLOAT, sign)));
        }
    }
}

TEST_CASE("BC1 modes: punch-through alpha, opaque blocks never use index 3") {
    const Image image = make_ldr(32, 32, PixelType::RGBA8_UNORM);
    const auto blocks_of = [](const std::vector<u8>& bytes, auto&& visit) {
        for(std::size_t i = 0; i < bytes.size(); i += 8) {
            const u16 c0 = static_cast<u16>(bytes[i] | (bytes[i + 1] << 8));
            const u16 c1 = static_cast<u16>(bytes[i + 2] | (bytes[i + 3] << 8));
            u32 indices = 0;
            std::memcpy(&indices, bytes.data() + i + 4, 4);
            visit(c0, c1, indices);
        }
    };
    const auto uses_index3 = [](u32 indices) {
        for(u32 p = 0; p < 16; ++p) {
            if(((indices >> (2 * p)) & 3u) == 3u) { return true; }
        }
        return false;
    };

    SUBCASE("threshold 0: opaque, whatever the alpha") {
        for(const Tier tier : slop::all_tiers) {
            const std::vector<u8> bytes = encode(Format::BC1, image, {.tier = tier});
            bool opaque = true;
            blocks_of(bytes, [&](u16 c0, u16 c1, u32 indices) { opaque = opaque && (c0 > c1 || !uses_index3(indices)); });
            CHECK(opaque);
            const Decoded d = decode(Format::BC1, bytes, 32, 32);
            bool alpha = true;
            for(u32 y = 0; y < 32; ++y) {
                for(u32 x = 0; x < 32; ++x) { alpha = alpha && d.at(x, y, 3) == 255; }
            }
            CHECK(alpha);
        }
    }
    SUBCASE("no 3-colour mode when it is not allowed") {
        const std::vector<u8> bytes = encode(Format::BC1, image, {.tier = Tier::Production, .bc1_allow_three_color = false});
        bool four = true;
        blocks_of(bytes, [&](u16 c0, u16 c1, u32 indices) { four = four && (c0 > c1 || (c0 == c1 && indices == 0)); });
        CHECK(four);
    }
    SUBCASE("threshold 128: pixels below it decode as transparent black, the rest opaque") {
        for(const Tier tier : {Tier::Realtime, Tier::Fast}) {
            CAPTURE(slop::tier_name(tier));
            const std::vector<u8> bytes = encode(Format::BC1, image, {.tier = tier, .bc1_alpha_threshold = 128});
            const Decoded d = decode(Format::BC1, bytes, 32, 32);
            bool ok = true;
            for(u32 y = 0; y < 32; ++y) {
                for(u32 x = 0; x < 32; ++x) {
                    const bool transparent = image.value(x, y, 3) < 128;
                    ok = ok && d.at(x, y, 3) == (transparent ? 0 : 255);
                    if(transparent) { ok = ok && d.at(x, y, 0) == 0 && d.at(x, y, 1) == 0 && d.at(x, y, 2) == 0; }
                }
            }
            CHECK(ok);
        }
    }
    SUBCASE("BC2 and BC3 colour never depends on alpha") {
        Image opaque = image;
        for(u32 y = 0; y < 32; ++y) {
            for(u32 x = 0; x < 32; ++x) { opaque.pixel(x, y)[3] = 255; }
        }
        for(const Format format : {Format::BC2, Format::BC3}) {
            const auto with_alpha = encode(format, image, {.tier = Tier::Fast});
            const auto without = encode(format, opaque, {.tier = Tier::Fast});
            bool same = true;
            for(std::size_t i = 0; i < with_alpha.size(); i += 16) { same = same && std::memcmp(with_alpha.data() + i + 8, without.data() + i + 8, 8) == 0; }
            CHECK(same);
        }
    }
}
