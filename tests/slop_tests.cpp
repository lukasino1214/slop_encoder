// Unit tests of the public interface. Every encoded block is decoded with bcdec (the reference decoder the harness
// also uses), never with anything from the library.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <slop/slop.hpp>

// The precise BC4/BC5 path, as the harness uses (cmake/bcdec.cmake builds the implementation with it).
#define BCDEC_BC4BC5_PRECISE
#include <bcdec.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace {
    using u8 = std::uint8_t;
    using u16 = std::uint16_t;
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;
    using i8 = std::int8_t;
    using f32 = float;
    using f64 = double;
    using slop::Format;
    using slop::PixelType;
    using slop::Status;
    using slop::Quality;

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

        [[nodiscard]] auto view(bool packed_pitch = false) const -> slop::ImageView {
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
        const Status status = slop::encode(format, image.view(), out, options);
        REQUIRE_MESSAGE(status == Status::Ok, format_name(format), ": ", slop::to_string(status));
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

    // The squared error of channels [first, first + count) (RGB by default) of every 4x4 block, in raster order of
    // the blocks.
    auto block_errors(const Image& source, const Decoded& decoded, u32 first = 0, u32 count = 3) -> std::vector<f64> {
        const u32 bw = slop::blocks_for(source.width);
        const u32 bh = slop::blocks_for(source.height);
        std::vector<f64> errors(static_cast<std::size_t>(bw) * bh, 0.0);
        for(u32 y = 0; y < source.height; ++y) {
            for(u32 x = 0; x < source.width; ++x) {
                for(u32 c = first; c < first + count; ++c) {
                    const f64 d = source.value(x, y, c) - decoded.at(x, y, c);
                    errors[static_cast<std::size_t>(y / 4) * bw + x / 4] += d * d;
                }
            }
        }
        return errors;
    }

    // An image of 4x4 blocks; block(bx, by) gives the colour of each pixel (x, y in 0..3) of a block. Opaque.
    template<typename Pixel>
    auto make_blocks(u32 blocks_x, u32 blocks_y, Pixel&& pixel) -> Image {
        Image image{blocks_x * 4, blocks_y * 4, PixelType::RGBA8_UNORM};
        for(u32 y = 0; y < image.height; ++y) {
            for(u32 x = 0; x < image.width; ++x) {
                const std::array<u8, 3> c = pixel(x / 4, y / 4, x % 4, y % 4);
                image.set_u8(x, y, {c[0], c[1], c[2], 255});
            }
        }
        return image;
    }

    // A BC1 colour block with every pixel on the same index (the BC1 order: 0, 1 the endpoints, 2, 3 the others).
    auto bc1_block(u16 c0, u16 c1, u32 index) -> std::array<u8, 16> {
        std::array<u8, 16> block = {};
        block[0] = static_cast<u8>(c0);
        block[1] = static_cast<u8>(c0 >> 8);
        block[2] = static_cast<u8>(c1);
        block[3] = static_cast<u8>(c1 >> 8);
        u32 bits = 0;
        for(u32 i = 0; i < 16; ++i) { bits |= index << (2 * i); }
        std::memcpy(block.data() + 4, &bits, 4);
        return block;
    }

    // A 565 colour with one channel set (0 = R, 1 = G, 2 = B) to field q and the others 0.
    auto one_channel(u32 channel, u32 q) -> u16 {
        constexpr std::array<u32, 3> shift = {11, 5, 0};
        return static_cast<u16>(q << shift[channel]);
    }

    // 16 values of one channel of a block, in the single-channel encoder's unsigned domain: 0..max with max 255
    // (UNORM) or 254 (SNORM, which stores value - 127).
    using Values = std::array<u8, 16>;

    // The palette of BC4 endpoint bytes e0, e1 as bcdec decodes it, in the unsigned domain.
    auto bc4_palette(u8 e0, u8 e1, bool sign) -> std::array<int, 8> {
        std::array<u8, 8> block = {e0, e1};
        u64 bits = 0;
        for(u32 i = 0; i < 16; ++i) { bits |= static_cast<u64>(i & 7u) << (3 * i); }  // pixel i on entry i % 8
        for(u32 j = 0; j < 6; ++j) { block[2 + j] = static_cast<u8>(bits >> (8 * j)); }
        std::array<u8, 16> decoded = {};
        bcdec_bc4(block.data(), decoded.data(), 4, sign ? 1 : 0);
        std::array<int, 8> palette = {};
        for(u32 k = 0; k < 8; ++k) { palette[k] = sign ? static_cast<int>(static_cast<i8>(decoded[k])) + 127 : static_cast<int>(decoded[k]); }
        return palette;
    }

    // A random endpoint byte for the unsigned-domain value range 0..max (SNORM bytes never -128).
    auto endpoint_byte(Lcg& rng, bool sign) -> u8 { return sign ? static_cast<u8>(rng.range(0, 254) - 127) : static_cast<u8>(rng.range(0, 255)); }

    // Blocks of the kinds real masks and normal maps have, plus the hard cases: noise over the whole range and in a
    // narrow window, shallow and steep ramps, edges, clusters with pixels at 0 and max, and blocks drawn from a decoded
    // palette of either mode.
    auto varied_blocks(Lcg& rng, bool sign, u32 count) -> std::vector<Values> {
        const int max = sign ? 254 : 255;
        const auto clamp = [&](int v) { return static_cast<u8>(std::clamp(v, 0, max)); };
        std::vector<Values> blocks;
        for(u32 n = 0; n < count; ++n) {
            Values v = {};
            switch(n % 8) {
            case 0:
                for(u8& x : v) { x = clamp(rng.range(0, max)); }
                break;
            case 1: {
                const int a = rng.range(0, max);
                const int w = rng.range(1, 24);
                for(u8& x : v) { x = clamp(a + rng.range(0, w)); }
                break;
            }
            case 2: {
                const int base = rng.range(0, max - 8);
                const int q = rng.range(3, 8);
                for(u32 i = 0; i < 16; ++i) { v[i] = clamp(base + static_cast<int>(i % 4 + 4 * (n % 3)) / q + static_cast<int>(i / 4) / 3); }
                break;
            }
            case 3: {
                const int base = rng.range(0, max);
                const int dx = rng.range(-20, 20);
                const int dy = rng.range(-20, 20);
                for(u32 i = 0; i < 16; ++i) { v[i] = clamp(base + dx * static_cast<int>(i % 4) + dy * static_cast<int>(i / 4) + rng.range(-2, 2)); }
                break;
            }
            case 4: {
                const int a = rng.range(0, max);
                const int b = rng.range(0, max);
                const int split = rng.range(1, 6);
                for(u32 i = 0; i < 16; ++i) { v[i] = clamp((static_cast<int>(i % 4 + i / 4) < split ? a : b) + rng.range(-3, 3)); }
                break;
            }
            case 5: {
                const int c = rng.range(0, max);
                for(u8& x : v) {
                    const int pick = rng.range(0, 3);
                    x = pick == 0 ? 0 : pick == 1 ? static_cast<u8>(max) : clamp(c + rng.range(-4, 4));
                }
                break;
            }
            default: {
                // One draw per statement, as compilers evaluate a call's arguments and an operator's operands in
                // different orders. This is the order clang-cl used when these draws shared one expression (the second
                // endpoint first); the golden hashes and the margins below were measured on those blocks.
                const u8 e1 = endpoint_byte(rng, sign);
                const u8 e0 = endpoint_byte(rng, sign);
                const std::array<int, 8> palette = bc4_palette(e0, e1, sign);
                for(u8& x : v) {
                    const int entry = palette[static_cast<u32>(rng.range(0, 7))];
                    const int noise = rng.range(-1, 1);
                    x = clamp(entry + noise);
                }
                break;
            }
            }
            blocks.push_back(v);
        }
        return blocks;
    }

    // An image of 16 x count/16 blocks (count a multiple of 16): R block b is blocks[b], G block b is another of the
    // blocks, A block b is blocks[b] again (for BC3 alpha). A signed image stores value - 127 as RGBA8_SNORM.
    auto make_channel_image(const std::vector<Values>& blocks, bool sign) -> Image {
        const auto n = static_cast<u32>(blocks.size());
        Image image{64, n / 16 * 4, sign ? PixelType::RGBA8_SNORM : PixelType::RGBA8_UNORM};
        for(u32 y = 0; y < image.height; ++y) {
            for(u32 x = 0; x < image.width; ++x) {
                const u32 b = (y / 4) * 16 + x / 4;
                const u32 i = (y % 4) * 4 + x % 4;
                const u8 r = blocks[b][i];
                const u8 g = blocks[(b * 7 + 3) % n][i];
                image.set_u8(x, y, {static_cast<u8>(sign ? r - 127 : r), static_cast<u8>(sign ? g - 127 : g), 0, sign ? u8{0} : r});
            }
        }
        return image;
    }

    // The formats that use the single-channel encoder, with the channels it codes.
    struct ChannelCase {
        Format format;
        u32 first;
        u32 count;
    };
    constexpr std::array channel_cases = {ChannelCase{Format::BC4_UNORM, 0, 1}, ChannelCase{Format::BC4_SNORM, 0, 1}, ChannelCase{Format::BC5_UNORM, 0, 2},
        ChannelCase{Format::BC5_SNORM, 0, 2}, ChannelCase{Format::BC3, 3, 1}};

    // The squared error of every block in the channels the case codes. BC3 alpha is decoded with bcdec's BC4 path: the
    // D3D rounding the encoder targets (bcdec's BC3 path truncates instead).
    auto channel_errors(const ChannelCase& cc, const Image& image, Quality tier) -> std::vector<f64> {
        const std::vector<u8> bytes = encode(cc.format, image, {.quality = tier});
        Decoded decoded = decode(cc.format, bytes, image.width, image.height);
        if(cc.format == Format::BC3) {
            const u32 bw = slop::blocks_for(image.width);
            for(u32 b = 0; b < bw * slop::blocks_for(image.height); ++b) {
                std::array<u8, 16> alpha = {};
                bcdec_bc4(bytes.data() + static_cast<std::size_t>(b) * 16, alpha.data(), 4, 0);
                for(u32 i = 0; i < 16; ++i) {
                    const std::size_t x = (b % bw) * 4 + i % 4;
                    const std::size_t y = (b / bw) * 4 + i / 4;
                    decoded.values[(y * decoded.width + x) * 4 + 3] = alpha[i];
                }
            }
        }
        return block_errors(image, decoded, cc.first, cc.count);
    }

    // The least squared error any of the 65536 endpoint byte pairs gives each block, as bcdec decodes them.
    auto bc4_optimum(const std::vector<Values>& blocks, bool sign) -> std::vector<f64> {
        std::vector<u32> best(blocks.size(), std::numeric_limits<u32>::max());
        std::array<u32, 256> least = {};  // per value: the least squared distance to a palette entry
        for(u32 pair = 0; pair < 65536; ++pair) {
            const std::array<int, 8> palette = bc4_palette(static_cast<u8>(pair), static_cast<u8>(pair >> 8), sign);
            for(int v = 0; v < 256; ++v) {
                u32 m = std::numeric_limits<u32>::max();
                for(const int p : palette) { m = std::min(m, static_cast<u32>((v - p) * (v - p))); }
                least[static_cast<u32>(v)] = m;
            }
            for(std::size_t b = 0; b < blocks.size(); ++b) {
                u32 sum = 0;
                for(const u8 v : blocks[b]) { sum += least[v]; }
                best[b] = std::min(best[b], sum);
            }
        }
        return {best.begin(), best.end()};
    }
}

TEST_CASE("version and format table") {
    CHECK(std::string{slop::version()} == SLOP_VERSION_STRING);
    CHECK(std::string{slop::version()} == std::to_string(SLOP_VERSION_MAJOR) + "." + std::to_string(SLOP_VERSION_MINOR) + "." + std::to_string(SLOP_VERSION_PATCH));
    CHECK(std::string{slop::cpu_kernel()}.size() > 0);
    std::set<std::string> names;
    for(const Format format : slop::all_formats) {
        const slop::FormatInfo info = slop::format_info(format);
        names.insert(info.name);
        CHECK(std::string{slop::to_string(format)} == info.name);
        const bool small = format == Format::BC1 || format == Format::BC4_UNORM || format == Format::BC4_SNORM;
        CHECK(info.block_bytes == (small ? 8u : 16u));
        CHECK(info.channels >= 1);
        CHECK(info.channels <= 4);
    }
    CHECK(names.size() == slop::all_formats.size());
    CHECK(slop::format_info(static_cast<Format>(200)).block_bytes == 0);
    CHECK(std::string{slop::to_string(static_cast<Format>(200))}.empty());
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
    slop::ImageView s = image.view();
    CHECK(slop::encode(Format::BC1, s, out) == Status::Ok);
    CHECK(slop::encode(static_cast<Format>(10), s, out) == Status::InvalidFormat);

    slop::ImageView bad = s;
    bad.type = static_cast<PixelType>(4);
    CHECK(slop::encode(Format::BC1, bad, out) == Status::UnsupportedPixelType);
    bad = s;
    bad.pixels = nullptr;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidImage);
    bad = s;
    bad.width = 0;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidImage);
    bad = s;
    bad.height = 0;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidImage);
    bad = s;
    bad.row_pitch = 8 * 4 - 1;
    CHECK(slop::encode(Format::BC1, bad, out) == Status::InvalidImage);
    bad = s;
    bad.row_pitch = 0;  // packed
    CHECK(slop::encode(Format::BC1, bad, out) == Status::Ok);

    CHECK(slop::encode(Format::BC6H_UF16, s, out) == Status::UnsupportedPixelType);
    CHECK(slop::encode(Format::BC4_SNORM, s, out) == Status::UnsupportedPixelType);

    std::vector<u8> small(out.size() - 1);
    CHECK(slop::encode(Format::BC1, s, small) == Status::OutputTooSmall);
    CHECK(slop::encode(Format::BC7, s, out) == Status::OutputTooSmall);  // BC7 needs twice the bytes

    std::set<std::string> texts;
    for(int i = 0; i <= static_cast<int>(Status::UnsupportedCpu); ++i) {
        const char* text = slop::to_string(static_cast<Status>(i));
        REQUIRE(text != nullptr);
        texts.insert(text);
    }
    CHECK(texts.size() == 6);
    CHECK(slop::to_string(static_cast<Status>(99)) != nullptr);
}

TEST_CASE("round trip through bcdec stays above a quality floor, at every tier and weighting") {
    constexpr u32 w = 64;
    constexpr u32 h = 64;
    for(const Format format : slop::all_formats) {
        for(const PixelType type : all_types) {
            if(!slop::accepts(format, type)) { continue; }
            const Image image = source_for(format, w, h, type);
            for(const Quality tier : slop::all_qualities) {
                for(const slop::ErrorMetric metric : {slop::ErrorMetric::Uniform, slop::ErrorMetric::Perceptual}) {
                    CAPTURE(format_name(format));
                    CAPTURE(static_cast<int>(type));
                    CAPTURE(slop::to_string(tier));
                    CAPTURE(static_cast<int>(metric));
                    const std::vector<u8> blocks = encode(format, image, {.quality = tier, .metric = metric});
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
            REQUIRE(slop::encode(format, image.view(), std::span<u8>{out.data(), size}) == Status::Ok);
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
        REQUIRE(slop::encode(format, packed.view(true), out) == Status::Ok);
        CHECK(out == ea);
    }
}

TEST_CASE("bands of the image join into encode's output; encoding is deterministic") {
    // Threads encode bands whose first row is a multiple of 4 (include/slop/encode.hpp): views of the same pixels, with the
    // last band ending in the image's partial block row.
    constexpr u32 w = 21;
    constexpr u32 h = 23;  // 6 block rows, the last partial
    for(const Format format : slop::all_formats) {
        CAPTURE(format_name(format));
        const Image image = source_for(format, w, h, natural_type(format));
        const slop::ImageView view = image.view();
        for(const Quality quality : {Quality::Realtime, Quality::Fast}) {
            const slop::EncodeOptions options{.quality = quality};
            const std::vector<u8> whole = encode(format, image, options);
            CHECK(whole == encode(format, image, options));
            const std::size_t row_bytes = slop::compressed_size(format, w, 4);
            for(const u32 band : {4u, 8u, 12u, 16u, 20u, 24u}) {
                CAPTURE(band);
                std::vector<u8> joined(whole.size(), 0);
                for(u32 y = 0; y < h; y += band) {
                    slop::ImageView part = view;
                    part.pixels = image.pixel(0, y);
                    part.height = std::min(band, h - y);
                    const std::size_t bytes = slop::compressed_size(format, w, part.height);
                    REQUIRE(slop::encode(format, part, std::span<u8>{joined.data() + (y / 4) * row_bytes, bytes}, options) == Status::Ok);
                }
                CHECK(joined == whole);
            }
        }
    }
}

TEST_CASE("qualities have names; qualities past Production read as Production") {
    std::set<std::string> names;
    for(const Quality tier : slop::all_qualities) {
        const std::string name = slop::to_string(tier);
        CHECK(!name.empty());
        names.insert(name);
    }
    CHECK(names.size() == slop::all_qualities.size());
    CHECK(std::string{slop::to_string(Quality::Production)} == "production");
    CHECK(std::string{slop::to_string(static_cast<Quality>(99))}.empty());
    CHECK(std::is_sorted(slop::all_qualities.begin(), slop::all_qualities.end()));
    CHECK(slop::EncodeOptions{}.quality == Quality::Balanced);

    const Image image = make_ldr(16, 16, PixelType::RGBA8_UNORM);
    for(const Format format : {Format::BC1, Format::BC3, Format::BC4_UNORM, Format::BC7}) {
        CAPTURE(format_name(format));
        CHECK(encode(format, image, {.quality = static_cast<Quality>(99)}) == encode(format, image, {.quality = Quality::Production}));
    }
}

TEST_CASE("channel weights that are not positive and finite count as 0") {
    const Image image = make_ldr(16, 16, PixelType::RGBA8_UNORM);
    for(const Format format : {Format::BC1, Format::BC3, Format::BC7}) {
        CAPTURE(format_name(format));
        const auto zero_alpha = encode(format, image, {.quality = Quality::Fast, .channel_weights = {1, 1, 1, 0}});
        CHECK(encode(format, image, {.quality = Quality::Fast, .channel_weights = {1, 1, 1, -3}}) == zero_alpha);
        CHECK(encode(format, image, {.quality = Quality::Fast, .channel_weights = {1, 1, 1, std::numeric_limits<f32>::quiet_NaN()}}) == zero_alpha);
        CHECK(encode(format, image, {.quality = Quality::Fast, .channel_weights = {1, 1, 1, std::numeric_limits<f32>::infinity()}}) == zero_alpha);
    }
    // All-zero weights still encode.
    const auto blocks = encode(Format::BC7, image, {.channel_weights = {0, 0, 0, 0}});
    CHECK(blocks.size() == slop::compressed_size(Format::BC7, 16, 16));
    // A BC7 mode mask of 0 means every mode, as the default; a mask of one mode writes only that mode.
    CHECK(encode(Format::BC7, image, {.bc7 = {.mode_mask = 0}}) == encode(Format::BC7, image));
    for(u32 mode = 0; mode < 8; ++mode) {
        CAPTURE(mode);
        const auto only = encode(Format::BC7, image, {.quality = Quality::Fast, .bc7 = {.mode_mask = static_cast<u8>(1u << mode)}});
        bool all = true;
        for(std::size_t i = 0; i < only.size(); i += 16) { all = all && std::countr_zero(static_cast<u32>(only[i])) == static_cast<int>(mode); }
        CHECK(all);
    }
}

TEST_CASE("alpha modes: names; Opaque reads alpha as 255; Cutout is BC1's punch-through; others read as Blend") {
    using slop::AlphaMode;
    CHECK(std::string{slop::to_string(AlphaMode::Opaque)} == "opaque");
    CHECK(std::string{slop::to_string(AlphaMode::Blend)} == "blend");
    CHECK(std::string{slop::to_string(AlphaMode::Cutout)} == "cutout");
    CHECK(std::string{slop::to_string(static_cast<AlphaMode>(7))}.empty());
    CHECK(slop::EncodeOptions{}.alpha == AlphaMode::Blend);

    // make_ldr's alpha is a ramp with a cut-out; junk is the same image with random alpha, solid with alpha 255.
    const Image image = make_ldr(32, 32, PixelType::RGBA8_UNORM);
    Image junk = image;
    Image solid = image;
    Lcg rng{5};
    for(u32 y = 0; y < 32; ++y) {
        for(u32 x = 0; x < 32; ++x) {
            junk.pixel(x, y)[3] = static_cast<u8>(rng.next() >> 24);
            solid.pixel(x, y)[3] = 255;
        }
    }
    for(const Format format : {Format::BC1, Format::BC2, Format::BC3, Format::BC7}) {
        for(const Quality tier : slop::all_qualities) {
            CAPTURE(format_name(format));
            CAPTURE(slop::to_string(tier));
            // Opaque: the alpha bytes change nothing, and the bytes are those of the image with alpha 255.
            const slop::EncodeOptions opaque{.quality = tier, .channel_weights = {1, 1, 1, 5}, .alpha = AlphaMode::Opaque};
            const std::vector<u8> expected = encode(format, solid, opaque);
            CHECK(encode(format, junk, opaque) == expected);
            CHECK(encode(format, image, opaque) == expected);
            // Cutout changes only BC1; values outside AlphaMode are Blend.
            const std::vector<u8> blend = encode(format, image, {.quality = tier});
            if(format != Format::BC1) { CHECK(encode(format, image, {.quality = tier, .alpha = AlphaMode::Cutout}) == blend); }
            CHECK(encode(format, image, {.quality = tier, .alpha = static_cast<AlphaMode>(9)}) == blend);
        }
    }
    // Opaque decodes alpha as 255 in BC1-BC3 (BC7 may give 254 where a p-bit serves the colour).
    for(const Format format : {Format::BC1, Format::BC2, Format::BC3}) {
        CAPTURE(format_name(format));
        const Decoded d = decode(format, encode(format, junk, {.alpha = AlphaMode::Opaque}), 32, 32);
        bool all = true;
        for(u32 y = 0; y < 32; ++y) {
            for(u32 x = 0; x < 32; ++x) { all = all && d.at(x, y, 3) == 255; }
        }
        CHECK(all);
    }
    // BC7 with junk alpha: Opaque gets the colour search of an opaque image. Against leaving the alpha in the image with
    // a weight of 0 (the old ignore_alpha) it gains up to a few dB of RGB; the search is heuristic, so a tier may lose a
    // little (Balanced tries every rotation of modes 4 and 5 on blocks with alpha), but never more than 0.1 dB.
    for(const Quality tier : slop::all_qualities) {
        CAPTURE(slop::to_string(tier));
        const f64 opaque = psnr(junk, decode(Format::BC7, encode(Format::BC7, junk, {.quality = tier, .alpha = AlphaMode::Opaque}), 32, 32), 0, 3);
        const f64 weight0 = psnr(junk, decode(Format::BC7, encode(Format::BC7, junk, {.quality = tier, .channel_weights = {1, 1, 1, 0}}), 32, 32), 0, 3);
        MESSAGE(std::string{slop::to_string(tier)}, ": Opaque ", opaque, " dB, alpha weight 0 ", weight0, " dB");
        CHECK(opaque >= weight0 - 0.1);
    }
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
        for(const Quality tier : slop::all_qualities) {
            CAPTURE(slop::to_string(tier));
            CHECK(std::isinf(psnr(image, decode(Format::BC1, encode(Format::BC1, image, {.quality = tier}), 8, 8), 0, 3)));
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
                for(const Quality tier : slop::all_qualities) {
                    const Decoded d = decode(format, encode(format, image, {.quality = tier}), 4, 4);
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
    SUBCASE("BC7: any solid colour is lossless at every tier") {
        Lcg rng{3};
        for(const Quality tier : slop::all_qualities) {
            CAPTURE(std::string{slop::to_string(tier)});
            f64 worst = 0;
            for(int i = 0; i < 200; ++i) {
                const std::array<u8, 4> c = {static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)),
                    static_cast<u8>(rng.range(0, 255))};
                Image image{4, 4, PixelType::RGBA8_UNORM};
                for(u32 y = 0; y < 4; ++y) {
                    for(u32 x = 0; x < 4; ++x) { image.set_u8(x, y, c); }
                }
                const Decoded d = decode(Format::BC7, encode(Format::BC7, image, {.quality = tier}), 4, 4);
                for(u32 y = 0; y < 4; ++y) {
                    for(u32 x = 0; x < 4; ++x) {
                        for(u32 ch = 0; ch < 4; ++ch) { worst = std::max(worst, std::abs(d.at(x, y, ch) - c[ch])); }
                    }
                }
            }
            CHECK(worst == 0.0);
        }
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

namespace {
    // 48 halves per block (pixel-major RGB), laid out side by side as an RGBA16_FLOAT image one block high.
    using HalfBlock = std::array<u16, 48>;

    auto make_half_image(const std::vector<HalfBlock>& blocks) -> Image {
        Image image{static_cast<u32>(blocks.size()) * 4, 4, PixelType::RGBA16_FLOAT};
        for(std::size_t b = 0; b < blocks.size(); ++b) {
            for(u32 i = 0; i < 16; ++i) {
                const HalfBlock& h = blocks[b];
                image.set_half(static_cast<u32>(b) * 4 + i % 4, i / 4, {h[i * 3], h[i * 3 + 1], h[i * 3 + 2], 0x3C00});
            }
        }
        return image;
    }

    // A representable half (as the encoder makes its inputs) from its integer: the bits for UF16, sign-magnitude as a
    // signed integer for SF16.
    auto half_from(int v, bool sign) -> u16 {
        v = std::clamp(v, sign ? -0x7BFF : 0, 0x7BFF);
        return v < 0 ? static_cast<u16>(0x8000 | -v) : static_cast<u16>(v);
    }

    auto half_value(u16 h, bool sign) -> f64 { return sign && (h & 0x8000u) != 0 ? -static_cast<f64>(h & 0x7FFFu) : static_cast<f64>(h); }

    // Per block of an RGBA16_FLOAT image of representable halves: the squared error of bcdec's decode in half bits.
    auto bc6h_block_errors(Format format, const Image& image, const std::vector<u8>& blocks) -> std::vector<f64> {
        const bool sign = is_signed(format);
        const u32 bw = slop::blocks_for(image.width);
        const u32 bh = slop::blocks_for(image.height);
        std::vector<f64> errors;
        for(u32 by = 0; by < bh; ++by) {
            for(u32 bx = 0; bx < bw; ++bx) {
                std::array<u16, 48> decoded = {};
                bcdec_bc6h_half(blocks.data() + (static_cast<std::size_t>(by) * bw + bx) * 16, decoded.data(), 12, sign ? 1 : 0);
                f64 e = 0;
                for(u32 i = 0; i < 16; ++i) {
                    const u32 x = std::min(bx * 4 + i % 4, image.width - 1);
                    const u32 y = std::min(by * 4 + i / 4, image.height - 1);
                    for(u32 c = 0; c < 3; ++c) {
                        u16 h = 0;
                        std::memcpy(&h, image.pixel(x, y) + c * 2, 2);
                        const f64 d = half_value(decoded[i * 3 + c], sign) - half_value(h, sign);
                        e += d * d;
                    }
                }
                errors.push_back(e);
            }
        }
        return errors;
    }
}

TEST_CASE("BC6H: a later tier never raises the error of any block") {
    // Uniform weights: the encoder's error is then the squared error in half bits that bcdec gives, up to its f32 sums.
    Lcg rng{17};
    for(const bool sign : {false, true}) {
        CAPTURE(sign);
        const Format format = sign ? Format::BC6H_SF16 : Format::BC6H_UF16;
        const int lo = sign ? -0x7BFF : 0;
        const auto blocks_of = [&](u32 count, auto&& value) {
            std::vector<HalfBlock> v(count);
            for(u32 b = 0; b < count; ++b) {
                for(u32 i = 0; i < 16; ++i) {
                    for(u32 c = 0; c < 3; ++c) { v[b][i * 3 + c] = half_from(value(b, i, c), sign); }
                }
            }
            return v;
        };
        std::vector<std::array<int, 3>> colours(64);
        for(auto& c : colours) { c = {rng.range(lo, 0x7BFF), rng.range(lo, 0x7BFF), rng.range(lo, 0x7BFF)}; }
        const std::vector<Image> images = {
            make_hdr(32, 32, PixelType::RGBA16_FLOAT, sign),
            // A sun on a sky: one pixel many octaves above a smooth blue.
            make_half_image(blocks_of(32, [&](u32 b, u32 i, u32 c) {
                return i == (b % 16) ? 0x7800 + static_cast<int>(c * 0x80) : 0x3000 + static_cast<int>(i % 4) * 16 + static_cast<int>(c) * 0x200 + rng.range(-3, 3);
            })),
            // Steps: a few levels, octaves apart.
            make_half_image(blocks_of(32, [&](u32 b, u32 i, u32 c) { return 0x2000 + static_cast<int>(((i + b) % 3) * 0x1400 + c * 0x100); })),
            // Two colours split down the middle, with a little noise.
            make_half_image(blocks_of(32, [&](u32 b, u32 i, u32 c) { return colours[(b * 2 + (i % 4 >= 2 ? 1 : 0)) % 64][c] + rng.range(-8, 8); })),
            // Noise over every value.
            make_half_image(blocks_of(32, [&](u32, u32, u32) { return rng.range(lo, 0x7BFF); })),
        };
        for(std::size_t n = 0; n < images.size(); ++n) {
            CAPTURE(n);
            std::vector<f64> previous;
            for(const Quality tier : slop::all_qualities) {
                CAPTURE(std::string{slop::to_string(tier)});
                const std::vector<f64> errors = bc6h_block_errors(format, images[n], encode(format, images[n], {.quality = tier}));
                if(!previous.empty()) {
                    std::size_t raised = 0;
                    for(std::size_t b = 0; b < errors.size(); ++b) { raised += errors[b] > previous[b] * (1.0 + 1e-6) ? 1 : 0; }
                    CHECK(raised == 0);
                }
                previous = errors;
            }
        }
    }
}

TEST_CASE("BC6H: flat blocks are lossless at every tier") {
    for(const bool sign : {false, true}) {
        CAPTURE(sign);
        const Format format = sign ? Format::BC6H_SF16 : Format::BC6H_UF16;
        // 0, subnormals, 1.0, the largest half, and a sweep; negated too for SF16.
        std::vector<int> values = {0, 1, 0x3FF, 0x400, 0x3C00, 0x7BFE, 0x7BFF};
        for(int v = 3; v < 0x7BFF; v += 251) { values.push_back(v); }
        if(sign) {
            const std::size_t n = values.size();
            for(std::size_t i = 1; i < n; ++i) { values.push_back(-values[i]); }
        }
        std::vector<HalfBlock> blocks;
        for(std::size_t k = 0; k < values.size(); ++k) {
            HalfBlock h = {};
            const int v = values[k];
            const std::array<int, 3> rgb = {v, values[(k + 1) % values.size()], values[(k + 7) % values.size()]};
            for(u32 i = 0; i < 48; ++i) { h[i] = half_from(rgb[i % 3], sign); }
            blocks.push_back(h);
        }
        const Image image = make_half_image(blocks);
        for(const Quality tier : slop::all_qualities) {
            CAPTURE(std::string{slop::to_string(tier)});
            const std::vector<f64> errors = bc6h_block_errors(format, image, encode(format, image, {.quality = tier}));
            std::size_t lossy = 0;
            for(const f64 e : errors) { lossy += e > 0.0 ? 1 : 0; }
            CHECK(lossy == 0);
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
        for(const Quality tier : slop::all_qualities) {
            const std::vector<u8> bytes = encode(Format::BC1, image, {.quality = tier});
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
        const std::vector<u8> bytes = encode(Format::BC1, image, {.quality = Quality::Production, .bc1 = {.allow_three_color = false}});
        bool four = true;
        blocks_of(bytes, [&](u16 c0, u16 c1, u32 indices) { four = four && (c0 > c1 || (c0 == c1 && indices == 0)); });
        CHECK(four);
    }
    SUBCASE("threshold 128: pixels below it decode as transparent black, the rest opaque") {
        for(const Quality tier : {Quality::Realtime, Quality::Fast}) {
            CAPTURE(slop::to_string(tier));
            const std::vector<u8> bytes = encode(Format::BC1, image, {.quality = tier, .alpha = slop::AlphaMode::Cutout, .alpha_cutoff = 128});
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
            const auto with_alpha = encode(format, image, {.quality = Quality::Fast});
            const auto without = encode(format, opaque, {.quality = Quality::Fast});
            bool same = true;
            for(std::size_t i = 0; i < with_alpha.size(); i += 16) { same = same && std::memcmp(with_alpha.data() + i + 8, without.data() + i + 8, 8) == 0; }
            CHECK(same);
        }
    }
}

TEST_CASE("BC1-BC3 colour: a later tier never raises the error of any block") {
    // Uniform weights: the encoder's error is then exactly the decoder's squared error, block by block.
    Lcg rng{11};
    const std::vector<Image> images = {
        make_ldr(32, 32, PixelType::RGBA8_UNORM),
        // A 2-pixel checker of two random colours per block.
        make_blocks(8, 8,
            [colours = [&] {
                std::vector<std::array<u8, 3>> v;
                for(int i = 0; i < 128; ++i) { v.push_back({static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255))}); }
                return v;
            }()](u32 bx, u32 by, u32 x, u32 y) { return colours[(by * 8 + bx) * 2 + ((x / 2 + y / 2) % 2)]; }),
        // A shallow ramp: a few code values over many pixels.
        make_blocks(16, 4, [](u32 bx, u32 by, u32 x, u32 y) {
            const auto v = static_cast<u8>(96 + (bx * 4 + x) / 6 + by);
            return std::array<u8, 3>{v, static_cast<u8>(v + y / 2), static_cast<u8>(200 - v / 2)};
        }),
        // Noise.
        make_blocks(8, 8, [&](u32, u32, u32, u32) {
            return std::array<u8, 3>{static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255))};
        }),
    };
    for(const Format format : {Format::BC1, Format::BC2, Format::BC3}) {
        CAPTURE(format_name(format));
        for(std::size_t n = 0; n < images.size(); ++n) {
            CAPTURE(n);
            const Image& image = images[n];
            std::vector<f64> previous;
            for(const Quality tier : slop::all_qualities) {
                CAPTURE(std::string{slop::to_string(tier)});
                const std::vector<f64> errors = block_errors(image, decode(format, encode(format, image, {.quality = tier}), image.width, image.height));
                if(!previous.empty()) {
                    std::size_t raised = 0;
                    for(std::size_t b = 0; b < errors.size(); ++b) { raised += errors[b] > previous[b] ? 1 : 0; }
                    CHECK(raised == 0);
                }
                previous = errors;
            }
        }
    }
}

TEST_CASE("BC7: a later tier never raises the error of any block") {
    // The error is bcdec's, in f64; the encoder's is f32 (exact with unit weights), so a relative slack of 1e-6.
    Lcg rng{17};
    const std::vector<Image> images = {
        make_ldr(32, 32, PixelType::RGBA8_UNORM),  // gradients with alpha
        // Two random colours per block, split in half or in a 2-pixel checker.
        make_blocks(8, 8,
            [colours = [&] {
                std::vector<std::array<u8, 3>> v;
                for(int i = 0; i < 128; ++i) { v.push_back({static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255))}); }
                return v;
            }()](u32 bx, u32 by, u32 x, u32 y) { return colours[(by * 8 + bx) * 2 + ((bx + by) % 2 == 0 ? x / 2 : (x / 2 + y / 2) % 2)]; }),
        // A shallow ramp.
        make_blocks(16, 4, [](u32 bx, u32 by, u32 x, u32 y) {
            const auto v = static_cast<u8>(96 + (bx * 4 + x) / 6 + by);
            return std::array<u8, 3>{v, static_cast<u8>(v + y / 2), static_cast<u8>(200 - v / 2)};
        }),
        // Noise.
        make_blocks(8, 8, [&](u32, u32, u32, u32) {
            return std::array<u8, 3>{static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255)), static_cast<u8>(rng.range(0, 255))};
        }),
    };
    // Uniform weights (the error over RGBA) and alpha weight 0 (over RGB).
    for(const u32 channels : {4u, 3u}) {
        CAPTURE(channels);
        const slop::array<f32, 4> weights = {1, 1, 1, channels == 4 ? 1.0f : 0.0f};
        for(std::size_t n = 0; n < images.size(); ++n) {
            CAPTURE(n);
            const Image& image = images[n];
            std::vector<f64> previous;
            for(const Quality tier : slop::all_qualities) {
                CAPTURE(std::string{slop::to_string(tier)});
                const auto blocks = encode(Format::BC7, image, {.quality = tier, .channel_weights = weights});
                const std::vector<f64> errors = block_errors(image, decode(Format::BC7, blocks, image.width, image.height), 0, channels);
                if(!previous.empty()) {
                    std::size_t raised = 0;
                    for(std::size_t b = 0; b < errors.size(); ++b) { raised += errors[b] > previous[b] * (1.0 + 1e-6) ? 1 : 0; }
                    CHECK(raised == 0);
                }
                previous = errors;
            }
        }
    }
}

TEST_CASE("BC1-BC3 colour: a solid colour gets the least error any endpoints give") {
    // Per channel and 8-bit value, the least squared error of the three palette points a solid block can use: an
    // endpoint, the 4-colour point 2/3 a + 1/3 b, and the 3-colour midpoint. Read from bcdec over every field pair.
    std::array<std::array<std::array<f64, 256>, 3>, 3> least = {};  // [point][channel][value]
    for(auto& point : least) {
        for(auto& channel : point) { channel.fill(std::numeric_limits<f64>::infinity()); }
    }
    for(u32 c = 0; c < 3; ++c) {
        const u32 max = c == 1 ? 63 : 31;
        for(u32 a = 0; a <= max; ++a) {
            for(u32 b = 0; b <= max; ++b) {
                const u16 ca = one_channel(c, a);
                const u16 cb = one_channel(c, b);
                std::array<u8, 64> rgba = {};
                std::array<f64, 3> decoded = {};
                bcdec_bc1(bc1_block(ca, cb, 0).data(), rgba.data(), 16);
                decoded[0] = rgba[c];
                // BC3 decodes its colour block in 4-colour mode whatever the endpoint order.
                std::array<u8, 16> bc3 = {};
                bc3[0] = 255;  // alpha 255
                const std::array<u8, 16> colour = bc1_block(ca, cb, 2);
                std::memcpy(bc3.data() + 8, colour.data(), 8);
                bcdec_bc3(bc3.data(), rgba.data(), 16);
                decoded[1] = rgba[c];
                if(ca <= cb) {
                    bcdec_bc1(bc1_block(ca, cb, 2).data(), rgba.data(), 16);
                    decoded[2] = rgba[c];
                } else {
                    decoded[2] = -1000;  // not the 3-colour mode
                }
                for(u32 v = 0; v < 256; ++v) {
                    for(u32 point = 0; point < 3; ++point) {
                        const f64 d = static_cast<f64>(v) - decoded[point];
                        least[point][c][v] = std::min(least[point][c][v], d * d);
                    }
                }
            }
        }
    }
    // Every value in every channel: grey, and the three channels a third of the range apart.
    std::vector<std::array<u8, 3>> colours;
    for(u32 v = 0; v < 256; ++v) {
        colours.push_back({static_cast<u8>(v), static_cast<u8>(v), static_cast<u8>(v)});
        colours.push_back({static_cast<u8>(v), static_cast<u8>((v + 85) % 256), static_cast<u8>((v + 170) % 256)});
    }
    const Image image = make_blocks(16, static_cast<u32>(colours.size() / 16), [&](u32 bx, u32 by, u32, u32) { return colours[by * 16 + bx]; });

    struct Case {
        Format format;
        bool three_color;
    };
    for(const Case tc : {Case{Format::BC1, true}, Case{Format::BC1, false}, Case{Format::BC3, false}}) {
        CAPTURE(format_name(tc.format));
        CAPTURE(tc.three_color);
        for(const Quality tier : slop::all_qualities) {
            CAPTURE(std::string{slop::to_string(tier)});
            const std::vector<u8> bytes = encode(tc.format, image, {.quality = tier, .bc1 = {.allow_three_color = tc.three_color}});
            const std::vector<f64> errors = block_errors(image, decode(tc.format, bytes, image.width, image.height));
            std::size_t wrong = 0;
            for(std::size_t i = 0; i < colours.size(); ++i) {
                std::array<f64, 3> sum = {};
                for(u32 point = 0; point < 3; ++point) {
                    for(u32 c = 0; c < 3; ++c) { sum[point] += least[point][c][colours[i][c]]; }
                }
                const f64 best = 16.0 * std::min({sum[0], sum[1], tc.three_color && tc.format == Format::BC1 ? sum[2] : std::numeric_limits<f64>::infinity()});
                if(errors[i] != best) {
                    ++wrong;
                    MESSAGE("colour ", int{colours[i][0]}, " ", int{colours[i][1]}, " ", int{colours[i][2]}, ": ", errors[i], " instead of ", best);
                }
            }
            CHECK(wrong == 0);
        }
    }
}

TEST_CASE("BC1-BC3 colour: blocks of two 565 colours are lossless") {
    // A 2-pixel checker of two different colours that 565 represents exactly: endpoints as the decoder expands them
    // (bcdec rounds v * 255 / 63 for green, which is not always bit replication).
    Lcg rng{5};
    const auto exact = [&] {
        std::array<u8, 64> rgba = {};
        bcdec_bc1(bc1_block(static_cast<u16>(rng.next() & 0xFFFFu), 0, 0).data(), rgba.data(), 16);
        return std::array<u8, 3>{rgba[0], rgba[1], rgba[2]};
    };
    std::vector<std::array<u8, 3>> colours;
    while(colours.size() < 2 * 256) {
        const auto first = exact();
        const auto second = exact();
        if(first == second) { continue; }
        colours.push_back(first);
        colours.push_back(second);
    }
    const Image image = make_blocks(16, 16, [&](u32 bx, u32 by, u32 x, u32 y) { return colours[(by * 16 + bx) * 2 + ((x / 2 + y / 2) % 2)]; });
    for(const Format format : {Format::BC1, Format::BC3}) {
        CAPTURE(format_name(format));
        for(const Quality tier : slop::all_qualities) {
            CAPTURE(std::string{slop::to_string(tier)});
            const std::vector<f64> errors = block_errors(image, decode(format, encode(format, image, {.quality = tier}), image.width, image.height));
            std::size_t lossy = 0;
            for(std::size_t b = 0; b < errors.size(); ++b) {
                if(errors[b] > 0.0) {
                    ++lossy;
                    MESSAGE("block ", b, ": ", int{colours[b * 2][0]}, " ", int{colours[b * 2][1]}, " ", int{colours[b * 2][2]}, " / ", int{colours[b * 2 + 1][0]}, " ",
                        int{colours[b * 2 + 1][1]}, " ", int{colours[b * 2 + 1][2]}, " error ", errors[b]);
                }
            }
            CHECK(lossy == 0);
        }
    }
}

TEST_CASE("BC1-BC3 colour: blocks of one decoded 4-colour palette are lossless at High and Production") {
    // Random endpoints, their palette as the decoder makes it, and a block that uses every entry.
    Lcg rng{9};
    std::vector<std::array<std::array<u8, 3>, 4>> palettes;
    while(palettes.size() < 256) {
        const auto c0 = static_cast<u16>(rng.next() & 0xFFFFu);
        const auto c1 = static_cast<u16>(rng.next() & 0xFFFFu);
        if(c0 <= c1) { continue; }
        std::array<std::array<u8, 3>, 4> palette = {};
        for(u32 k = 0; k < 4; ++k) {
            std::array<u8, 64> rgba = {};
            bcdec_bc1(bc1_block(c0, c1, k).data(), rgba.data(), 16);
            palette[k] = {rgba[0], rgba[1], rgba[2]};
        }
        palettes.push_back(palette);
    }
    std::vector<std::array<u8, 16>> picks;
    for(std::size_t b = 0; b < palettes.size(); ++b) {
        std::array<u8, 16> pick = {0, 1, 2, 3};
        for(u32 i = 4; i < 16; ++i) { pick[i] = static_cast<u8>(rng.range(0, 3)); }
        for(u32 i = 15; i > 0; --i) { std::swap(pick[i], pick[static_cast<u32>(rng.range(0, static_cast<int>(i)))]); }
        picks.push_back(pick);
    }
    const Image image = make_blocks(16, 16, [&](u32 bx, u32 by, u32 x, u32 y) {
        const std::size_t b = by * 16 + bx;
        return palettes[b][picks[b][y * 4 + x]];
    });
    for(const Format format : {Format::BC1, Format::BC3}) {
        CAPTURE(format_name(format));
        for(const Quality tier : {Quality::High, Quality::Production}) {
            CAPTURE(std::string{slop::to_string(tier)});
            const std::vector<f64> errors = block_errors(image, decode(format, encode(format, image, {.quality = tier}), image.width, image.height));
            CHECK(std::count_if(errors.begin(), errors.end(), [](f64 e) { return e > 0.0; }) == 0);
        }
    }
}

TEST_CASE("BC4, BC5 and BC3 alpha: a later tier never raises the error of any block") {
    Lcg rng{21};
    for(const bool sign : {false, true}) {
        CAPTURE(sign);
        const int max = sign ? 254 : 255;
        std::vector<Values> shallow;  // a few code values over many pixels
        for(u32 b = 0; b < 64; ++b) {
            Values v = {};
            for(u32 i = 0; i < 16; ++i) { v[i] = static_cast<u8>(96 + ((b % 16) * 4 + i % 4) / 6 + b / 16 + i / 8); }
            shallow.push_back(v);
        }
        std::vector<Values> noise;
        for(u32 b = 0; b < 64; ++b) {
            Values v = {};
            for(u8& x : v) { x = static_cast<u8>(rng.range(0, max)); }
            noise.push_back(v);
        }
        std::vector<Values> extremes;  // 0 and max next to a cluster
        for(u32 b = 0; b < 64; ++b) {
            const int c = rng.range(1, max - 1);
            const int w = rng.range(0, 12);
            Values v = {};
            for(u32 i = 0; i < 16; ++i) {
                const int pick = rng.range(0, 4);
                v[i] = pick == 0 ? u8{0} : pick == 1 ? static_cast<u8>(max) : static_cast<u8>(std::clamp(c + rng.range(-w, w), 0, max));
            }
            extremes.push_back(v);
        }
        std::vector<Values> palettes;  // drawn from decoded palettes of either mode
        for(u32 b = 0; b < 64; ++b) {
            const std::array<int, 8> palette = bc4_palette(endpoint_byte(rng, sign), endpoint_byte(rng, sign), sign);
            Values v = {};
            for(u8& x : v) { x = static_cast<u8>(palette[static_cast<u32>(rng.range(0, 7))]); }
            palettes.push_back(v);
        }
        const std::vector<Image> images = {make_ldr(32, 32, sign ? PixelType::RGBA8_SNORM : PixelType::RGBA8_UNORM), make_channel_image(shallow, sign),
            make_channel_image(noise, sign), make_channel_image(extremes, sign), make_channel_image(palettes, sign),
            make_channel_image(varied_blocks(rng, sign, 256), sign)};
        for(const ChannelCase& cc : channel_cases) {
            if(is_signed(cc.format) != sign) { continue; }
            CAPTURE(format_name(cc.format));
            for(std::size_t n = 0; n < images.size(); ++n) {
                CAPTURE(n);
                std::vector<f64> previous;
                for(const Quality tier : slop::all_qualities) {
                    CAPTURE(std::string{slop::to_string(tier)});
                    const std::vector<f64> errors = channel_errors(cc, images[n], tier);
                    if(!previous.empty()) {
                        std::size_t raised = 0;
                        for(std::size_t b = 0; b < errors.size(); ++b) { raised += errors[b] > previous[b] ? 1 : 0; }
                        CHECK(raised == 0);
                    }
                    previous = errors;
                }
            }
        }
    }
}

TEST_CASE("BC4, BC5 and BC3 alpha: blocks that some endpoints code exactly are lossless at every tier") {
    Lcg rng{23};
    for(const bool sign : {false, true}) {
        CAPTURE(sign);
        const int max = sign ? 254 : 255;
        // Each block takes its pixels from a set of values that one endpoint pair covers.
        const auto from = [&](const std::vector<int>& set, const std::vector<int>& required) {
            Values v = {};
            for(u8& x : v) { x = static_cast<u8>(set[static_cast<u32>(rng.range(0, static_cast<int>(set.size()) - 1))]); }
            for(std::size_t r = 0; r < required.size(); ++r) { v[r * 5] = static_cast<u8>(required[r]); }
            return v;
        };
        std::vector<Values> two;  // at most 2 distinct values
        for(u32 b = 0; b < 256; ++b) {
            const int a = rng.range(0, max);
            const int c = b % 4 == 0 ? a : b % 4 == 1 ? std::clamp(a + rng.range(-3, 3), 0, max) : rng.range(0, max);
            two.push_back(from({a, c}, {}));
        }
        std::vector<Values> extremes;  // 0, max and at most 2 other values
        for(u32 b = 0; b < 256; ++b) {
            std::vector<int> set = {0, max};
            for(u32 k = 0; k < b % 3; ++k) { set.push_back(rng.range(0, max)); }
            extremes.push_back(from(set, {}));
        }
        std::vector<Values> palettes;  // one decoded 8-value palette, both endpoints used
        while(palettes.size() < 256) {
            const u8 e0 = endpoint_byte(rng, sign);
            const u8 e1 = endpoint_byte(rng, sign);
            if((sign ? static_cast<int>(static_cast<i8>(e0)) <= static_cast<i8>(e1) : e0 <= e1)) { continue; }
            const std::array<int, 8> palette = bc4_palette(e0, e1, sign);
            palettes.push_back(from({palette.begin(), palette.end()}, {palette[0], palette[1]}));
        }
        for(const std::vector<Values>* set : {&two, &extremes, &palettes}) {
            const Image image = make_channel_image(*set, sign);
            for(const ChannelCase& cc : channel_cases) {
                if(is_signed(cc.format) != sign) { continue; }
                CAPTURE(format_name(cc.format));
                for(const Quality tier : slop::all_qualities) {
                    CAPTURE(std::string{slop::to_string(tier)});
                    const std::vector<f64> errors = channel_errors(cc, image, tier);
                    std::size_t lossy = 0;
                    for(std::size_t b = 0; b < errors.size(); ++b) {
                        if(errors[b] > 0.0) {
                            ++lossy;
                            if(lossy <= 4) {
                                std::string values;
                                for(const u8 x : (*set)[b]) { values += std::to_string(int{x}) + " "; }
                                MESSAGE("block ", b, " (unsigned domain): ", values, "error ", errors[b]);
                            }
                        }
                    }
                    CHECK(lossy == 0);
                }
            }
        }
    }
}

TEST_CASE("BC4: each tier comes within its margin of the best endpoints, over every byte pair") {
    // The margins in dB of total squared error over the optimum. The tiers aim at 0.05 (Balanced), 0.01 (High) and
    // 0.002 (Production) on real masks and normal maps. These blocks are harder for the two below Production: every
    // eighth is noise over the whole range, and a quarter come from a decoded palette whose endpoints they need not use
    // (a block encoded before), with optima far outside their range. Measured: Balanced 0.17 (UNORM) and 0.27 (SNORM),
    // High 0 and 0.15, Production 0 and 0.0004.
    struct Margin {
        Quality tier;
        f64 db;
    };
    constexpr std::array margins = {Margin{Quality::Balanced, 0.3}, Margin{Quality::High, 0.2}, Margin{Quality::Production, 0.002}};
    Lcg rng{25};
    for(const bool sign : {false, true}) {
        CAPTURE(sign);
        const std::vector<Values> blocks = varied_blocks(rng, sign, 208);
        const std::vector<f64> optimum = bc4_optimum(blocks, sign);
        f64 optimum_total = 0;
        for(const f64 e : optimum) { optimum_total += e; }
        const Image image = make_channel_image(blocks, sign);
        const ChannelCase cc{sign ? Format::BC4_SNORM : Format::BC4_UNORM, 0, 1};
        for(const Quality tier : slop::all_qualities) {
            CAPTURE(std::string{slop::to_string(tier)});
            const std::vector<f64> errors = channel_errors(cc, image, tier);
            f64 total = 0;
            std::size_t below = 0;
            std::size_t optimal = 0;
            for(std::size_t b = 0; b < blocks.size(); ++b) {
                total += errors[b];
                below += errors[b] < optimum[b] ? 1 : 0;
                optimal += errors[b] == optimum[b] ? 1 : 0;
            }
            CHECK(below == 0);  // nothing beats every byte pair: checks the oracle
            const f64 gap = 10.0 * std::log10(total / optimum_total);
            MESSAGE(std::string{slop::to_string(tier)}, (sign ? " snorm" : " unorm"), ": ", gap, " dB over the optimum, ", optimal, " of ", blocks.size(), " blocks optimal");
            for(const Margin& m : margins) {
                if(m.tier == tier) { CHECK(gap <= m.db); }
            }
        }
    }
}

namespace {
    // FNV-1a, 64 bits.
    auto fnv1a(const std::vector<u8>& bytes, u64 h = 0xcbf29ce484222325ull) -> u64 {
        for(const u8 b : bytes) { h = (h ^ b) * 0x100000001b3ull; }
        return h;
    }

    // The output of version 0.4.0 (the scalar channel encoder, before the SIMD kernels) on the images of the test
    // below, per format and tier. For BC3 only the alpha halves count (the colour is the BC1 kernel's, locked in
    // slop_kernel_tests). Every change to the channel encoder must keep these.
    struct ChannelGolden {
        const char* config;
        u64 hash;
    };
    constexpr ChannelGolden channel_golden[] = {
        {"BC4_UNORM realtime", 0x09ff7a1a7dc410e6ull},
        {"BC4_UNORM fast", 0x64a1b60706b55ff1ull},
        {"BC4_UNORM balanced", 0x844a33ca6958da1dull},
        {"BC4_UNORM high", 0x53448851ab7dc766ull},
        {"BC4_UNORM production", 0xf511a7ace13f5621ull},
        {"BC5_UNORM realtime", 0x5ca5989c78926869ull},
        {"BC5_UNORM fast", 0x2ac9841aa6244240ull},
        {"BC5_UNORM balanced", 0x63bc9f3a14137246ull},
        {"BC5_UNORM high", 0xf37bbd05ebc72562ull},
        {"BC5_UNORM production", 0x58f2733ec8b96276ull},
        {"BC3 alpha realtime", 0x20d5fcc7daf83f54ull},
        {"BC3 alpha fast", 0x480e0cb50f5f462full},
        {"BC3 alpha balanced", 0x76545d63cceb4020ull},
        {"BC3 alpha high", 0x2c261cae71511f0dull},
        {"BC3 alpha production", 0xcbe9832e880ad35aull},
        {"BC4_SNORM realtime", 0x93e8f07ef58a5a6cull},
        {"BC4_SNORM fast", 0x6107d44212002510ull},
        {"BC4_SNORM balanced", 0x4032906780dd9bfbull},
        {"BC4_SNORM high", 0x87314a0f8669cc03ull},
        {"BC4_SNORM production", 0x6fe0f1a12312a136ull},
        {"BC5_SNORM realtime", 0x4b4f6022f2a0946eull},
        {"BC5_SNORM fast", 0xe8e83e68cc8a8cebull},
        {"BC5_SNORM balanced", 0xa68b6f095594ab28ull},
        {"BC5_SNORM high", 0x07adf46ad1cf449cull},
        {"BC5_SNORM production", 0xb6f3f20c8fcbc4ecull},
    };
}

TEST_CASE("BC4, BC5 and BC3 alpha: the bytes are those of version 0.4.0") {
    std::string missing;
    for(const bool sign : {false, true}) {
        Lcg rng{31};
        // A smooth image with partial edge blocks, and 1024 blocks of every kind varied_blocks makes.
        const std::vector<Image> images = {make_ldr(70, 46, sign ? PixelType::RGBA8_SNORM : PixelType::RGBA8_UNORM, 0, 0, 5),
            make_channel_image(varied_blocks(rng, sign, 1024), sign)};
        for(const ChannelCase& cc : channel_cases) {
            if(is_signed(cc.format) != sign) { continue; }
            for(const Quality tier : slop::all_qualities) {
                u64 h = 0xcbf29ce484222325ull;
                for(const Image& image : images) {
                    std::vector<u8> bytes = encode(cc.format, image, {.quality = tier});
                    if(cc.format == Format::BC3) {
                        std::vector<u8> alpha;
                        for(std::size_t b = 0; b < bytes.size(); b += 16) { alpha.insert(alpha.end(), bytes.begin() + static_cast<std::ptrdiff_t>(b), bytes.begin() + static_cast<std::ptrdiff_t>(b + 8)); }
                        bytes = alpha;
                    }
                    h = fnv1a(bytes, h);
                }
                const std::string name = format_name(cc.format) + (cc.format == Format::BC3 ? " alpha " : " ") + slop::to_string(tier);
                const ChannelGolden* found = nullptr;
                for(const ChannelGolden& g : channel_golden) {
                    if(name == g.config) { found = &g; }
                }
                char line[96];
                std::snprintf(line, sizeof line, "        {\"%s\", 0x%016llxull},\n", name.c_str(), static_cast<unsigned long long>(h));
                if(found == nullptr) {
                    missing += line;
                    continue;
                }
                CAPTURE(name);
                CHECK(found->hash == h);
            }
        }
    }
    // A configuration without a golden hash: the lines to add (from the 0.4.0 encoder only).
    INFO("missing golden hashes:\n" << missing);
    CHECK(missing.empty());
}

// ---- Mipmaps (slop/mip.hpp) ---------------------------------------------------------------------------------------

namespace {
    constexpr std::array all_filters = {slop::MipFilter::Kaiser, slop::MipFilter::Box, slop::MipFilter::Mitchell};

    auto writable(Image& image) -> slop::MutableImageView {
        return {.pixels = image.bytes.data(), .width = image.width, .height = image.height, .row_pitch = image.pitch, .type = image.type};
    }

    // The next level of image, in an image with row padding filled with 0xA5.
    auto next_level(const Image& image, const slop::MipOptions& options, std::size_t extra_pitch = 0) -> Image {
        Image out{slop::mip_extent(image.width, 1), slop::mip_extent(image.height, 1), image.type, extra_pitch, 0xA5};
        REQUIRE(slop::downsample(image.view(), writable(out), options) == Status::Ok);
        return out;
    }

    // Every pixel of image set to the same bytes.
    auto flat(u32 w, u32 h, PixelType type, const std::vector<u8>& pixel, std::size_t extra_pitch = 0) -> Image {
        Image image{w, h, type, extra_pitch, 0xEE};
        for(u32 y = 0; y < h; ++y) {
            for(u32 x = 0; x < w; ++x) { std::memcpy(image.pixel(x, y), pixel.data(), pixel.size()); }
        }
        return image;
    }

    template<typename T>
    auto pixel_of(std::array<T, 4> values) -> std::vector<u8> {
        std::vector<u8> bytes(sizeof values);
        std::memcpy(bytes.data(), values.data(), sizeof values);
        return bytes;
    }

    // An RGBA32_FLOAT image of 0, with value in channel 0 of one pixel.
    auto impulse(u32 w, u32 h, u32 x, u32 y, f32 value) -> Image {
        Image image{w, h, PixelType::RGBA32_FLOAT};
        std::memcpy(image.pixel(x, y), &value, 4);
        return image;
    }

    auto red(const Image& image, u32 x, u32 y) -> f32 {
        f32 v = 0;
        std::memcpy(&v, image.pixel(x, y), 4);
        return v;
    }
}

TEST_CASE("mip_extent and mip_count") {
    static_assert(slop::mip_extent(4096, 1) == 2048 && slop::mip_extent(4096, 12) == 1 && slop::mip_extent(4096, 13) == 1);
    static_assert(slop::mip_extent(5, 1) == 2 && slop::mip_extent(1, 1) == 1 && slop::mip_extent(7, 40) == 1);
    static_assert(slop::mip_count(4096, 4096) == 13 && slop::mip_count(4096, 1) == 13 && slop::mip_count(1, 1) == 1);
    static_assert(slop::mip_count(5, 3) == 3 && slop::mip_count(0, 0) == 0);
    CHECK(slop::MipOptions{}.filter == slop::MipFilter::Kaiser);
}

TEST_CASE("downsample: a flat image stays flat, with every filter, edge and option, and padding is neither read nor written") {
    struct Case {
        PixelType type;
        std::vector<u8> pixel;   // any colour
        std::vector<u8> normal;  // a unit vector in RGB
    };
    const std::vector<Case> cases = {
        {PixelType::RGBA8_UNORM, {180, 90, 40, 200}, {128, 128, 255, 200}},
        {PixelType::RGBA8_SNORM, {60, static_cast<u8>(-30), 100, 90}, {0, 0, 127, 90}},
        {PixelType::RGBA16_FLOAT, pixel_of<u16>({0x3600, 0x3C00, 0xB800, 0x3A00}), pixel_of<u16>({0x0000, 0x0000, 0x3C00, 0x3A00})},
        {PixelType::RGBA32_FLOAT, pixel_of<f32>({0.3f, 0.7f, -0.2f, 0.6f}), pixel_of<f32>({0.0f, 0.0f, 1.0f, 0.6f})},
    };
    for(const Case& c : cases) {
        for(const slop::MipFilter filter : all_filters) {
            for(const slop::MipEdge edge : {slop::MipEdge::Clamp, slop::MipEdge::Wrap}) {
                for(int variant = 0; variant < 5; ++variant) {
                    slop::MipOptions options{.filter = filter, .edge = edge};
                    bool normal = false;
                    if(variant == 1) {
                        if(c.type != PixelType::RGBA8_UNORM) { continue; }
                        options.srgb = true;
                    }
                    if(variant == 2) { options.premultiply_alpha = true; }
                    if(variant == 3) {
                        options.normal_map = true;
                        normal = true;
                    }
                    if(variant == 4) { options.alpha_cutoff = 0.5f; }
                    CAPTURE(static_cast<int>(c.type));
                    CAPTURE(static_cast<int>(filter));
                    CAPTURE(static_cast<int>(edge));
                    CAPTURE(variant);
                    for(const auto [w, h] : {std::pair{13u, 7u}, {1u, 1u}, {5u, 1u}, {1u, 6u}, {64u, 64u}}) {
                        const Image image = flat(w, h, c.type, normal ? c.normal : c.pixel, 12);
                        const Image out = next_level(image, options, 8);
                        const std::size_t bpp = Image::pixel_bytes(c.type);
                        for(u32 y = 0; y < out.height; ++y) {
                            for(u32 x = 0; x < out.width; ++x) {
                                for(u32 ch = 0; ch < 4; ++ch) {
                                    if(c.type == PixelType::RGBA32_FLOAT) {
                                        CHECK(out.value(x, y, ch) == doctest::Approx(image.value(0, 0, ch)).epsilon(1e-6));
                                    } else {
                                        CHECK(out.value(x, y, ch) == image.value(0, 0, ch));
                                    }
                                }
                            }
                            const u8* pad = out.pixel(0, y) + out.width * bpp;
                            CHECK(std::all_of(pad, pad + 8, [](u8 b) { return b == 0xA5; }));
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("downsample: the 2:1 weights of each filter") {
    // An impulse at column 12 of 24: output column o gets the weight that input column 12 has in it.
    const Image image = impulse(24, 1, 12, 0, 1.0f);
    struct Expected {
        slop::MipFilter filter;
        std::array<f32, 6> weights;  // output columns 6, 5, 7, 4, 8, 3: distances 0.25, 0.75, 1.25, ... output pixels
    };
    for(const Expected& e : {Expected{slop::MipFilter::Kaiser, {0.4431f, 0.1340f, -0.0657f, -0.0339f, 0.0162f, 0.0063f}},
            Expected{slop::MipFilter::Mitchell, {0.3911f, 0.1280f, -0.0117f, -0.0074f, 0.0f, 0.0f}},
            Expected{slop::MipFilter::Box, {0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}}}) {
        CAPTURE(static_cast<int>(e.filter));
        const Image out = next_level(image, {.filter = e.filter});
        const std::array<u32, 6> columns = {6, 5, 7, 4, 8, 3};
        for(std::size_t i = 0; i < columns.size(); ++i) { CHECK(static_cast<f64>(red(out, columns[i], 0)) == doctest::Approx(static_cast<f64>(e.weights[i])).epsilon(2e-4)); }
        f32 sum = 0;
        for(u32 x = 0; x < out.width; ++x) { sum += red(out, x, 0); }
        CHECK(static_cast<f64>(sum) == doctest::Approx(0.5).epsilon(1e-5));  // the weights of each output sum to 1, and 2 outputs cover a pixel
    }
}

TEST_CASE("downsample: sRGB is filtered in linear light") {
    // Black and white columns, tiling: half of each output pixel's light. In sRGB that is code 188, not 128.
    Image image{8, 8, PixelType::RGBA8_UNORM};
    for(u32 y = 0; y < 8; ++y) {
        for(u32 x = 0; x < 8; ++x) {
            const u8 v = x % 2 == 0 ? 0 : 255;
            std::memcpy(image.pixel(x, y), std::array<u8, 4>{v, v, v, 255}.data(), 4);
        }
    }
    for(const slop::MipFilter filter : all_filters) {
        const Image srgb = next_level(image, {.filter = filter, .edge = slop::MipEdge::Wrap, .srgb = true});
        const Image linear = next_level(image, {.filter = filter, .edge = slop::MipEdge::Wrap});
        CHECK(srgb.value(1, 1, 0) == 188);
        CHECK(srgb.value(1, 1, 3) == 255);
        CHECK(linear.value(1, 1, 0) == 128);
    }
    // A 1 x 1 image is its own next level: every sRGB code comes back from linear light unchanged.
    for(u32 v = 0; v < 256; ++v) {
        Image one{1, 1, PixelType::RGBA8_UNORM};
        std::memcpy(one.pixel(0, 0), std::array<u8, 4>{static_cast<u8>(v), static_cast<u8>(255 - v), static_cast<u8>(v / 2), 77}.data(), 4);
        for(const slop::MipFilter filter : all_filters) {
            const Image out = next_level(one, {.filter = filter, .srgb = true});
            CHECK(std::memcmp(out.pixel(0, 0), one.pixel(0, 0), 4) == 0);
        }
    }
}

TEST_CASE("downsample: odd sizes keep every column, and Wrap makes a tiling image shift with its input") {
    // 5 columns to 2 (a ratio of 2.5): the box filter averages columns 0-1 and a half of 2, and 3-4 and the other half.
    Image odd{5, 1, PixelType::RGBA32_FLOAT};
    for(u32 x = 0; x < 5; ++x) {
        const f32 v = static_cast<f32>(x);
        std::memcpy(odd.pixel(x, 0), &v, 4);
    }
    const Image box = next_level(odd, {.filter = slop::MipFilter::Box});
    CHECK(red(box, 0, 0) == doctest::Approx((0.0 + 1.0 + 0.5 * 2.0) / 2.5));
    CHECK(red(box, 1, 0) == doctest::Approx((0.5 * 2.0 + 3.0 + 4.0) / 2.5));

    // A random tiling image and the same moved 2 columns and 2 rows: with Wrap, the output moves 1 and 1, bit for bit.
    constexpr u32 n = 32;
    Image a{n, n, PixelType::RGBA32_FLOAT};
    Image b{n, n, PixelType::RGBA32_FLOAT};
    u32 state = 12345;
    for(u32 y = 0; y < n; ++y) {
        for(u32 x = 0; x < n; ++x) {
            std::array<f32, 4> v;
            for(f32& c : v) {
                state = state * 1664525u + 1013904223u;
                c = static_cast<f32>(state >> 8) / 16777216.0f;
            }
            std::memcpy(a.pixel(x, y), v.data(), 16);
            std::memcpy(b.pixel((x + 2) % n, (y + 2) % n), v.data(), 16);
        }
    }
    for(const slop::MipFilter filter : all_filters) {
        const Image oa = next_level(a, {.filter = filter, .edge = slop::MipEdge::Wrap});
        const Image ob = next_level(b, {.filter = filter, .edge = slop::MipEdge::Wrap});
        bool same = true;
        for(u32 y = 0; y < n / 2; ++y) {
            for(u32 x = 0; x < n / 2; ++x) { same = same && std::memcmp(oa.pixel(x, y), ob.pixel((x + 1) % (n / 2), (y + 1) % (n / 2)), 16) == 0; }
        }
        CHECK(same);
    }
}

TEST_CASE("downsample: every Status") {
    const Image image = make_ldr(8, 6, PixelType::RGBA8_UNORM);
    Image out{4, 3, PixelType::RGBA8_UNORM};
    CHECK(slop::downsample(image.view(), writable(out)) == Status::Ok);
    CHECK(slop::downsample(image.view(), writable(out), {.srgb = true}) == Status::Ok);

    slop::MutableImageView bad = writable(out);
    bad.width = 3;
    CHECK(slop::downsample(image.view(), bad) == Status::InvalidImage);
    bad = writable(out);
    bad.height = 6;
    CHECK(slop::downsample(image.view(), bad) == Status::InvalidImage);
    bad = writable(out);
    bad.type = PixelType::RGBA8_SNORM;
    CHECK(slop::downsample(image.view(), bad) == Status::InvalidImage);
    bad = writable(out);
    bad.pixels = nullptr;
    CHECK(slop::downsample(image.view(), bad) == Status::InvalidImage);
    bad = writable(out);
    bad.row_pitch = 15;
    CHECK(slop::downsample(image.view(), bad) == Status::InvalidImage);

    slop::ImageView in = image.view();
    in.width = 0;
    CHECK(slop::downsample(in, writable(out)) == Status::InvalidImage);
    in = image.view();
    in.pixels = nullptr;
    CHECK(slop::downsample(in, writable(out)) == Status::InvalidImage);
    in = image.view();
    in.type = static_cast<PixelType>(9);
    CHECK(slop::downsample(in, writable(out)) == Status::UnsupportedPixelType);

    const Image hdr{8, 6, PixelType::RGBA16_FLOAT};
    Image hdr_out{4, 3, PixelType::RGBA16_FLOAT};
    CHECK(slop::downsample(hdr.view(), writable(hdr_out)) == Status::Ok);
    CHECK(slop::downsample(hdr.view(), writable(hdr_out), {.srgb = true}) == Status::UnsupportedPixelType);

    CHECK(slop::alpha_coverage({}, 0.5f) == 0.0f);
}

TEST_CASE("downsample: alpha coverage is kept through a chain") {
    // Foliage-like alpha: blobs of opaque pixels with soft edges, on transparent.
    constexpr u32 n = 256;
    Image image{n, n, PixelType::RGBA8_UNORM};
    for(u32 y = 0; y < n; ++y) {
        for(u32 x = 0; x < n; ++x) {
            const f64 v = std::sin(x * 0.21) * std::sin(y * 0.17) + 0.4 * std::sin((x + y) * 0.53);
            const auto a = static_cast<u8>(std::clamp(v * 400.0 + 40.0, 0.0, 255.0));
            std::memcpy(image.pixel(x, y), std::array<u8, 4>{90, 160, 60, a}.data(), 4);
        }
    }
    constexpr f32 cutoff = 0.5f;
    const f32 target = slop::alpha_coverage(image.view(), cutoff);
    CAPTURE(target);
    REQUIRE(target > 0.2f);
    REQUIRE(target < 0.6f);

    for(const slop::MipFilter filter : all_filters) {
        CAPTURE(static_cast<int>(filter));
        Image kept = image;
        Image plain = image;
        f32 worst_kept = 0;
        f32 worst_plain = 0;
        while(kept.width > 16) {
            kept = next_level(kept, {.filter = filter, .alpha_cutoff = cutoff, .coverage = target});
            plain = next_level(plain, {.filter = filter});
            worst_kept = std::max(worst_kept, std::fabs(slop::alpha_coverage(kept.view(), cutoff) - target));
            worst_plain = std::max(worst_plain, std::fabs(slop::alpha_coverage(plain.view(), cutoff) - target));
        }
        CAPTURE(worst_plain);
        CHECK(worst_kept < 0.015f);  // 16 x 16 is the last level: one pixel is 0.004
        CHECK(worst_plain > 0.05f);  // without it the coverage drifts: the test means something
    }
}

namespace {
    // Pixels for the golden hashes: random bytes, or random values in -2..2 for the float types (halves from a few
    // exponents, so subnormals, zeros of both signs and the odd inf and NaN show up too).
    auto golden_image(u32 w, u32 h, PixelType type, u32 seed) -> Image {
        Image image{w, h, type};
        Lcg rng{seed};
        for(u32 y = 0; y < h; ++y) {
            for(u32 x = 0; x < w; ++x) {
                u8* p = image.pixel(x, y);
                if(type == PixelType::RGBA8_UNORM || type == PixelType::RGBA8_SNORM) {
                    for(u32 c = 0; c < 4; ++c) { p[c] = static_cast<u8>(rng.next()); }
                } else if(type == PixelType::RGBA16_FLOAT) {
                    for(u32 c = 0; c < 4; ++c) {
                        const u32 r = rng.next();
                        u16 bits = static_cast<u16>(r & 0x3FFFu);                     // 0 .. 2, every exponent below 1
                        if((r >> 16) % 64 == 0) { bits = static_cast<u16>(0x7C00u | (r & 0x3FFu)); }  // inf or NaN
                        bits = static_cast<u16>(bits | ((r >> 15) & 1u) << 15);
                        std::memcpy(p + c * 2, &bits, 2);
                    }
                } else {
                    for(u32 c = 0; c < 4; ++c) {
                        const u32 r = rng.next();
                        f32 v = (static_cast<f32>(r & 0xFFFFu) / 16384.0f) - 2.0f;
                        if(r % 97 == 0) { v = std::numeric_limits<f32>::infinity(); }
                        if(r % 89 == 0) { v = -0.0f; }
                        std::memcpy(p + c * 4, &v, 4);
                    }
                }
            }
        }
        return image;
    }
}

TEST_CASE("downsample: the bytes are those of the first, scalar version (golden hashes)") {
    const std::array<PixelType, 4> types = {PixelType::RGBA8_UNORM, PixelType::RGBA8_SNORM, PixelType::RGBA16_FLOAT, PixelType::RGBA32_FLOAT};
    // Recorded from the first, scalar version (8977054), with every NaN output since written as the one quiet NaN: the
    // filter kernels keep every other byte.
    const std::array<u64, 4> golden = {0x628edc5856a07db6ull, 0x6204be306dd68428ull, 0x678033e67bec787eull, 0x7a6c06774087a178ull};
    for(std::size_t ti = 0; ti < types.size(); ++ti) {
        const PixelType type = types[ti];
        u64 hash = 1469598103934665603ull;
        u32 seed = 1;
        for(const auto [w, h] : {std::pair{64u, 64u}, {63u, 37u}, {1u, 9u}, {130u, 1u}, {300u, 20u}}) {
            const Image image = golden_image(w, h, type, seed++);
            for(const slop::MipFilter filter : all_filters) {
                for(const slop::MipEdge edge : {slop::MipEdge::Clamp, slop::MipEdge::Wrap}) {
                    for(int variant = 0; variant < 5; ++variant) {
                        if(variant == 1 && type != PixelType::RGBA8_UNORM) { continue; }
                        const slop::MipOptions options{.filter = filter, .edge = edge, .srgb = variant == 1, .premultiply_alpha = variant == 2,
                            .normal_map = variant == 3, .alpha_cutoff = variant == 4 ? 0.5f : 0.0f};
                        const Image out = next_level(image, options);
                        for(u32 y = 0; y < out.height; ++y) {
                            const u8* row = out.pixel(0, y);
                            for(std::size_t i = 0; i < out.width * Image::pixel_bytes(type); ++i) { hash = (hash ^ row[i]) * 1099511628211ull; }
                        }
                    }
                }
            }
        }
        std::array<char, 32> text = {};
        std::snprintf(text.data(), text.size(), "0x%016llxull", static_cast<unsigned long long>(hash));
        INFO("pixel type " << static_cast<int>(type) << ": hash " << text.data());
        CHECK(hash == golden[ti]);
    }
}
