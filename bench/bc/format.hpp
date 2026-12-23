#pragma once

namespace slopbench {
    enum class BcFormat : u8 {
        BC1,  // RGB, 4 bpp (opaque; the 1-bit alpha mode is not used)
        BC2,  // RGBA, 8 bpp: BC1 colour + explicit 4-bit alpha
        BC3,  // RGBA, 8 bpp: BC1 colour + BC4 alpha
        BC4,  // R, 4 bpp
        BC5,  // RG, 8 bpp (normal maps: X and Y)
        BC6H, // RGB half float, 8 bpp (unsigned, UF16)
        BC7,  // RGB or RGBA, 8 bpp
    };

    inline constexpr std::array all_formats = {BcFormat::BC1, BcFormat::BC2, BcFormat::BC3, BcFormat::BC4, BcFormat::BC5, BcFormat::BC6H, BcFormat::BC7};

    // Which channels a format stores, and so which ones the quality metrics compare.
    enum class Channels : u8 { R, RG, RGB, RGBA };

    struct FormatInfo {
        BcFormat format = {};
        std::string_view name;  // "BC1"
        std::string_view id;    // "bc1", as used on the command line and in the CSV
        u32 block_bytes = 0;
        Channels channels = {};
        bool hdr = false;
    };

    auto format_info(BcFormat format) -> const FormatInfo&;
    auto parse_format(std::string_view text) -> std::optional<BcFormat>;

    [[nodiscard]] constexpr auto blocks_across(u32 pixels) -> u32 { return (pixels + 3) / 4; }
    [[nodiscard]] inline auto bits_per_pixel(BcFormat format) -> f64 { return format_info(format).block_bytes * 8.0 / 16.0; }
    // Size of the compressed data for an image of width x height (rounded up to whole blocks).
    [[nodiscard]] inline auto compressed_size(BcFormat format, u32 width, u32 height) -> usize {
        return s_cast<usize>(blocks_across(width)) * blocks_across(height) * format_info(format).block_bytes;
    }
}
