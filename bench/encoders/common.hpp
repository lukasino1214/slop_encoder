#pragma once

#include <encoders/encoder.hpp>

// Helpers shared by the encoder adapters in src/encoders/.
namespace slopbench {
    // Rec. 709 luma weights. Perceptual mode uses them for libraries that only take per-channel error weights.
    inline constexpr std::array<f32, 3> rec709_weights = {0.2126f, 0.7152f, 0.0722f};

    // Checks what every adapter relies on: the surface type matches the format (RGBA half for BC6H, RGBA8
    // otherwise), the size is a non-zero multiple of 4, and `out` holds compressed_size() bytes.
    auto validate_input(const EncodeInput& input, std::span<const u8> out, std::string_view encoder) -> std::expected<void, std::string>;

    auto unknown_preset(std::string_view encoder, std::string_view preset) -> std::unexpected<std::string>;
    auto unsupported_format(std::string_view encoder, BcFormat format) -> std::unexpected<std::string>;

    // Index of `preset` in `presets`, or nullopt.
    auto preset_index(std::span<const std::string_view> presets, std::string_view preset) -> std::optional<usize>;

    // Copies the 4x4 block at pixel (x, y) into 16 tightly packed RGBA pixels.
    inline void load_block_rgba8(const SurfaceRgba8& s, u32 x, u32 y, u8* out64) {
        for(usize row = 0; row < 4; ++row) { std::memcpy(out64 + (row * 16), s.pixels + ((y + row) * s.row_pitch) + (s_cast<usize>(x) * 4), 16); }
    }

    inline void load_block_f16(const SurfaceRgbaF16& s, u32 x, u32 y, u16* out64) {
        const auto* base = r_cast<const u8*>(s.pixels);
        for(usize row = 0; row < 4; ++row) { std::memcpy(out64 + (row * 16), base + ((y + row) * s.row_pitch) + (s_cast<usize>(x) * 8), 32); }
    }

    // Calls f(x, y, dst) for every block in row-major order, x and y in pixels, dst advancing by the format's block size.
    template<typename F>
    void for_each_block(u32 width, u32 height, BcFormat format, u8* dst, F f) {
        const u32 block_bytes = format_info(format).block_bytes;
        for(u32 y = 0; y < height; y += 4) {
            for(u32 x = 0; x < width; x += 4, dst += block_bytes) { f(x, y, dst); }
        }
    }
}
